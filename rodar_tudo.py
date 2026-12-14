import os

# Evita disputa de threads internas do NumPy/BLAS quando varios processos rodam em paralelo
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import json
import time
import ctypes
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from instance import load_instance_from_txt
from solution import Solution, ElitePool
from vns_vnd import vns_vnd
from pso import pso
from experimentos import BKS_LITERATURA, localizar_arquivo_instancia, reduzir_historico


TODAS_INSTANCIAS = [
    "I_50", "I_100", "I_150", "I_200", "I_250", "I_300",
    "I_400", "I_500", "I_600", "I_700", "I_800", "I_900", "I_1000",
]

# Plano padrao: 10 rodadas com seeds distintas por familia de MH, divididas 5 + 5 entre duas configuracoes
PLANO_EXECUCAO = [
    # 10 rodadas Ponto-a-Ponto (VNS+VND): 5 com k_max=4 + 5 com k_max=8
    ("VNS+VND", "VNS_k4", 1, 101, {"k_max": 4}),
    ("VNS+VND", "VNS_k4", 2, 202, {"k_max": 4}),
    ("VNS+VND", "VNS_k4", 3, 303, {"k_max": 4}),
    ("VNS+VND", "VNS_k4", 4, 404, {"k_max": 4}),
    ("VNS+VND", "VNS_k4", 5, 505, {"k_max": 4}),
    ("VNS+VND", "VNS_k8", 6, 606, {"k_max": 8}),
    ("VNS+VND", "VNS_k8", 7, 707, {"k_max": 8}),
    ("VNS+VND", "VNS_k8", 8, 808, {"k_max": 8}),
    ("VNS+VND", "VNS_k8", 9, 909, {"k_max": 8}),
    ("VNS+VND", "VNS_k8", 10, 1010, {"k_max": 8}),
    # 10 rodadas Populacional (PSO): 5 com 20 particulas + 5 com 35 particulas
    ("PSO", "PSO_P20", 1, 101, {"n_particulas": 20, "refinar_gbest": False}),
    ("PSO", "PSO_P20", 2, 202, {"n_particulas": 20, "refinar_gbest": False}),
    ("PSO", "PSO_P20", 3, 303, {"n_particulas": 20, "refinar_gbest": False}),
    ("PSO", "PSO_P20", 4, 404, {"n_particulas": 20, "refinar_gbest": False}),
    ("PSO", "PSO_P20", 5, 505, {"n_particulas": 20, "refinar_gbest": False}),
    ("PSO", "PSO_P35", 6, 606, {"n_particulas": 35, "refinar_gbest": False}),
    ("PSO", "PSO_P35", 7, 707, {"n_particulas": 35, "refinar_gbest": False}),
    ("PSO", "PSO_P35", 8, 808, {"n_particulas": 35, "refinar_gbest": False}),
    ("PSO", "PSO_P35", 9, 909, {"n_particulas": 35, "refinar_gbest": False}),
    ("PSO", "PSO_P35", 10, 1010, {"n_particulas": 35, "refinar_gbest": False}),
]


def bloquear_suspensao_windows(ativar=True):
    """Impede que o Windows entre em modo de suspensão durante experimentos longos."""
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        estado = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if ativar else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(estado)
    except Exception:
        pass


def _executar_tarefa_worker(tarefa):
    """Função executada em processo separado para paralelizar as rodadas independentes."""
    caminho_inst, chave_inst, familia_mh, nome_variante, idx_rodada, seed, limite_tempo, params = tarefa

    # Leitura fora da contagem de tempo da meta-heuristica
    inst = load_instance_from_txt(caminho_inst)

    if familia_mh == "VNS+VND":
        melhor_sol, pool, logger, info = vns_vnd(
            inst,
            limite_tempo=limite_tempo,
            k_max=params["k_max"],
            seed=seed,
            first_improvement=True,
            nome_variante=nome_variante,
        )
    else:
        melhor_sol, pool, logger, info = pso(
            inst,
            limite_tempo=limite_tempo,
            n_particulas=params["n_particulas"],
            refinar_gbest=params.get("refinar_gbest", False),
            seed=seed,
            nome_variante=nome_variante,
        )

    detalhe = {
        "Inst": chave_inst,
        "Familia_MH": familia_mh,
        "MH": nome_variante,
        "Rodada": idx_rodada,
        "Seed": seed,
        "Viavel": bool(melhor_sol.viavel),
        "Custo_Inicial": int(info["custo_inicial"]),
        "Custo_Final": int(info["custo_final"]),
        "Custo_Fixo": int(melhor_sol.custo_fixo),
        "Custo_Transporte": int(melhor_sol.custo_transporte),
        "Facilidades_Abertas": int(melhor_sol.y.sum()),
        "Tam_Pool_Elite": len(pool.solucoes),
        "Passos_Registros": len(logger.historico),
        "tempo_total": round(info["tempo_total"], 4),
        "tempo_construcao_inicial": round(info.get("tempo_construcao_inicial", 0.0), 4),
        "tempo_busca_local": round(info.get("tempo_busca_local", 0.0), 4),
        "chamadas_busca_local": int(info.get("chamadas_busca_local", 0)),
        "tempo_vnd_n1": round(info.get("tempo_vnd_n1_realocacao", 0.0), 4),
        "tempo_vnd_n2": round(info.get("tempo_vnd_n2_swap", 0.0), 4),
        "tempo_vnd_n3": round(info.get("tempo_vnd_n3_facilidades", 0.0), 4),
        "tempo_alocacao_gulosa": round(info.get("tempo_alocacao_gulosa", 0.0), 4),
        "chamadas_alocacao_gulosa": int(info.get("chamadas_alocacao_gulosa", 0)),
        "tempo_perturbacao": round(info.get("tempo_perturbacao", 0.0), 4),
        "chamadas_perturbacao": int(info.get("chamadas_perturbacao", 0)),
        "tempo_atualizacao_enxame": round(info.get("tempo_atualizacao_enxame", 0.0), 4),
        "chamadas_enxame": int(info.get("iteracoes_pso", 0)),
        "tempo_avaliacao": round(info.get("tempo_avaliacao", 0.0), 4),
        "chamadas_avaliacao": int(info.get("chamadas_avaliacao", 0)),
    }

    # Envia ate as 5 melhores solucoes da rodada para alimentar o Pool Global da instancia
    top_pool = [
        (s.y.astype(np.int8), s.x.astype(np.int32), int(s.custo_total))
        for s in pool.solucoes[:5]
    ]

    return detalhe, reduzir_historico(logger.historico), top_pool


def calcular_linha_resumo(chave_inst, rotulo_mh, lista_detalhes):
    custos_ini = [d["Custo_Inicial"] for d in lista_detalhes]
    custos_fim = [d["Custo_Final"] for d in lista_detalhes]
    tempos = [d["tempo_total"] for d in lista_detalhes]

    b_ini = float(np.min(custos_ini))
    best_v = float(np.min(custos_fim))
    gap_pct = ((b_ini - best_v) / best_v) * 100.0
    max_v = float(np.max(custos_fim))
    avg_v = float(np.mean(custos_fim))
    std_v = float(np.std(custos_fim, ddof=1)) if len(custos_fim) > 1 else 0.0
    avg_t = float(np.mean(tempos))
    bks = BKS_LITERATURA.get(chave_inst, "-")

    return {
        "Inst": chave_inst,
        "MH": rotulo_mh,
        "Rodadas": len(lista_detalhes),
        "BIni": round(b_ini, 2),
        "Best": round(best_v, 2),
        "Gap_pct": round(gap_pct, 2),
        "Max": round(max_v, 2),
        "AvgV": round(avg_v, 2),
        "StdV": round(std_v, 2),
        "AvgT": round(avg_t, 2),
        "BKS_Lit": bks,
    }


def salvar_csv(caminho, linhas):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)


def salvar_tabelas_latex(resumo_10, resumo_var, detalhes, caminho_tex):
    tex = ["% Tabelas LaTeX geradas automaticamente por rodar_tudo.py\n\n"]

    tex.append("\\begin{table}[htbp]\n\\centering\n")
    tex.append("\\caption{Tabela comparativa oficial (10 rodadas por abordagem meta-heurística).}\n")
    tex.append("\\begin{tabular}{llrrrrrrrr}\n\\hline\n")
    tex.append("Inst & MH & BIni & Best & Gap (\\%) & Max & AvgV & StdV & AvgT (s) & BKS Lit \\\\\n\\hline\n")
    for r in resumo_10:
        inst_lbl = r["Inst"].replace("_", "\\_")
        mh_lbl = r["MH"].replace("_", "\\_")
        tex.append(
            f"{inst_lbl} & {mh_lbl} & "
            f"{r['BIni']:.2f} & {r['Best']:.2f} & {r['Gap_pct']:.2f}\\% & "
            f"{r['Max']:.2f} & {r['AvgV']:.2f} & {r['StdV']:.2f} & {r['AvgT']:.2f} & {r['BKS_Lit']} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n\n")

    tex.append("\\begin{table}[htbp]\n\\centering\n")
    tex.append("\\caption{Comparação entre variantes de parâmetros (divisão 5 + 5 rodadas).}\n")
    tex.append("\\begin{tabular}{llrrrrrrrr}\n\\hline\n")
    tex.append("Inst & Variante & N & BIni & Best & Gap (\\%) & Max & AvgV & StdV & AvgT (s) \\\\\n\\hline\n")
    for r in resumo_var:
        inst_lbl = r["Inst"].replace("_", "\\_")
        mh_lbl = r["MH"].replace("_", "\\_")
        tex.append(
            f"{inst_lbl} & {mh_lbl} & {r['Rodadas']} & "
            f"{r['BIni']:.2f} & {r['Best']:.2f} & {r['Gap_pct']:.2f}\\% & "
            f"{r['Max']:.2f} & {r['AvgV']:.2f} & {r['StdV']:.2f} & {r['AvgT']:.2f} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n\n")

    tex.append("% Tabela expandida com as 10 execucoes individuais por MH\n")
    tex.append("\\begin{table}[htbp]\n\\centering\n\\scriptsize\n")
    tex.append("\\caption{Resultados individuais das execuções e tempos por etapa.}\n")
    tex.append("\\begin{tabular}{lllrrrrrrr}\n\\hline\n")
    tex.append("Inst & Variante & R & Seed & Inicial & Best & Fixo & Transp & Abertas & Tempo (s) \\\\\n\\hline\n")
    for d in detalhes:
        inst_lbl = d["Inst"].replace("_", "\\_")
        mh_lbl = d["MH"].replace("_", "\\_")
        tex.append(
            f"{inst_lbl} & {mh_lbl} & "
            f"{d['Rodada']} & {d['Seed']} & {d['Custo_Inicial']} & {d['Custo_Final']} & "
            f"{d['Custo_Fixo']} & {d['Custo_Transporte']} & {d['Facilidades_Abertas']} & {d['tempo_total']:.2f} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n")

    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.writelines(tex)


def atualizar_relatorios_e_graficos(estado, dir_saida):
    from plots import (
        plotar_convergencia_tempo,
        plotar_convergencia_passos,
        plotar_boxplot_rodadas,
        plotar_decomposicao_tempo,
    )

    resumo_10 = []
    resumo_variantes = []
    todos_detalhes = []

    dir_graficos = os.path.join(dir_saida, "graficos")
    os.makedirs(dir_graficos, exist_ok=True)

    for chave_inst, info_inst in estado.items():
        # Consolida 10 rodadas por Familia_MH (VNS+VND vs PSO)
        por_familia = {}
        for nome_var, d_var in info_inst["metodos"].items():
            etapas_var = sorted(d_var["etapas"], key=lambda x: x["Rodada"])
            todos_detalhes.extend(etapas_var)
            resumo_variantes.append(calcular_linha_resumo(chave_inst, nome_var, etapas_var))

            fam = etapas_var[0]["Familia_MH"]
            por_familia.setdefault(fam, []).extend(etapas_var)

        for fam in ["VNS+VND", "PSO"]:
            if fam in por_familia:
                resumo_10.append(calcular_linha_resumo(chave_inst, fam, por_familia[fam]))

        # Gera os 4 graficos da instancia comparando as variantes
        plotar_convergencia_tempo(chave_inst, info_inst, dir_graficos)
        plotar_convergencia_passos(chave_inst, info_inst, dir_graficos)
        plotar_boxplot_rodadas(chave_inst, info_inst, dir_graficos)
        plotar_decomposicao_tempo(chave_inst, info_inst, dir_graficos)

    salvar_csv(os.path.join(dir_saida, "resumo_oficial_10_rodadas.csv"), resumo_10)
    salvar_csv(os.path.join(dir_saida, "resumo_variantes_5x5.csv"), resumo_variantes)
    salvar_csv(os.path.join(dir_saida, "detalhado_todas_rodadas.csv"), todos_detalhes)
    salvar_tabelas_latex(
        resumo_10, resumo_variantes, todos_detalhes, os.path.join(dir_saida, "tabelas_completas.tex")
    )

    with open(os.path.join(dir_saida, "historico_completo.json"), "w", encoding="utf-8") as f:
        json.dump(estado, f, ensure_ascii=False, indent=2)

    return resumo_10, resumo_variantes


def imprimir_resumo_instancia(chave_inst, info_inst, stats_pool):
    print(f"\n--- Resumo Consolidado (10 Rodadas por MH) — {chave_inst} ---")
    cab = f"{'Inst':<7} | {'MH':<10} | {'N':>2} | {'BIni':>10} | {'Best':>10} | {'Gap':>8} | {'Max':>10} | {'AvgV':>10} | {'StdV':>8} | {'AvgT(s)':>7} | {'BKS_Lit':>8}"
    print(cab)
    print("-" * len(cab))

    por_fam = {}
    for nome_var, d_var in info_inst["metodos"].items():
        fam = d_var["etapas"][0]["Familia_MH"]
        por_fam.setdefault(fam, []).extend(d_var["etapas"])

    for fam in ["VNS+VND", "PSO"]:
        if fam in por_fam:
            r = calcular_linha_resumo(chave_inst, fam, por_fam[fam])
            print(
                f"{r['Inst']:<7} | {r['MH']:<10} | {r['Rodadas']:2d} | {r['BIni']:10.2f} | {r['Best']:10.2f} | "
                f"{r['Gap_pct']:7.2f}% | {r['Max']:10.2f} | {r['AvgV']:10.2f} | {r['StdV']:8.2f} | "
                f"{r['AvgT']:7.2f} | {str(r['BKS_Lit']):>8}"
            )

    print(
        f"Pool de Elite Salvo ({chave_inst}): {stats_pool['qtd_solucoes']} soluções distintas | "
        f"Melhor={stats_pool.get('melhor_custo', '-')} | "
        f"Configs y distintas={stats_pool['configuracoes_y_distintas']} | "
        f"Distância Hamming média em y={stats_pool['hamming_medio_y']}"
    )


def rodar_bateria_completa(instancias, n_workers=10, tempo_fixo=None, pasta_tag="execucao_completa", reexecutar=False):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dir_saida = os.path.join(base_dir, "resultados", pasta_tag)
    dir_pools = os.path.join(dir_saida, "pools")
    os.makedirs(dir_pools, exist_ok=True)

    arq_checkpoint = os.path.join(dir_saida, "historico_completo.json")
    arq_pools_json = os.path.join(dir_saida, "resumo_pools.json")

    estado = {}
    resumo_pools = {}
    if not reexecutar and os.path.isfile(arq_checkpoint):
        with open(arq_checkpoint, "r", encoding="utf-8") as f:
            estado = json.load(f)
    if not reexecutar and os.path.isfile(arq_pools_json):
        with open(arq_pools_json, "r", encoding="utf-8") as f:
            resumo_pools = json.load(f)

    print("====================================================================================")
    print(f"EXECUTOR PARALELO COMPLETO — Workers simultâneos: {n_workers}")
    print(f"Instâncias na fila: {instancias}")
    print(f"Diretório de saída: {dir_saida}")
    print("====================================================================================")

    bloquear_suspensao_windows(True)
    t_inicio_bateria = time.perf_counter()

    try:
        for nome_inst in instancias:
            caminho_inst = localizar_arquivo_instancia(base_dir, nome_inst)
            chave_inst = os.path.splitext(os.path.basename(caminho_inst))[0]

            if not reexecutar and chave_inst in estado:
                print(f"\n[PULANDO] {chave_inst} já consta concluída em '{arq_checkpoint}'. (Use --reexecutar para refazer)")
                continue

            inst = load_instance_from_txt(caminho_inst)
            limite_tempo = float(inst.J) if tempo_fixo is None else float(tempo_fixo)

            print(f"\n====================================================================================")
            print(f"Iniciando {chave_inst} (J={inst.J}, I={inst.I}, Conflitos={inst.n_conflitos}) | Parada: {limite_tempo:.0f}s/rodada")
            print(f"Disparando 20 tarefas (10 VNS+VND [5 k4 + 5 k8] e 10 PSO [5 P20 + 5 P35]) em {n_workers} processos...")
            print(f"====================================================================================")

            tarefas = [
                (caminho_inst, chave_inst, fam, var, idx_rod, seed, limite_tempo, params)
                for (fam, var, idx_rod, seed, params) in PLANO_EXECUCAO
            ]

            t0_inst = time.perf_counter()
            resultados_por_variante = {}
            pool_global = ElitePool(tamanho_max=20)

            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futuros = {executor.submit(_executar_tarefa_worker, t): t for t in tarefas}
                concluidas = 0
                for fut in as_completed(futuros):
                    concluidas += 1
                    detalhe, hist, top_pool = fut.result()
                    var = detalhe["MH"]

                    resultados_por_variante.setdefault(var, {"etapas": [], "historicos": []})
                    resultados_por_variante[var]["etapas"].append(detalhe)
                    resultados_por_variante[var]["historicos"].append(hist)

                    for y_arr, x_arr, _ in top_pool:
                        sol_rec = Solution(inst, y=y_arr, x=x_arr, verificar_conflitos=False)
                        pool_global.adicionar(sol_rec, origem=var, seed=detalhe["Seed"])

                    if "VNS" in var:
                        info_t = (
                            f"Shake={detalhe['tempo_perturbacao']:.2f}s ({detalhe['chamadas_perturbacao']}x) | "
                            f"VND({detalhe['chamadas_busca_local']}x): N1={detalhe['tempo_vnd_n1']:.1f}s, "
                            f"N2={detalhe['tempo_vnd_n2']:.1f}s, N3={detalhe['tempo_vnd_n3']:.1f}s"
                        )
                    else:
                        info_t = (
                            f"Enx({detalhe['chamadas_enxame']}g)={detalhe['tempo_atualizacao_enxame']:.2f}s | "
                            f"AlocGul={detalhe['tempo_alocacao_gulosa']:.1f}s | Aval={detalhe['tempo_avaliacao']:.1f}s"
                        )

                    print(
                        f"  [{concluidas:02d}/20] {var:<8} (R{detalhe['Rodada']:02d}, seed={detalhe['Seed']:4d}) | "
                        f"Ini: {detalhe['Custo_Inicial']:8d} -> Best: {detalhe['Custo_Final']:8d} | "
                        f"T={detalhe['tempo_total']:6.2f}s [{info_t}]"
                    )

            # Ordena as rodadas de cada variante na ordem das seeds para consistencia nos relatorios
            metodos_ordenados = {}
            for nome_var in ["VNS_k4", "VNS_k8", "PSO_P20", "PSO_P35"]:
                if nome_var in resultados_por_variante:
                    pares = list(
                        zip(resultados_por_variante[nome_var]["etapas"], resultados_por_variante[nome_var]["historicos"])
                    )
                    pares.sort(key=lambda item: item[0]["Rodada"])
                    et_ord = [p[0] for p in pares]
                    hi_ord = [p[1] for p in pares]
                    metodos_ordenados[nome_var] = {
                        "resumo": calcular_linha_resumo(chave_inst, nome_var, et_ord),
                        "etapas": et_ord,
                        "historicos": hi_ord,
                    }

            # Salva o Pool de Elite Global da instancia em disco (pronto para Path Relinking depois!)
            caminho_pool_npz = os.path.join(dir_pools, f"pool_{chave_inst}.npz")
            pool_global.salvar_npz(caminho_pool_npz)
            stats_pool = pool_global.estatisticas_diversidade()
            resumo_pools[chave_inst] = stats_pool

            with open(arq_pools_json, "w", encoding="utf-8") as f:
                json.dump(resumo_pools, f, ensure_ascii=False, indent=2)

            estado[chave_inst] = {
                "J": inst.J,
                "I": inst.I,
                "limite_tempo": limite_tempo,
                "bks_literatura": BKS_LITERATURA.get(chave_inst),
                "tempo_parede_instancia_s": round(time.perf_counter() - t0_inst, 2),
                "pool_elite": stats_pool,
                "metodos": metodos_ordenados,
            }

            atualizar_relatorios_e_graficos(estado, dir_saida)
            imprimir_resumo_instancia(chave_inst, estado[chave_inst], stats_pool)
            print(f"Instância {chave_inst} concluída em {time.perf_counter() - t0_inst:.1f}s de relógio! Checkpoint e gráficos salvos.")

        print("\n====================================================================================")
        print(f"BATERIA FINALIZADA COM SUCESSO em {(time.perf_counter() - t_inicio_bateria)/60:.1f} minutos!")
        print(f"Resultados, tabelas LaTeX, gráficos e Pools de Elite salvos em: {dir_saida}")
        print("====================================================================================")

    finally:
        bloquear_suspensao_windows(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executor paralelo completo (VNS+VND e PSO 5+5) com Pool de Elite")
    parser.add_argument(
        "--instancias",
        nargs="+",
        default=TODAS_INSTANCIAS,
        help="Instâncias a executar (padrão: todas de I_50 até I_1000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(10, max(1, (os.cpu_count() or 4) // 2)),
        help="Número de processos paralelos (padrão: 10 na sua máquina de 32 threads)",
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=None,
        help="Sobrescreve o tempo limite em segundos apenas para testes rápidos (omitir para usar J segundos oficial)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="execucao_completa",
        help="Nome da subpasta dentro de resultados/",
    )
    parser.add_argument(
        "--reexecutar",
        action="store_true",
        help="Refaz instâncias mesmo que já existam no checkpoint salvo",
    )

    args = parser.parse_args()
    rodar_bateria_completa(
        instancias=args.instancias,
        n_workers=args.workers,
        tempo_fixo=args.tempo,
        pasta_tag=args.tag,
        reexecutar=args.reexecutar,
    )
