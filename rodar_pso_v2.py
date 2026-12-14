import os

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
from pso_v2 import pso_v2
from experimentos import BKS_LITERATURA, localizar_arquivo_instancia, reduzir_historico


TODAS_INSTANCIAS = [
    "I_50", "I_100", "I_150", "I_200", "I_250", "I_300",
    "I_400", "I_500", "I_600", "I_700", "I_800", "I_900", "I_1000",
]

# Mesmo protocolo 5 + 5 e mesmas 10 seeds distintas usadas no PSO v1 para comparacao 100% justa
PLANO_PSO_V2 = [
    ("PSO_v2", "PSOv2_P20", 1, 101, {"n_particulas": 20}),
    ("PSO_v2", "PSOv2_P20", 2, 202, {"n_particulas": 20}),
    ("PSO_v2", "PSOv2_P20", 3, 303, {"n_particulas": 20}),
    ("PSO_v2", "PSOv2_P20", 4, 404, {"n_particulas": 20}),
    ("PSO_v2", "PSOv2_P20", 5, 505, {"n_particulas": 20}),
    ("PSO_v2", "PSOv2_P35", 6, 606, {"n_particulas": 35}),
    ("PSO_v2", "PSOv2_P35", 7, 707, {"n_particulas": 35}),
    ("PSO_v2", "PSOv2_P35", 8, 808, {"n_particulas": 35}),
    ("PSO_v2", "PSOv2_P35", 9, 909, {"n_particulas": 35}),
    ("PSO_v2", "PSOv2_P35", 10, 1010, {"n_particulas": 35}),
]


def bloquear_suspensao_windows(ativar=True):
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        estado = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if ativar else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(estado)
    except Exception:
        pass


def _worker_pso_v2(tarefa):
    caminho_inst, chave_inst, familia_mh, nome_variante, idx_rodada, seed, limite_tempo, params = tarefa
    inst = load_instance_from_txt(caminho_inst)

    melhor_sol, pool, logger, info = pso_v2(
        inst,
        limite_tempo=limite_tempo,
        n_particulas=params["n_particulas"],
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
        "tempo_alocacao_arrependimento": round(info.get("tempo_alocacao_arrependimento", 0.0), 4),
        "chamadas_alocacao": int(info.get("chamadas_alocacao_arrependimento", 0)),
        "tempo_consolidacao": round(info.get("tempo_consolidacao_facilidades", 0.0), 4),
        "tempo_atualizacao_enxame": round(info.get("tempo_atualizacao_enxame", 0.0), 4),
        "chamadas_enxame": int(info.get("iteracoes_pso", 0)),
        "tempo_avaliacao": round(info.get("tempo_avaliacao", 0.0), 4),
    }

    top_pool = [
        (s.y.astype(np.int8), s.x.astype(np.int32), int(s.custo_total))
        for s in pool.solucoes[:5]
    ]
    return detalhe, reduzir_historico(logger.historico), top_pool


def calcular_resumo(chave_inst, rotulo_mh, lista_detalhes):
    custos_ini = [d["Custo_Inicial"] for d in lista_detalhes]
    custos_fim = [d["Custo_Final"] for d in lista_detalhes]
    tempos = [d["tempo_total"] for d in lista_detalhes]
    melhor_d = min(lista_detalhes, key=lambda r: r["Custo_Final"])

    b_ini = float(np.min(custos_ini))
    best_v = float(np.min(custos_fim))
    gap_pct = ((b_ini - best_v) / best_v) * 100.0
    max_v = float(np.max(custos_fim))
    avg_v = float(np.mean(custos_fim))
    std_v = float(np.std(custos_fim, ddof=1)) if len(custos_fim) > 1 else 0.0
    avg_t = float(np.mean(tempos))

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
        "Best_Fixo": melhor_d["Custo_Fixo"],
        "Best_Transp": melhor_d["Custo_Transporte"],
        "Best_Facs_Abertas": melhor_d["Facilidades_Abertas"],
        "BKS_Lit": BKS_LITERATURA.get(chave_inst, "-"),
    }


def ler_referencia_pso_v1(base_dir, chave_inst):
    arq_det = os.path.join(base_dir, "resultados", f"{chave_inst}_ofc_paralelo", "detalhado_todas_rodadas.csv")
    if not os.path.isfile(arq_det):
        return None
    with open(arq_det, "r", encoding="utf-8") as f:
        linhas_pso = [r for r in csv.DictReader(f) if r["Familia_MH"] == "PSO"]
    if not linhas_pso:
        return None
    finais = [float(r["Custo_Final"]) for r in linhas_pso]
    melhor_r = min(linhas_pso, key=lambda r: int(r["Custo_Final"]))
    return {
        "Best": min(finais),
        "AvgV": float(np.mean(finais)),
        "Best_Fixo": int(melhor_r["Custo_Fixo"]),
        "Best_Transp": int(melhor_r["Custo_Transporte"]),
        "Best_Facs": int(melhor_r["Facilidades_Abertas"]),
    }


def salvar_csv(caminho, linhas):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)


def rodar_experimento_pso_v2(instancias, n_workers=10, tempo_fixo=None, pasta_tag="pso_v2_oficial", reexecutar=False):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dir_saida = os.path.join(base_dir, "resultados", pasta_tag)
    dir_pools = os.path.join(dir_saida, "pools")
    os.makedirs(dir_pools, exist_ok=True)

    arq_ckpt = os.path.join(dir_saida, "historico_pso_v2.json")
    estado = {}
    if not reexecutar and os.path.isfile(arq_ckpt):
        with open(arq_ckpt, "r", encoding="utf-8") as f:
            estado = json.load(f)

    print("====================================================================================")
    print(f"EXECUTOR PARALELO PSO v2 (Arrependimento + Consolidação) — Workers: {n_workers}")
    print(f"Os resultados originais do PSO v1 permanecem 100% preservados!")
    print(f"Saída dedicada: {dir_saida}")
    print("====================================================================================")

    bloquear_suspensao_windows(True)
    t0_geral = time.perf_counter()

    try:
        for nome_inst in instancias:
            caminho_inst = localizar_arquivo_instancia(base_dir, nome_inst)
            chave_inst = os.path.splitext(os.path.basename(caminho_inst))[0]

            if not reexecutar and chave_inst in estado:
                print(f"[PULANDO] {chave_inst} já concluída em '{arq_ckpt}'.")
                continue

            inst = load_instance_from_txt(caminho_inst)
            limite_tempo = float(inst.J) if tempo_fixo is None else float(tempo_fixo)

            print(f"\n--- Iniciando PSO v2 em {chave_inst} (J={inst.J}, I={inst.I}) | Limite: {limite_tempo:.0f}s/rodada ---")
            tarefas = [
                (caminho_inst, chave_inst, fam, var, idx_rod, seed, limite_tempo, params)
                for (fam, var, idx_rod, seed, params) in PLANO_PSO_V2
            ]

            t0_inst = time.perf_counter()
            detalhes_inst = []
            hist_por_var = {}
            pool_inst = ElitePool(tamanho_max=20)

            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futuros = {executor.submit(_worker_pso_v2, t): t for t in tarefas}
                cont = 0
                for fut in as_completed(futuros):
                    cont += 1
                    det, hist, top_pool = fut.result()
                    detalhes_inst.append(det)
                    hist_por_var.setdefault(det["MH"], []).append((det["Rodada"], hist))

                    for y_arr, x_arr, _ in top_pool:
                        sol_rec = Solution(inst, y=y_arr, x=x_arr, verificar_conflitos=False)
                        pool_inst.adicionar(sol_rec, origem=det["MH"], seed=det["Seed"])

                    print(
                        f"  [{cont:02d}/10] {det['MH']:<9} (seed={det['Seed']:4d}) | "
                        f"Ini: {det['Custo_Inicial']:8d} -> Best: {det['Custo_Final']:8d} "
                        f"(Fixo={det['Custo_Fixo']}, Transp={det['Custo_Transporte']}, Abertas={det['Facilidades_Abertas']}) | "
                        f"T={det['tempo_total']:.2f}s [Aloc={det['tempo_alocacao_arrependimento']:.1f}s, Consol={det['tempo_consolidacao']:.1f}s]"
                    )

            detalhes_inst.sort(key=lambda d: d["Rodada"])
            pool_inst.salvar_npz(os.path.join(dir_pools, f"pool_psov2_{chave_inst}.npz"))

            resumo_10_inst = calcular_resumo(chave_inst, "PSO_v2", detalhes_inst)
            ref_v1 = ler_referencia_pso_v1(base_dir, chave_inst)
            if ref_v1 is not None:
                ganho_best = ref_v1["Best"] - resumo_10_inst["Best"]
                diff_facs = resumo_10_inst["Best_Facs_Abertas"] - ref_v1["Best_Facs"]
                print(
                    f"  => Comparação {chave_inst}: PSO v1 Best={ref_v1['Best']:.0f} ({ref_v1['Best_Facs']} facs) "
                    f"vs PSO v2 Best={resumo_10_inst['Best']:.0f} ({resumo_10_inst['Best_Facs_Abertas']} facs) "
                    f"| Redução Custo: {-ganho_best:+.0f} | Facilidades abertas: {diff_facs:+d}"
                )

            metodos_json = {}
            for var_nome in ["PSOv2_P20", "PSOv2_P35"]:
                sub_det = [d for d in detalhes_inst if d["MH"] == var_nome]
                sub_hist = [h for _, h in sorted(hist_por_var.get(var_nome, []), key=lambda x: x[0])]
                if sub_det:
                    metodos_json[var_nome] = {
                        "resumo": calcular_resumo(chave_inst, var_nome, sub_det),
                        "etapas": sub_det,
                        "historicos": sub_hist,
                    }

            estado[chave_inst] = {
                "J": inst.J,
                "I": inst.I,
                "limite_tempo": limite_tempo,
                "resumo_10": resumo_10_inst,
                "comparacao_v1": ref_v1,
                "tempo_parede_s": round(time.perf_counter() - t0_inst, 2),
                "metodos": metodos_json,
            }

            # Atualiza CSVs consolidados a cada instancia
            linhas_res_10 = []
            linhas_comparativo = []
            todos_det = []
            for inst_k in TODAS_INSTANCIAS:
                if inst_k not in estado:
                    continue
                r2 = estado[inst_k]["resumo_10"]
                linhas_res_10.append(r2)
                for m_v in estado[inst_k]["metodos"].values():
                    todos_det.extend(m_v["etapas"])
                r1 = estado[inst_k].get("comparacao_v1")
                if r1:
                    linhas_comparativo.append({
                        "Inst": inst_k,
                        "PSOv1_Best": round(r1["Best"], 2),
                        "PSOv2_Best": r2["Best"],
                        "Melhoria_Best": round(r1["Best"] - r2["Best"], 2),
                        "Melhoria_Pct": round(((r1["Best"] - r2["Best"]) / r1["Best"]) * 100.0, 2),
                        "PSOv1_AvgV": round(r1["AvgV"], 2),
                        "PSOv2_AvgV": r2["AvgV"],
                        "PSOv1_Facs_Abertas": r1["Best_Facs"],
                        "PSOv2_Facs_Abertas": r2["Best_Facs_Abertas"],
                        "PSOv1_Fixo": r1["Best_Fixo"],
                        "PSOv2_Fixo": r2["Best_Fixo"],
                        "BKS_Lit": r2["BKS_Lit"],
                    })

            salvar_csv(os.path.join(dir_saida, "resumo_pso_v2_10_rodadas.csv"), linhas_res_10)
            salvar_csv(os.path.join(dir_saida, "comparativo_pso_v1_vs_v2.csv"), linhas_comparativo)
            salvar_csv(os.path.join(dir_saida, "detalhado_pso_v2_todas_rodadas.csv"), todos_det)
            with open(arq_ckpt, "w", encoding="utf-8") as f:
                json.dump(estado, f, ensure_ascii=False, indent=2)

        print("\n====================================================================================")
        print(f"PSO v2 FINALIZADO em {(time.perf_counter() - t0_geral)/60:.1f} min! Arquivos em: {dir_saida}")
        print("====================================================================================")

    finally:
        bloquear_suspensao_windows(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executor paralelo do PSO v2 (sem alterar resultados do PSO v1)")
    parser.add_argument("--instancias", nargs="+", default=TODAS_INSTANCIAS)
    parser.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--tempo", type=float, default=None)
    parser.add_argument("--tag", type=str, default="pso_v2_oficial")
    parser.add_argument("--reexecutar", action="store_true")
    args = parser.parse_args()

    rodar_experimento_pso_v2(
        instancias=args.instancias,
        n_workers=args.workers,
        tempo_fixo=args.tempo,
        pasta_tag=args.tag,
        reexecutar=args.reexecutar,
    )
