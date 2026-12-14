import os
import sys
import csv
import json
import argparse
import numpy as np

from instance import load_instance_from_txt
from vns_vnd import vns_vnd
from pso import pso


SEEDS_PADRAO = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

# Melhores solucoes reportadas na competicao MESS-2020-1 / Ceschia & Schaerf (2024) (wlp01 a wlp13)
BKS_LITERATURA = {
    "I_50": 29002,
    "I_100": 53838,
    "I_150": 65358,
    "I_200": 85882,
    "I_250": 105814,
    "I_300": 113499,
    "I_400": 164847,
    "I_500": 191002,
    "I_600": 222176,
    "I_700": 249110,
    "I_800": 293179,
    "I_900": 301602,
    "I_1000": 319647,
}


def obter_catalogo_metodos():
    return {
        "VNS_VND": lambda inst, t, seed: vns_vnd(
            inst, limite_tempo=t, k_max=4, seed=seed, first_improvement=True, nome_variante="VNS_VND"
        ),
        "VNS_VND_k8": lambda inst, t, seed: vns_vnd(
            inst, limite_tempo=t, k_max=8, seed=seed, first_improvement=True, nome_variante="VNS_VND_k8"
        ),
        "PSO_P20": lambda inst, t, seed: pso(
            inst, limite_tempo=t, n_particulas=20, refinar_gbest=False, seed=seed, nome_variante="PSO_P20"
        ),
        "PSO_P35": lambda inst, t, seed: pso(
            inst, limite_tempo=t, n_particulas=35, refinar_gbest=False, seed=seed, nome_variante="PSO_P35"
        ),
        "PSO_BL": lambda inst, t, seed: pso(
            inst, limite_tempo=t, n_particulas=20, refinar_gbest=True, seed=seed, nome_variante="PSO_BL"
        ),
    }


def localizar_arquivo_instancia(base_dir, nome_inst):
    candidatos = [
        os.path.join(base_dir, "instances", f"{nome_inst}.txt"),
        os.path.join(base_dir, "instances", nome_inst),
        os.path.join(base_dir, f"{nome_inst}.txt"),
        os.path.join(base_dir, nome_inst),
    ]
    for c in candidatos:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Arquivo da instância '{nome_inst}' não encontrado em {base_dir}.")


def reduzir_historico(historico, max_pontos=300):
    """Compacta o histórico de convergência mantendo pontos-chave caso haja milhares de passos."""
    if len(historico) <= max_pontos:
        return historico
    indices = np.linspace(0, len(historico) - 1, max_pontos, dtype=int)
    indices = sorted(set(indices))
    return [historico[idx] for idx in indices]


def gerar_latex_tabelas(linhas_resumo, linhas_detalhadas, caminho_tex):
    tex = []
    tex.append("% Tabelas geradas automaticamente para o relatorio / apresentacao\n")
    tex.append("\\begin{table}[htbp]\n\\centering\n")
    tex.append("\\caption{Tabela comparativa de métricas de desempenho para 10 rodadas.}\n")
    tex.append("\\begin{tabular}{llrrrrrrr}\n\\hline\n")
    tex.append("Inst & MH & BIni & Best & Gap (\\%) & Max & AvgV & StdV & AvgT (s) \\\\\n\\hline\n")
    for r in linhas_resumo:
        inst_lbl = r["Inst"].replace("_", "\\_")
        mh_lbl = r["MH"].replace("_", "\\_")
        tex.append(
            f"{inst_lbl} & {mh_lbl} & {r['BIni']:.2f} & {r['Best']:.2f} & "
            f"{r['Gap_pct']:.2f}\\% & {r['Max']:.2f} & {r['AvgV']:.2f} & "
            f"{r['StdV']:.2f} & {r['AvgT']:.2f} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n\n")

    tex.append("\\begin{table}[htbp]\n\\centering\n\\scriptsize\n")
    tex.append("\\caption{Resultados individuais das execuções e decomposição de tempo por etapa.}\n")
    tex.append("\\begin{tabular}{llrrrrrrrr}\n\\hline\n")
    tex.append("Inst & MH & Rodada & Seed & Custo Ini & Custo Best & T. Ini (s) & T. Refin/Aloc (s) & T. Pert/Enx (s) & T. Total (s) \\\\\n\\hline\n")
    for d in linhas_detalhadas:
        inst_lbl = d["Inst"].replace("_", "\\_")
        mh_lbl = d["MH"].replace("_", "\\_")
        t_refin = d["tempo_busca_local"] + d["tempo_alocacao_gulosa"]
        t_pert = d["tempo_perturbacao"] + d["tempo_atualizacao_enxame"]
        tex.append(
            f"{inst_lbl} & {mh_lbl} & {d['Rodada']} & {d['Seed']} & "
            f"{d['Custo_Inicial']} & {d['Custo_Final']} & {d['tempo_construcao_inicial']:.2f} & "
            f"{t_refin:.2f} & {t_pert:.2f} & {d['tempo_total']:.2f} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n")

    with open(caminho_tex, "w", encoding="utf-8") as f:
        f.writelines(tex)


def executar_experimentos(instancias, metodos_escolhidos, n_rodadas=10, tempo_fixo=None, tag="oficial"):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dir_resultados = os.path.join(base_dir, "resultados")
    os.makedirs(dir_resultados, exist_ok=True)

    catalogo = obter_catalogo_metodos()
    seeds = SEEDS_PADRAO[:n_rodadas]
    if len(seeds) < n_rodadas:
        seeds += [1000 + 111 * k for k in range(1, n_rodadas - len(seeds) + 1)]

    linhas_resumo = []
    linhas_detalhadas = []
    dados_convergencia = {}

    for nome_inst in instancias:
        caminho_inst = localizar_arquivo_instancia(base_dir, nome_inst)
        chave_inst = os.path.splitext(os.path.basename(caminho_inst))[0]

        # Leitura do arquivo fora da contagem de tempo da meta-heuristica
        inst = load_instance_from_txt(caminho_inst)
        limite_tempo = float(inst.J) if tempo_fixo is None else float(tempo_fixo)

        print(f"\n==========================================================================")
        print(f"Instância: {chave_inst} | Facilidades: {inst.J} | Clientes: {inst.I} | Conflitos: {inst.n_conflitos}")
        print(f"Condição de parada: {limite_tempo:.1f}s por rodada | Rodadas: {n_rodadas}")
        print(f"==========================================================================")

        dados_convergencia[chave_inst] = {
            "J": inst.J,
            "I": inst.I,
            "limite_tempo": limite_tempo,
            "bks_literatura": BKS_LITERATURA.get(chave_inst),
            "metodos": {},
        }

        for nome_mh in metodos_escolhidos:
            if nome_mh not in catalogo:
                raise ValueError(f"Método '{nome_mh}' inválido. Opções: {list(catalogo.keys())}")

            func_mh = catalogo[nome_mh]
            custos_iniciais = []
            custos_finais = []
            tempos_totais = []
            historicos_rodadas = []
            decomposicao_etapas = []

            print(f"\n-> Executando {nome_mh} em {chave_inst}...")
            for idx_rodada, seed in enumerate(seeds, start=1):
                melhor_sol, pool, logger, info = func_mh(inst, limite_tempo, seed)

                if not melhor_sol.viavel:
                    print(f"   [AVISO] Solução inviável na rodada {idx_rodada} (seed {seed})!")

                c_ini = info["custo_inicial"]
                c_fim = info["custo_final"]
                t_tot = info["tempo_total"]

                custos_iniciais.append(c_ini)
                custos_finais.append(c_fim)
                tempos_totais.append(t_tot)
                historicos_rodadas.append(reduzir_historico(logger.historico))

                detalhe = {
                    "Inst": chave_inst,
                    "MH": nome_mh,
                    "Rodada": idx_rodada,
                    "Seed": seed,
                    "Viavel": melhor_sol.viavel,
                    "Custo_Inicial": c_ini,
                    "Custo_Final": c_fim,
                    "Custo_Fixo": melhor_sol.custo_fixo,
                    "Custo_Transporte": melhor_sol.custo_transporte,
                    "Facilidades_Abertas": int(melhor_sol.y.sum()),
                    "Tam_Pool_Elite": len(pool.solucoes),
                    "Passos_Registros": len(logger.historico),
                    "tempo_total": round(t_tot, 4),
                    "tempo_construcao_inicial": round(info.get("tempo_construcao_inicial", 0.0), 4),
                    "tempo_busca_local": round(info.get("tempo_busca_local", 0.0), 4),
                    "chamadas_busca_local": info.get("chamadas_busca_local", 0),
                    "tempo_vnd_n1": round(info.get("tempo_vnd_n1_realocacao", 0.0), 4),
                    "tempo_vnd_n2": round(info.get("tempo_vnd_n2_swap", 0.0), 4),
                    "tempo_vnd_n3": round(info.get("tempo_vnd_n3_facilidades", 0.0), 4),
                    "tempo_alocacao_gulosa": round(info.get("tempo_alocacao_gulosa", 0.0), 4),
                    "chamadas_alocacao_gulosa": info.get("chamadas_alocacao_gulosa", 0),
                    "tempo_perturbacao": round(info.get("tempo_perturbacao", 0.0), 4),
                    "chamadas_perturbacao": info.get("chamadas_perturbacao", 0),
                    "tempo_atualizacao_enxame": round(info.get("tempo_atualizacao_enxame", 0.0), 4),
                    "chamadas_enxame": info.get("iteracoes_pso", 0),
                    "tempo_avaliacao": round(info.get("tempo_avaliacao", 0.0), 4),
                    "chamadas_avaliacao": info.get("chamadas_avaliacao", 0),
                }
                linhas_detalhadas.append(detalhe)
                decomposicao_etapas.append(detalhe)

                if "VNS" in nome_mh:
                    resumo_etapa = (
                        f"VNS-Shake: {detalhe['tempo_perturbacao']:4.2f}s ({detalhe['chamadas_perturbacao']}x) | "
                        f"VND({detalhe['chamadas_busca_local']}x): N1={detalhe['tempo_vnd_n1']:4.2f}s, "
                        f"N2={detalhe['tempo_vnd_n2']:4.2f}s, N3={detalhe['tempo_vnd_n3']:4.2f}s"
                    )
                else:
                    resumo_etapa = (
                        f"Enxame({detalhe['chamadas_enxame']}g): {detalhe['tempo_atualizacao_enxame']:4.2f}s | "
                        f"AlocGul: {detalhe['tempo_alocacao_gulosa']:4.2f}s | "
                        f"BL: {detalhe['tempo_busca_local']:4.2f}s | Aval: {detalhe['tempo_avaliacao']:4.2f}s"
                    )

                print(
                    f"   Rodada {idx_rodada:02d}/{n_rodadas} (seed={seed:4d}) | "
                    f"Ini: {c_ini:8d} | Best: {c_fim:8d} | T: {t_tot:6.2f}s [{resumo_etapa}]"
                )

            b_ini = float(np.min(custos_iniciais))
            best_val = float(np.min(custos_finais))
            gap_pct = ((b_ini - best_val) / best_val) * 100.0
            max_val = float(np.max(custos_finais))
            avg_val = float(np.mean(custos_finais))
            std_val = float(np.std(custos_finais, ddof=1)) if len(custos_finais) > 1 else 0.0
            avg_t = float(np.mean(tempos_totais))
            bks_ref = BKS_LITERATURA.get(chave_inst)

            resumo = {
                "Inst": chave_inst,
                "MH": nome_mh,
                "BIni": round(b_ini, 2),
                "Best": round(best_val, 2),
                "Gap_pct": round(gap_pct, 2),
                "Max": round(max_val, 2),
                "AvgV": round(avg_val, 2),
                "StdV": round(std_val, 2),
                "AvgT": round(avg_t, 2),
                "BKS_Lit": bks_ref if bks_ref is not None else "-",
            }
            linhas_resumo.append(resumo)

            dados_convergencia[chave_inst]["metodos"][nome_mh] = {
                "resumo": resumo,
                "historicos": historicos_rodadas,
                "etapas": decomposicao_etapas,
            }

    # Impressao da tabela resumo no padrao solicitado pela professora (+ coluna BKS de referencia)
    print("\n======================================================================================================")
    print("TABELA COMPARATIVA DE MÉTRICAS DE DESEMPENHO PARA AS RODADAS EXECUTADAS")
    print("======================================================================================================")
    cabecalho = f"{'Inst':<8} | {'MH':<12} | {'BIni':>10} | {'Best':>10} | {'Gap':>8} | {'Max':>10} | {'AvgV':>10} | {'StdV':>8} | {'AvgT(s)':>8} | {'BKS_Lit':>9}"
    print(cabecalho)
    print("-" * len(cabecalho))
    for r in linhas_resumo:
        bks_str = f"{r['BKS_Lit']}"
        print(
            f"{r['Inst']:<8} | {r['MH']:<12} | {r['BIni']:10.2f} | {r['Best']:10.2f} | "
            f"{r['Gap_pct']:7.2f}% | {r['Max']:10.2f} | {r['AvgV']:10.2f} | {r['StdV']:8.2f} | "
            f"{r['AvgT']:8.2f} | {bks_str:>9}"
        )
    print("======================================================================================================\n")

    print("======================================================================================================")
    print("DECOMPOSIÇÃO MÉDIA DE TEMPO POR ETAPA (EM SEGUNDOS)")
    print("======================================================================================================")
    for chave_inst, d_inst in dados_convergencia.items():
        for nome_mh, d_mh in d_inst["metodos"].items():
            et = d_mh["etapas"]
            m_ini = np.mean([x["tempo_construcao_inicial"] for x in et])
            m_tt = np.mean([x["tempo_total"] for x in et])
            m_av = np.mean([x["tempo_avaliacao"] for x in et])
            if "VNS" in nome_mh:
                m_sh = np.mean([x["tempo_perturbacao"] for x in et])
                c_sh = np.mean([x["chamadas_perturbacao"] for x in et])
                m_n1 = np.mean([x["tempo_vnd_n1"] for x in et])
                m_n2 = np.mean([x["tempo_vnd_n2"] for x in et])
                m_n3 = np.mean([x["tempo_vnd_n3"] for x in et])
                c_vnd = np.mean([x["chamadas_busca_local"] for x in et])
                print(
                    f"{chave_inst:<7} | {nome_mh:<11} | Ini: {m_ini:5.3f}s | VNS-Shake: {m_sh:5.2f}s ({c_sh:4.0f}x) | "
                    f"VND ({c_vnd:4.0f}x): [N1={m_n1:5.2f}s, N2={m_n2:5.2f}s, N3={m_n3:5.2f}s] | "
                    f"(Aval interna: {m_av:4.2f}s) | Total: {m_tt:6.2f}s"
                )
            else:
                m_enx = np.mean([x["tempo_atualizacao_enxame"] for x in et])
                c_enx = np.mean([x["chamadas_enxame"] for x in et])
                m_aloc = np.mean([x["tempo_alocacao_gulosa"] for x in et])
                c_aloc = np.mean([x["chamadas_alocacao_gulosa"] for x in et])
                m_bl = np.mean([x["tempo_busca_local"] for x in et])
                print(
                    f"{chave_inst:<7} | {nome_mh:<11} | Ini: {m_ini:5.3f}s | Enxame: {m_enx:5.2f}s ({c_enx:4.0f} ger) | "
                    f"AlocGulosa: {m_aloc:5.2f}s ({c_aloc:5.0f}x) | BL-gbest: {m_bl:4.2f}s | "
                    f"(Aval interna: {m_av:4.2f}s) | Total: {m_tt:6.2f}s"
                )
    print("======================================================================================================\n")

    # Salvamento dos arquivos de resultado (fora do tempo das meta-heuristicas)
    arq_resumo = os.path.join(dir_resultados, f"resumo_{tag}.csv")
    arq_detalhe = os.path.join(dir_resultados, f"detalhado_10_rodadas_{tag}.csv")
    arq_json = os.path.join(dir_resultados, f"historico_convergencia_{tag}.json")
    arq_tex = os.path.join(dir_resultados, f"tabelas_{tag}.tex")

    if linhas_resumo:
        with open(arq_resumo, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas_resumo[0].keys()))
            writer.writeheader()
            writer.writerows(linhas_resumo)

    if linhas_detalhadas:
        with open(arq_detalhe, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas_detalhadas[0].keys()))
            writer.writeheader()
            writer.writerows(linhas_detalhadas)

    with open(arq_json, "w", encoding="utf-8") as f:
        json.dump(dados_convergencia, f, ensure_ascii=False, indent=2)

    gerar_latex_tabelas(linhas_resumo, linhas_detalhadas, arq_tex)

    print(f"Arquivos salvos em '{dir_resultados}':")
    print(f"  - Resumo CSV   : {os.path.basename(arq_resumo)}")
    print(f"  - Detalhado CSV: {os.path.basename(arq_detalhe)}")
    print(f"  - Tabelas LaTeX: {os.path.basename(arq_tex)}")
    print(f"  - Histórico    : {os.path.basename(arq_json)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executor de experimentos CFLP com Conflitos")
    parser.add_argument(
        "--instancias",
        nargs="+",
        default=["I_50"],
        help="Lista de instâncias para rodar (ex: I_50 I_100 I_150)",
    )
    parser.add_argument(
        "--metodos",
        nargs="+",
        default=["VNS_VND", "PSO_P20", "PSO_BL"],
        help="Métodos/variantes a executar (opções: VNS_VND, VNS_VND_k8, PSO_P20, PSO_P35, PSO_BL)",
    )
    parser.add_argument(
        "--rodadas",
        type=int,
        default=10,
        help="Número de execuções independentes com sementes distintas (padrão: 10)",
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=None,
        help="Sobrescreve o limite de tempo em segundos (se omitido, usa J segundos conforme regra oficial)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="oficial",
        help="Sufixo para nomear os arquivos de saída em resultados/",
    )

    args = parser.parse_args()
    executar_experimentos(
        instancias=args.instancias,
        metodos_escolhidos=args.metodos,
        n_rodadas=args.rodadas,
        tempo_fixo=args.tempo,
        tag=args.tag,
    )
