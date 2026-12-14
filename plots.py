import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


CORES_METODOS = {
    "VNS+VND": "#1f77b4",
    "VNS_VND": "#1f77b4",
    "VNS_k4": "#1f77b4",
    "VNS_VND_k8": "#17becf",
    "VNS_k8": "#17becf",
    "PSO": "#ff7f0e",
    "PSO_P20": "#ff7f0e",
    "PSO_P35": "#d62728",
    "PSO_BL": "#2ca02c",
}


def interpolar_curva_tempo(historico, grade_tempo):
    tempos = np.array([pt["tempo"] for pt in historico], dtype=float)
    custos = np.array([pt["melhor_custo"] for pt in historico], dtype=float)
    idx = np.searchsorted(tempos, grade_tempo, side="right") - 1
    idx = np.clip(idx, 0, len(custos) - 1)
    return custos[idx]


def interpolar_curva_passos(historico, grade_passos):
    passos = np.array([pt["passo"] for pt in historico], dtype=float)
    custos = np.array([pt["melhor_custo"] for pt in historico], dtype=float)
    idx = np.searchsorted(passos, grade_passos, side="right") - 1
    idx = np.clip(idx, 0, len(custos) - 1)
    return custos[idx]


def plotar_convergencia_tempo(chave_inst, info_inst, dir_saida):
    limite_t = info_inst["limite_tempo"]
    grade_t = np.linspace(0, limite_t, 200)

    plt.figure(figsize=(9, 5.5))
    for idx, (nome_mh, dados_mh) in enumerate(info_inst["metodos"].items()):
        historicos = dados_mh["historicos"]
        curvas = np.array([interpolar_curva_tempo(h, grade_t) for h in historicos])
        media = curvas.mean(axis=0)
        minimo = curvas.min(axis=0)
        maximo = curvas.max(axis=0)

        cor = CORES_METODOS.get(nome_mh, f"C{idx}")
        plt.plot(grade_t, media, label=f"{nome_mh} (Média)", color=cor, linewidth=2.2)
        plt.fill_between(grade_t, minimo, maximo, color=cor, alpha=0.18, label=f"{nome_mh} (Min-Max)")

    bks = info_inst.get("bks_literatura")
    if bks is not None:
        plt.axhline(bks, color="black", linestyle="--", linewidth=1.4, label=f"BKS Literatura ({bks})")

    plt.title(f"Convergência por Tempo — Instância {chave_inst} (J={info_inst['J']}, I={info_inst['I']})")
    plt.xlabel("Tempo de Execução (s)")
    plt.ylabel("Melhor Custo Encontrado")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, f"convergencia_tempo_{chave_inst}.png"), dpi=200)
    plt.close()


def plotar_convergencia_passos(chave_inst, info_inst, dir_saida):
    plt.figure(figsize=(9, 5.5))
    for idx, (nome_mh, dados_mh) in enumerate(info_inst["metodos"].items()):
        historicos = dados_mh["historicos"]
        max_passo = max(h[-1]["passo"] for h in historicos if h)
        if max_passo <= 0:
            continue
        grade_p = np.linspace(0, max_passo, min(200, int(max_passo) + 1))
        curvas = np.array([interpolar_curva_passos(h, grade_p) for h in historicos])
        media = curvas.mean(axis=0)

        cor = CORES_METODOS.get(nome_mh, f"C{idx}")
        plt.plot(grade_p, media, label=f"{nome_mh} (Média das rodadas)", color=cor, linewidth=2.2)

    bks = info_inst.get("bks_literatura")
    if bks is not None:
        plt.axhline(bks, color="black", linestyle="--", linewidth=1.4, label=f"BKS Literatura ({bks})")

    plt.title(f"Qualidade da Solução x Número de Passos — Instância {chave_inst}")
    plt.xlabel("Número de Passos / Iterações")
    plt.ylabel("Melhor Custo Encontrado")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, f"convergencia_passos_{chave_inst}.png"), dpi=200)
    plt.close()


def plotar_boxplot_rodadas(chave_inst, info_inst, dir_saida):
    nomes = []
    valores = []

    for nome_mh, dados_mh in info_inst["metodos"].items():
        nomes.append(nome_mh)
        finais = [d["Custo_Final"] for d in dados_mh["etapas"]]
        valores.append(finais)

    plt.figure(figsize=(8, 5.2))
    box = plt.boxplot(valores, patch_artist=True, showmeans=True)
    plt.xticks(range(1, len(nomes) + 1), nomes)

    for idx, patch in enumerate(box["boxes"]):
        cor = CORES_METODOS.get(nomes[idx], f"C{idx}")
        patch.set_facecolor(cor)
        patch.set_alpha(0.45)

    for idx, finais in enumerate(valores, start=1):
        jitter = np.linspace(-0.08, 0.08, len(finais))
        plt.scatter(np.full(len(finais), idx) + jitter, finais, color="black", alpha=0.7, s=22, zorder=3)

    bks = info_inst.get("bks_literatura")
    if bks is not None:
        plt.axhline(bks, color="black", linestyle="--", linewidth=1.3, label=f"BKS Literatura ({bks})")
        plt.legend()

    plt.title(f"Distribuição dos Custos Finais (10 Rodadas) — Instância {chave_inst}")
    plt.ylabel("Custo Total Final")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, f"boxplot_10_rodadas_{chave_inst}.png"), dpi=200)
    plt.close()


def plotar_decomposicao_tempo(chave_inst, info_inst, dir_saida):
    """Mostra a decomposição detalhada do tempo médio gasto em cada subetapa."""
    nomes = []
    t_ini = []
    t_n1 = []
    t_n2 = []
    t_n3 = []
    t_aloc_pso = []
    t_pert_enx = []
    t_outros = []

    for nome_mh, dados_mh in info_inst["metodos"].items():
        etapas = dados_mh["etapas"]
        nomes.append(nome_mh)
        m_ini = np.mean([e.get("tempo_construcao_inicial", 0.0) for e in etapas])
        m_n1 = np.mean([e.get("tempo_vnd_n1", 0.0) for e in etapas])
        m_n2 = np.mean([e.get("tempo_vnd_n2", 0.0) for e in etapas])
        m_n3 = np.mean([e.get("tempo_vnd_n3", 0.0) for e in etapas])
        m_bl_tot = np.mean([e.get("tempo_busca_local", 0.0) for e in etapas])

        # Compatibilidade caso o JSON tenha sido gerado antes de separar N1/N2/N3
        if (m_n1 + m_n2 + m_n3) == 0.0 and m_bl_tot > 0.0:
            m_n1 = m_bl_tot

        m_aloc = np.mean([e.get("tempo_alocacao_gulosa", 0.0) for e in etapas])
        m_pe = np.mean([e.get("tempo_perturbacao", 0.0) + e.get("tempo_atualizacao_enxame", 0.0) for e in etapas])
        m_tot = np.mean([e.get("tempo_total", 0.0) for e in etapas])
        soma_partes = m_ini + m_n1 + m_n2 + m_n3 + m_aloc + m_pe
        resto = max(0.0, m_tot - soma_partes)

        t_ini.append(m_ini)
        t_n1.append(m_n1)
        t_n2.append(m_n2)
        t_n3.append(m_n3)
        t_aloc_pso.append(m_aloc)
        t_pert_enx.append(m_pe)
        t_outros.append(resto)

    y_pos = np.arange(len(nomes))
    acum = np.zeros(len(nomes))

    plt.figure(figsize=(9.5, 5.2))
    segmentos = [
        (np.array(t_ini), "Construção Inicial", "#4c78a8"),
        (np.array(t_n1), "VND — N1 (Realocação) / BL", "#f58518"),
        (np.array(t_n2), "VND — N2 (Swap Clientes)", "#e45756"),
        (np.array(t_n3), "VND — N3 (Estrutura Facilidades)", "#72b7b2"),
        (np.array(t_aloc_pso), "PSO — Alocação Gulosa", "#eec170"),
        (np.array(t_pert_enx), "VNS Perturbação / PSO Enxame", "#54a24b"),
        (np.array(t_outros), "Controle / Outros", "#bab0ac"),
    ]

    for valores_seg, rotulo, cor in segmentos:
        if np.any(valores_seg > 0.001):
            plt.barh(y_pos, valores_seg, left=acum, label=rotulo, color=cor)
            acum = acum + valores_seg

    plt.yticks(y_pos, nomes)
    plt.xlabel("Tempo Médio Gasto (s)")
    plt.title(f"Decomposição Detalhada do Tempo por Etapa — Instância {chave_inst}")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_saida, f"decomposicao_tempo_{chave_inst}.png"), dpi=200)
    plt.close()


def gerar_todos_graficos(tag="oficial"):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    arq_json = os.path.join(base_dir, "resultados", f"historico_convergencia_{tag}.json")
    if not os.path.isfile(arq_json):
        raise FileNotFoundError(f"Arquivo '{arq_json}' não encontrado. Rode experimentos.py primeiro.")

    dir_graficos = os.path.join(base_dir, "resultados", f"graficos_{tag}")
    os.makedirs(dir_graficos, exist_ok=True)

    with open(arq_json, "r", encoding="utf-8") as f:
        dados = json.load(f)

    for chave_inst, info_inst in dados.items():
        plotar_convergencia_tempo(chave_inst, info_inst, dir_graficos)
        plotar_convergencia_passos(chave_inst, info_inst, dir_graficos)
        plotar_boxplot_rodadas(chave_inst, info_inst, dir_graficos)
        plotar_decomposicao_tempo(chave_inst, info_inst, dir_graficos)
        print(f"Gráficos gerados para {chave_inst} em '{dir_graficos}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador de gráficos dos experimentos CFLP")
    parser.add_argument("--tag", type=str, default="oficial", help="Tag usada ao rodar experimentos.py")
    args = parser.parse_args()
    gerar_todos_graficos(tag=args.tag)
