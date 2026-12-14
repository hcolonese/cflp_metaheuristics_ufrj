import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import json
import time
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from instance import load_instance_from_txt
from solution import Solution, ElitePool, StageTimer
from vns_vnd import vnd, construir_conjuntos_atendidos
from experimentos import BKS_LITERATURA, localizar_arquivo_instancia


TODAS_INSTANCIAS = [
    "I_50", "I_100", "I_150", "I_200", "I_250", "I_300",
    "I_400", "I_500", "I_600", "I_700", "I_800", "I_900", "I_1000",
]


def realocar_guiado_por_elite(instance, y_alvo, sol_atual, sol_guia, timer=None):
    """
    Reconstrói uma matriz de fluxo viável x para a configuração binária y_alvo
    combinando a herança de fluxos compatíveis de sol_atual e sol_guia com alocação gulosa.
    """
    t0 = time.perf_counter()
    y = np.array(y_alvo, dtype=int)

    # Garante capacidade total suficiente abrindo facilidades de sol_guia ou menor CustoFixo/Cap
    cap_total = int(np.dot(instance.capacidades, y))
    if cap_total < instance.demanda_total:
        preferidas = [j for j in range(instance.J) if y[j] == 0 and sol_guia.y[j] == 1]
        outras = [int(j) for j in instance.ordem_custo_cap if y[int(j)] == 0 and int(j) not in preferidas]
        for j in preferidas + outras:
            y[j] = 1
            cap_total += int(instance.capacidades[j])
            if cap_total >= instance.demanda_total:
                break

    x = np.zeros((instance.I, instance.J), dtype=int)
    demanda_rest = instance.demandas.copy()
    cap_rest = instance.capacidades * y
    atendidos = [set() for _ in range(instance.J)]

    abertas = [j for j in range(instance.J) if y[j] == 1]

    # 1. Herda fluxos consensuais ou mais baratos entre sol_guia e sol_atual nas facilidades abertas
    for j in abertas:
        if cap_rest[j] == 0:
            continue
        # Prioriza clientes que sol_guia atende em j, seguidos pelos de sol_atual
        cand_guia = np.flatnonzero(sol_guia.x[:, j] > 0)
        cand_atual = np.flatnonzero(sol_atual.x[:, j] > 0)
        candidatos = list(cand_guia) + [int(i) for i in cand_atual if sol_guia.x[int(i), j] == 0]

        # Ordena candidatos pelo menor custo de transporte na facilidade j
        candidatos.sort(key=lambda i: int(instance.custos_transporte[i, j]))

        for i in candidatos:
            if demanda_rest[i] == 0 or cap_rest[j] == 0:
                continue
            if instance.conflitos[i].isdisjoint(atendidos[j]):
                alvo_qtd = int(sol_guia.x[i, j]) if sol_guia.x[i, j] > 0 else int(sol_atual.x[i, j])
                envio = int(min(alvo_qtd, demanda_rest[i], cap_rest[j]))
                if envio > 0:
                    x[i, j] += envio
                    demanda_rest[i] -= envio
                    cap_rest[j] -= envio
                    atendidos[j].add(i)

    # 2. Completa qualquer demanda residual priorizando clientes com mais conflitos e menor transporte
    pendentes = [i for i in range(instance.I) if demanda_rest[i] > 0]
    pendentes.sort(key=lambda i: (len(instance.conflitos[i]), int(demanda_rest[i])), reverse=True)

    for i in pendentes:
        conflitos_i = instance.conflitos[i]
        for j in instance.ordem_transp_cliente[i]:
            j_int = int(j)
            if cap_rest[j_int] == 0:
                continue
            if conflitos_i.isdisjoint(atendidos[j_int]):
                envio = int(min(demanda_rest[i], cap_rest[j_int]))
                x[i, j_int] += envio
                demanda_rest[i] -= envio
                cap_rest[j_int] -= envio
                atendidos[j_int].add(i)
                if demanda_rest[i] == 0:
                    break

    # 3. Fallback de seguranca caso conflitos exijam abrir facilidade adicional
    if np.sum(demanda_rest) > 0:
        ainda_pend = [i for i in range(instance.I) if demanda_rest[i] > 0]
        for j in instance.ordem_custo_cap:
            if not ainda_pend:
                break
            j_int = int(j)
            if y[j_int] == 0:
                y[j_int] = 1
                cap_rest[j_int] = instance.capacidades[j_int]
            novos = []
            for i in ainda_pend:
                if demanda_rest[i] > 0 and cap_rest[j_int] > 0:
                    if instance.conflitos[i].isdisjoint(atendidos[j_int]):
                        envio = int(min(demanda_rest[i], cap_rest[j_int]))
                        x[i, j_int] += envio
                        demanda_rest[i] -= envio
                        cap_rest[j_int] -= envio
                        atendidos[j_int].add(i)
                if demanda_rest[i] > 0:
                    novos.append(i)
            ainda_pend = novos

    y = np.where(x.sum(axis=0) > 0, 1, 0)
    if timer is not None:
        timer.registrar("pr_reconstrucao", time.perf_counter() - t0)

    return Solution(instance, y=y, x=x, timer=timer, verificar_conflitos=False)


def relink_par(instance, sol_ini, sol_guia, rng, timer, limite_tempo, max_candidatos_passo=6):
    """
    Constrói uma trajetória (Backward/Mixed Path Relinking) de sol_ini até sol_guia
    reduzindo iterativamente a diferença simétrica entre os vetores de abertura y.
    """
    y_atual = sol_ini.y.copy()
    y_guia = sol_guia.y.copy()
    sol_corrente = sol_ini.copy()

    melhor_intermediaria = None
    melhor_custo_inter = float("inf")
    passos_dados = 0

    while timer.decorrido() < limite_tempo:
        para_abrir = [j for j in range(instance.J) if y_atual[j] == 0 and y_guia[j] == 1]
        para_fechar = [j for j in range(instance.J) if y_atual[j] == 1 and y_guia[j] == 0]

        dist_restante = len(para_abrir) + len(para_fechar)
        if dist_restante <= 1:
            break

        # Ordena candidatas a abrir pela melhor razao CustoFixo/Cap e candidatas a fechar pela pior razao
        para_abrir.sort(key=lambda j: instance.custos_fixos[j] / instance.capacidades[j])
        para_fechar.sort(key=lambda j: instance.custos_fixos[j] / instance.capacidades[j], reverse=True)

        movimentos_y = []
        cap_atual = int(np.dot(instance.capacidades, y_atual))

        # Candidatos de fechamento puro (se sobrar capacidade suficiente)
        for j_out in para_fechar[: max_candidatos_passo // 2]:
            if cap_atual - int(instance.capacidades[j_out]) >= instance.demanda_total:
                y_cand = y_atual.copy()
                y_cand[j_out] = 0
                movimentos_y.append((y_cand, None, j_out))

        # Candidatos de troca simultanea (fecha 1 de sol_ini e abre 1 de sol_guia)
        if para_abrir and para_fechar:
            pares_troca = []
            for j_in in para_abrir[:4]:
                for j_out in para_fechar[:4]:
                    if cap_atual + int(instance.capacidades[j_in]) - int(instance.capacidades[j_out]) >= instance.demanda_total:
                        pares_troca.append((j_in, j_out))
            rng.shuffle(pares_troca)
            for j_in, j_out in pares_troca[:max_candidatos_passo]:
                y_cand = y_atual.copy()
                y_cand[j_in] = 1
                y_cand[j_out] = 0
                movimentos_y.append((y_cand, j_in, j_out))

        # Candidatos de abertura pura (caso nenhum movimento anterior seja viavel em capacidade)
        if not movimentos_y and para_abrir:
            for j_in in para_abrir[:max_candidatos_passo]:
                y_cand = y_atual.copy()
                y_cand[j_in] = 1
                movimentos_y.append((y_cand, j_in, None))

        if not movimentos_y:
            break

        melhor_passo_sol = None
        melhor_y_escolhido = None
        for y_cand, j_in, j_out in movimentos_y[:max_candidatos_passo]:
            if timer.decorrido() >= limite_tempo:
                break
            sol_cand = realocar_guiado_por_elite(instance, y_cand, sol_corrente, sol_guia, timer=timer)
            if melhor_passo_sol is None or sol_cand.custo_total < melhor_passo_sol.custo_total:
                melhor_passo_sol = sol_cand
                melhor_y_escolhido = y_cand

        if melhor_passo_sol is None:
            break

        # Avanca y_atual monotonicamente na direcao de y_guia para garantir finitude do caminho
        y_atual = melhor_y_escolhido
        sol_corrente = melhor_passo_sol
        passos_dados += 1

        if sol_corrente.viavel and sol_corrente.custo_total < melhor_custo_inter:
            melhor_custo_inter = sol_corrente.custo_total
            melhor_intermediaria = sol_corrente.copy()

    return melhor_intermediaria, passos_dados


def path_relinking_em_pool(instance, pool, limite_tempo=None, max_pares=12, seed=777):
    """
    Executa Path Relinking sobre os melhores pares estruturalmente distintos do ElitePool,
    aplicando busca local VND nas melhores soluções intermediárias descobertas.
    """
    if limite_tempo is None:
        limite_tempo = max(10.0, 0.15 * float(instance.J))

    rng = random.Random(seed)
    timer = StageTimer()

    if len(pool.solucoes) < 2:
        melhor = pool.melhor()
        return melhor, {"ganho": 0, "pares_explorados": 0, "passos_caminho": 0, "tempo_total": 0.0}

    custo_antes = int(pool.melhor().custo_total)
    melhor_global = pool.melhor().copy()

    # Seleciona pares com configuracoes de abertura y distintas (distancia Hamming >= 2)
    pares_candidatos = []
    n_sol = len(pool.solucoes)
    for idx_guia in range(n_sol):
        for idx_ini in range(idx_guia + 1, n_sol):
            s_guia = pool.solucoes[idx_guia]  # Melhor custo = guia (Backward PR)
            s_ini = pool.solucoes[idx_ini]    # Pior custo = origem
            dist_h = int(np.sum(s_guia.y != s_ini.y))
            if dist_h >= 2:
                pares_candidatos.append((s_guia.custo_total + s_ini.custo_total, -dist_h, idx_ini, idx_guia, dist_h))

    # Prioriza pares de alta qualidade e boa diversidade estrutural
    pares_candidatos.sort()

    pares_explorados = 0
    total_passos = 0
    chamadas_vnd_pr = 0
    candidatas_refinamento = []

    # Fase 1: Explora as trajetorias entre os pares de elite (ate 55% do orcamento de tempo do PR)
    orcamento_caminhos = 0.55 * limite_tempo
    for _, _, idx_ini, idx_guia, _ in pares_candidatos[:max_pares]:
        if timer.decorrido() >= orcamento_caminhos:
            break

        s_ini = pool.solucoes[idx_ini]
        s_guia = pool.solucoes[idx_guia]
        pares_explorados += 1

        intermediaria, passos = relink_par(
            instance, s_ini, s_guia, rng=rng, timer=timer, limite_tempo=orcamento_caminhos
        )
        total_passos += passos
        if intermediaria is not None:
            candidatas_refinamento.append(intermediaria)

        if pares_explorados <= 4 and timer.decorrido() < orcamento_caminhos:
            inter_fwd, passos_f = relink_par(
                instance, s_guia, s_ini, rng=rng, timer=timer, limite_tempo=orcamento_caminhos
            )
            total_passos += passos_f
            if inter_fwd is not None:
                candidatas_refinamento.append(inter_fwd)

    # Fase 2: Intensificacao com busca local VND nas melhores solucoes intermediarias encontradas
    candidatas_refinamento.sort(key=lambda s: s.custo_total)
    for cand in candidatas_refinamento:
        if timer.decorrido() >= limite_tempo:
            break
        refinada, _ = vnd(cand, rng=rng, pool=pool, timer=timer, first_improvement=True)
        chamadas_vnd_pr += 1
        if refinada.viavel and refinada.custo_total < melhor_global.custo_total:
            melhor_global = refinada.copy()
            pool.adicionar(melhor_global, origem="PathRelinking", seed=seed)

    melhor_global.avaliar(verificar_conflitos=True)
    resumo = timer.resumo_dict()
    resumo["custo_antes_pr"] = custo_antes
    resumo["custo_apos_pr"] = int(melhor_global.custo_total)
    resumo["ganho_absoluto"] = custo_antes - int(melhor_global.custo_total)
    resumo["ganho_pct"] = round(((custo_antes - melhor_global.custo_total) / custo_antes) * 100.0, 4)
    resumo["pares_explorados"] = pares_explorados
    resumo["passos_caminho"] = total_passos
    resumo["chamadas_vnd_pr"] = chamadas_vnd_pr
    resumo["viavel"] = bool(melhor_global.viavel)
    return melhor_global, resumo


def _worker_pr_instancia(args):
    base_dir, nome_inst, fator_tempo = args
    caminho_inst = localizar_arquivo_instancia(base_dir, nome_inst)
    chave_inst = os.path.splitext(os.path.basename(caminho_inst))[0]

    # Localiza o pool salvo da instancia
    candidatos_pool = [
        os.path.join(base_dir, "resultados", f"{chave_inst}_ofc_paralelo", "pools", f"pool_{chave_inst}.npz"),
        os.path.join(base_dir, "resultados", "execucao_completa", "pools", f"pool_{chave_inst}.npz"),
    ]
    caminho_pool = next((p for p in candidatos_pool if os.path.isfile(p)), None)
    if caminho_pool is None:
        raise FileNotFoundError(f"Pool salvo não encontrado para {chave_inst}.")

    inst = load_instance_from_txt(caminho_inst)
    pool = ElitePool.carregar_npz(inst, caminho_pool, tamanho_max=25)

    # Adiciona tambem solucoes diversificadas do PSO caso o pool tenha apenas solucoes VNS muito proximas
    stats_antes = pool.estatisticas_diversidade()
    limite_t = max(12.0, fator_tempo * float(inst.J))

    melhor_pr, info_pr = path_relinking_em_pool(inst, pool, limite_tempo=limite_t, max_pares=12, seed=777)

    # Salva o pool atualizado com eventuais novas solucoes do PR
    dir_consolidado = os.path.join(base_dir, "resultados", "consolidado_oficial", "pools_pos_pr")
    os.makedirs(dir_consolidado, exist_ok=True)
    pool.salvar_npz(os.path.join(dir_consolidado, f"pool_pr_{chave_inst}.npz"))

    return {
        "Inst": chave_inst,
        "J": inst.J,
        "I": inst.I,
        "Configs_y_Pool": stats_antes["configuracoes_y_distintas"],
        "Hamming_Medio_Pool": stats_antes["hamming_medio_y"],
        "Custo_Antes_PR": info_pr["custo_antes_pr"],
        "Custo_Apos_PR": info_pr["custo_apos_pr"],
        "Ganho_Abs": info_pr["ganho_absoluto"],
        "Ganho_Pct": info_pr["ganho_pct"],
        "BKS_Lit": BKS_LITERATURA.get(chave_inst, "-"),
        "Viavel": info_pr["viavel"],
        "Pares_Explorados": info_pr["pares_explorados"],
        "Passos_Caminho": info_pr["passos_caminho"],
        "Chamadas_VND": info_pr["chamadas_vnd_pr"],
        "Tempo_Reconstrucao_s": round(info_pr.get("tempo_pr_reconstrucao", 0.0), 3),
        "Tempo_VND_s": round(info_pr.get("tempo_busca_local", 0.0), 3),
        "Tempo_Total_PR_s": round(info_pr["tempo_total"], 3),
        "Custo_Fixo_Final": int(melhor_pr.custo_fixo),
        "Custo_Transp_Final": int(melhor_pr.custo_transporte),
        "Facs_Abertas_Final": int(melhor_pr.y.sum()),
    }


def executar_pr_todas_instancias(instancias, n_workers=8, fator_tempo=0.15):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dir_saida = os.path.join(base_dir, "resultados", "consolidado_oficial")
    os.makedirs(dir_saida, exist_ok=True)

    print("==========================================================================================")
    print(f"EXECUTANDO PATH RELINKING PARALELO SOBRE OS POOLS DE ELITE SALVOS ({len(instancias)} instâncias)")
    print(f"Workers: {n_workers} | Orçamento de tempo PR: max(12s, {fator_tempo*100:.0f}% * J)")
    print("==========================================================================================")

    tarefas = [(base_dir, inst_nome, fator_tempo) for inst_nome in instancias]
    resultados = []

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futuros = {executor.submit(_worker_pr_instancia, t): t[1] for t in tarefas}
        for fut in as_completed(futuros):
            r = fut.result()
            resultados.append(r)
            sinal = "MELHOROU!" if r["Ganho_Abs"] > 0 else "Manteve"
            print(
                f"  [{r['Inst']:<6}] Antes: {r['Custo_Antes_PR']:7d} -> Após PR: {r['Custo_Apos_PR']:7d} "
                f"({sinal:<9} -{r['Ganho_Abs']:4d} | -{r['Ganho_Pct']:.2f}%) | "
                f"Pares={r['Pares_Explorados']:2d}, Passos={r['Passos_Caminho']:3d} | T={r['Tempo_Total_PR_s']:6.2f}s"
            )

    ordem_idx = {nome: i for i, nome in enumerate(TODAS_INSTANCIAS)}
    resultados.sort(key=lambda r: ordem_idx.get(r["Inst"], 999))

    print("\n=========================================================================================================")
    print("RESUMO CONSOLIDADO — PATH RELINKING SOBRE O POOL DE ELITE")
    print("=========================================================================================================")
    cab = f"{'Inst':<7} | {'Hamming':>7} | {'Antes PR':>9} | {'Após PR':>9} | {'Ganho':>7} | {'Ganho%':>7} | {'BKS_Lit':>8} | {'Pares':>5} | {'Passos':>6} | {'T.PR(s)':>7}"
    print(cab)
    print("-" * len(cab))
    for r in resultados:
        print(
            f"{r['Inst']:<7} | {r['Hamming_Medio_Pool']:7.2f} | {r['Custo_Antes_PR']:9d} | "
            f"{r['Custo_Apos_PR']:9d} | {r['Ganho_Abs']:7d} | {r['Ganho_Pct']:6.2f}% | "
            f"{str(r['BKS_Lit']):>8} | {r['Pares_Explorados']:5d} | {r['Passos_Caminho']:6d} | {r['Tempo_Total_PR_s']:7.2f}"
        )
    print("=========================================================================================================\n")

    arq_csv = os.path.join(dir_saida, "resumo_path_relinking.csv")
    arq_json = os.path.join(dir_saida, "resumo_path_relinking.json")

    if resultados:
        with open(arq_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
            writer.writeheader()
            writer.writerows(resultados)

    with open(arq_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print(f"Resultados do Path Relinking salvos em:\n  - {arq_csv}\n  - {arq_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Path Relinking paralelo sobre os Pools de Elite salvos")
    parser.add_argument("--instancias", nargs="+", default=TODAS_INSTANCIAS)
    parser.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--fator-tempo", type=float, default=0.15, help="Fração de J segundos dedicada ao PR por instância")
    args = parser.parse_args()
    executar_pr_todas_instancias(args.instancias, n_workers=args.workers, fator_tempo=args.fator_tempo)
