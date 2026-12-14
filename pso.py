import os
import time
import random
import numpy as np
from solution import ElitePool, ConvergenceLogger, StageTimer
from greedy import alocar_clientes_guloso
from vns_vnd import vizinhanca_realocacao_fluxo, vizinhanca_troca_clientes


def gerar_posicao_inicial_particula(instance, rng_np):
    """
    Gera um vetor binário inicial y de facilidades abertas combinando
    probabilidade inversamente proporcional a CustoFixo/Capacidade e aleatoriedade.
    """
    razao = instance.custos_fixos / instance.capacidades
    inv_razao = 1.0 / np.maximum(razao, 1e-6)
    pesos = inv_razao / np.sum(inv_razao)

    # Sorteia facilidades sem reposicao ate superar uma folga de capacidade (entre 1.05x e 1.35x da demanda)
    fator_folga = rng_np.uniform(1.05, 1.35)
    alvo_cap = instance.demanda_total * fator_folga

    ordem_sorteio = rng_np.choice(instance.J, size=instance.J, replace=False, p=pesos)
    y = np.zeros(instance.J, dtype=int)
    cap_acum = 0
    for j in ordem_sorteio:
        y[int(j)] = 1
        cap_acum += int(instance.capacidades[int(j)])
        if cap_acum >= alvo_cap:
            break
    return y


def pso(
    instance,
    limite_tempo=None,
    n_particulas=20,
    w_max=0.9,
    w_min=0.4,
    c1=1.5,
    c2=1.5,
    v_max=4.0,
    refinar_gbest=False,
    seed=42,
    nome_variante="PSO",
):
    """
    Binary Particle Swarm Optimization (BPSO) para escolha das facilidades abertas (y),
    acoplado à alocação gulosa de clientes por menor custo de transporte.
    """
    if limite_tempo is None:
        limite_tempo = float(instance.J)

    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)

    timer = StageTimer()
    logger = ConvergenceLogger(nome_variante, timer=timer)
    pool = ElitePool(tamanho_max=10)

    # Ordena clientes por maior grau de conflito e maior demanda para reduzir bloqueios na alocacao
    ordem_clientes = sorted(
        range(instance.I),
        key=lambda i: (len(instance.conflitos[i]), int(instance.demandas[i])),
        reverse=True,
    )

    # 1. Inicializacao do enxame (contabilizada como construcao inicial)
    t0_init = time.perf_counter()
    pos_y = np.zeros((n_particulas, instance.J), dtype=int)
    vel = rng_np.uniform(-1.5, 1.5, size=(n_particulas, instance.J))

    pbest_y = np.zeros((n_particulas, instance.J), dtype=int)
    pbest_custo = np.full(n_particulas, float("inf"))

    gbest_sol = None
    gbest_y = None
    gbest_custo = float("inf")

    for p in range(n_particulas):
        pos_y[p] = gerar_posicao_inicial_particula(instance, rng_np)
        # Inicializa velocidade coerente com a posicao inicial
        vel[p] = np.where(pos_y[p] == 1, rng_np.uniform(0.5, 2.0, instance.J), rng_np.uniform(-2.0, -0.5, instance.J))

        sol_p = alocar_clientes_guloso(instance, pos_y[p], ordem_clientes=ordem_clientes, timer=None)
        pos_y[p] = sol_p.y.copy()
        pbest_y[p] = sol_p.y.copy()
        pbest_custo[p] = sol_p.custo_total
        pool.adicionar(sol_p)

        if sol_p.custo_total < gbest_custo:
            gbest_custo = sol_p.custo_total
            gbest_sol = sol_p.copy()
            gbest_y = sol_p.y.copy()

        # Caso o tempo estoure ja na inicializacao em instancias gigantes, garante pelo menos 1 particula
        if p >= 2 and (time.perf_counter() - timer.inicio_global) >= limite_tempo:
            n_particulas = p + 1
            pos_y = pos_y[:n_particulas]
            vel = vel[:n_particulas]
            pbest_y = pbest_y[:n_particulas]
            pbest_custo = pbest_custo[:n_particulas]
            break

    timer.registrar("construcao_inicial", time.perf_counter() - t0_init)
    custo_inicial = int(gbest_custo)

    passo = 0
    logger.registrar(passo, gbest_custo)

    # 2. Laco geracional do PSO ate atingir o limite de tempo
    iteracoes_pso = 0
    sem_melhora = 0

    while timer.decorrido() < limite_tempo:
        iteracoes_pso += 1
        passo += 1

        # Atualiza velocidades e posicoes binarias via funcao sigmoide
        t0_upd = time.perf_counter()
        progresso = min(1.0, timer.decorrido() / max(limite_tempo, 1e-6))
        w = w_max - (w_max - w_min) * progresso

        r1 = rng_np.random((n_particulas, instance.J))
        r2 = rng_np.random((n_particulas, instance.J))

        vel = w * vel + c1 * r1 * (pbest_y - pos_y) + c2 * r2 * (gbest_y - pos_y)
        vel = np.clip(vel, -v_max, v_max)

        prob_abertura = 1.0 / (1.0 + np.exp(-vel))
        pos_y = (rng_np.random((n_particulas, instance.J)) < prob_abertura).astype(int)

        # Se o enxame estagnar por varias iteracoes, reinicializa 30% das piores particulas
        if sem_melhora >= 8:
            piores_idx = np.argsort(pbest_custo)[-(max(1, n_particulas // 3)):]
            for idx_p in piores_idx:
                pos_y[idx_p] = gerar_posicao_inicial_particula(instance, rng_np)
                vel[idx_p] = rng_np.uniform(-2.0, 2.0, size=instance.J)
            sem_melhora = 0

        timer.registrar("atualizacao_enxame", time.perf_counter() - t0_upd)

        melhorou_iter = False
        for p in range(n_particulas):
            if timer.decorrido() >= limite_tempo and p > 0:
                break

            sol_p = alocar_clientes_guloso(instance, pos_y[p], ordem_clientes=ordem_clientes, timer=timer)
            pos_y[p] = sol_p.y.copy()

            if sol_p.custo_total < pbest_custo[p]:
                pbest_custo[p] = sol_p.custo_total
                pbest_y[p] = sol_p.y.copy()

            if sol_p.custo_total < gbest_custo:
                gbest_custo = sol_p.custo_total
                gbest_sol = sol_p.copy()
                gbest_y = sol_p.y.copy()
                pool.adicionar(gbest_sol)
                melhorou_iter = True

                # Variante hibrida opcional: refina novo gbest com busca local rapida (N1 + N2)
                if refinar_gbest and timer.decorrido() < limite_tempo:
                    t0_bl = time.perf_counter()
                    ref_sol, m1 = vizinhanca_realocacao_fluxo(gbest_sol, rng_py, first_improvement=True, timer=timer)
                    ref_sol, m2 = vizinhanca_troca_clientes(ref_sol, rng_py, first_improvement=True, timer=timer)
                    timer.registrar("busca_local", time.perf_counter() - t0_bl)
                    if (m1 or m2) and ref_sol.custo_total < gbest_custo:
                        gbest_custo = ref_sol.custo_total
                        gbest_sol = ref_sol.copy()
                        gbest_y = ref_sol.y.copy()
                        pbest_custo[p] = gbest_custo
                        pbest_y[p] = gbest_y.copy()
                        pool.adicionar(gbest_sol)

        if melhorou_iter:
            sem_melhora = 0
        else:
            sem_melhora += 1

        logger.registrar(passo, gbest_custo)

    gbest_sol.avaliar(verificar_conflitos=True)
    resumo_tempo = timer.resumo_dict()
    resumo_tempo["custo_inicial"] = custo_inicial
    resumo_tempo["custo_final"] = int(gbest_sol.custo_total)
    resumo_tempo["iteracoes_pso"] = iteracoes_pso

    return gbest_sol, pool, logger, resumo_tempo


if __name__ == "__main__":
    from instance import load_instance_from_txt

    base_dir = os.path.dirname(__file__)
    caminho = os.path.join(base_dir, "instances", "I_50.txt")
    inst = load_instance_from_txt(caminho)

    sol_base, _, _, info_base = pso(inst, limite_tempo=10.0, n_particulas=20, refinar_gbest=False, seed=42)
    print("PSO Puro (10s em I_50):")
    print(f"  Inicial: {info_base['custo_inicial']} -> Final: {info_base['custo_final']} (Viável: {sol_base.viavel})")
    print(f"  Tempos : { {k: round(v, 3) if isinstance(v, float) else v for k, v in info_base.items()} }")

    sol_hib, _, _, info_hib = pso(inst, limite_tempo=10.0, n_particulas=20, refinar_gbest=True, seed=42, nome_variante="PSO+BL")
    print("\nPSO + Busca Local no gbest (10s em I_50):")
    print(f"  Inicial: {info_hib['custo_inicial']} -> Final: {info_hib['custo_final']} (Viável: {sol_hib.viavel})")
    print(f"  Tempos : { {k: round(v, 3) if isinstance(v, float) else v for k, v in info_hib.items()} }")
