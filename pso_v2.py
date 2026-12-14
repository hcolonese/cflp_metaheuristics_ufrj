import os
import time
import numpy as np
from solution import Solution, ElitePool, ConvergenceLogger, StageTimer


def alocar_arrependimento_e_consolidar(instance, prioridades, folga_cap, graus_conflito, razao_fc, peso_prio=0.35, timer=None):
    """
    Decodificador inteligente para o PSO v2 (substitui o guloso míope do PSO v1):
    1. Seleciona facilidades ativas pelas maiores prioridades contínuas da partícula.
    2. Modula o custo efetivo T_ij pela prioridade da partícula e razão CustoFixo/Cap.
    3. Ordena os clientes dinamicamente por Arrependimento (Regret-2) + Grau de Conflito.
    4. Consolida (fecha) facilidades abertas subutilizadas cujo custo fixo supera o ganho no frete.
    """
    t0_aloc = time.perf_counter()

    # 1. Escolha das facilidades inicialmente abertas combinando prioridade da particula e eficiencia
    indice_atratividade = prioridades / np.maximum(razao_fc, 1e-6)
    ordem_abertura = np.argsort(-indice_atratividade)

    alvo_cap = instance.demanda_total * folga_cap
    y = np.zeros(instance.J, dtype=int)
    cap_acum = 0
    for j in ordem_abertura:
        j_int = int(j)
        y[j_int] = 1
        cap_acum += int(instance.capacidades[j_int])
        if cap_acum >= alvo_cap:
            break

    abertas = np.flatnonzero(y > 0)

    # 2. Custo efetivo percebido: penaliza espalhar carga em facilidades de baixa prioridade e alto custo fixo
    penalidade_fac = peso_prio * (1.0 - prioridades[abertas]) * razao_fc[abertas]
    custo_efetivo = instance.custos_transporte[:, abertas] + penalidade_fac[np.newaxis, :]

    # Ordena as facilidades abertas para cada cliente pelo menor custo efetivo
    ordem_local = np.argsort(custo_efetivo, axis=1)

    # 3. Calculo do Arrependimento (Regret-2): quanto o cliente perde por unidade se perder sua 1a opcao
    if len(abertas) >= 2:
        c1 = custo_efetivo[np.arange(instance.I), ordem_local[:, 0]]
        c2 = custo_efetivo[np.arange(instance.I), ordem_local[:, 1]]
        arrependimento = instance.demandas * (c2 - c1) + 12.0 * graus_conflito
    else:
        arrependimento = instance.demandas.astype(float) + 12.0 * graus_conflito

    ordem_clientes = np.argsort(-arrependimento)

    # Alocacao respeitando capacidades e conflitos na ordem de maior arrependimento
    x = np.zeros((instance.I, instance.J), dtype=int)
    demanda_rest = instance.demandas.copy()
    cap_rest = instance.capacidades * y
    atendidos = [set() for _ in range(instance.J)]

    for i_np in ordem_clientes:
        i = int(i_np)
        conflitos_i = instance.conflitos[i]
        pref_abertas = abertas[ordem_local[i]]
        for j_np in pref_abertas:
            j = int(j_np)
            if cap_rest[j] == 0:
                continue
            if conflitos_i.isdisjoint(atendidos[j]):
                envio = int(min(demanda_rest[i], cap_rest[j]))
                x[i, j] += envio
                demanda_rest[i] -= envio
                cap_rest[j] -= envio
                atendidos[j].add(i)
                if demanda_rest[i] == 0:
                    break

    # Caso conflitos impecam 100% de atendimento nas abertas, abre facilidade extra pela atratividade
    if np.sum(demanda_rest) > 0:
        pendentes = [int(i) for i in ordem_clientes if demanda_rest[int(i)] > 0]
        for j_np in ordem_abertura:
            if not pendentes:
                break
            j = int(j_np)
            if y[j] == 0:
                y[j] = 1
                cap_rest[j] = int(instance.capacidades[j])
            if cap_rest[j] == 0:
                continue
            novos_pend = []
            for i in pendentes:
                if demanda_rest[i] > 0 and cap_rest[j] > 0:
                    if instance.conflitos[i].isdisjoint(atendidos[j]):
                        envio = int(min(demanda_rest[i], cap_rest[j]))
                        x[i, j] += envio
                        demanda_rest[i] -= envio
                        cap_rest[j] -= envio
                        atendidos[j].add(i)
                if demanda_rest[i] > 0:
                    novos_pend.append(i)
            pendentes = novos_pend

    # Remove imediatamente facilidades com fluxo zero
    fluxo_fac = x.sum(axis=0)
    y = np.where(fluxo_fac > 0, 1, 0)
    cap_rest = instance.capacidades * y - fluxo_fac

    if timer is not None:
        timer.registrar("alocacao_arrependimento", time.perf_counter() - t0_aloc)

    # 4. Consolidacao inteligente: fecha facilidades abertas subutilizadas (meio vazias / caras)
    t0_cons = time.perf_counter()
    abertas_ativas = [int(j) for j in np.flatnonzero(y > 0)]
    # Ordena das mais caras por unidade efetivamente transportada (principais candidatas a fechar)
    abertas_ativas.sort(key=lambda j: instance.custos_fixos[j] / max(1, int(fluxo_fac[j])), reverse=True)

    total_livre = int(cap_rest.sum())
    fechadas_consolidacao = []

    for j_fechar in abertas_ativas[:30]:
        fluxo_j = int(fluxo_fac[j_fechar])
        if fluxo_j == 0 or fluxo_j > (total_livre - int(cap_rest[j_fechar])):
            continue

        clientes_j = list(atendidos[j_fechar])
        custo_atual_j = int(instance.custos_fixos[j_fechar]) + sum(
            int(x[i, j_fechar]) * int(instance.custos_transporte[i, j_fechar]) for i in clientes_j
        )

        cap_temp = cap_rest.copy()
        cap_temp[j_fechar] = 0
        adicionados = {}
        movimentos = []
        novo_transp = 0
        sucesso = True

        # Prioriza realocar primeiro os clientes com mais conflitos daquela facilidade
        clientes_j.sort(key=lambda i: (len(instance.conflitos[i]), int(x[i, j_fechar])), reverse=True)

        for i in clientes_j:
            qtd = int(x[i, j_fechar])
            conflitos_i = instance.conflitos[i]
            for j_dest_np in instance.ordem_transp_cliente[i]:
                j_dest = int(j_dest_np)
                if j_dest == j_fechar or y[j_dest] == 0 or cap_temp[j_dest] == 0:
                    continue
                if conflitos_i.isdisjoint(atendidos[j_dest]) and conflitos_i.isdisjoint(adicionados.get(j_dest, ())):
                    envio = int(min(qtd, cap_temp[j_dest]))
                    movimentos.append((i, j_dest, envio))
                    novo_transp += envio * int(instance.custos_transporte[i, j_dest])
                    cap_temp[j_dest] -= envio
                    qtd -= envio
                    adicionados.setdefault(j_dest, set()).add(i)
                    if qtd == 0:
                        break
            if qtd > 0 or novo_transp >= custo_atual_j:
                sucesso = False
                break

        if sucesso and novo_transp < custo_atual_j:
            y[j_fechar] = 0
            x[:, j_fechar] = 0
            total_livre -= int(cap_rest[j_fechar])
            cap_rest[j_fechar] = 0
            atendidos[j_fechar].clear()
            fluxo_fac[j_fechar] = 0
            fechadas_consolidacao.append(j_fechar)

            for i, j_dest, envio in movimentos:
                x[i, j_dest] += envio
                fluxo_fac[j_dest] += envio
                cap_rest[j_dest] -= envio
                total_livre -= envio
                atendidos[j_dest].add(i)

    if timer is not None:
        timer.registrar("consolidacao_facilidades", time.perf_counter() - t0_cons)

    sol = Solution(instance, y=y, x=x, timer=timer, verificar_conflitos=False)
    return sol, fechadas_consolidacao


def pso_v2(
    instance,
    limite_tempo=None,
    n_particulas=20,
    w_max=0.85,
    w_min=0.35,
    c1=1.5,
    c2=1.7,
    v_max=0.45,
    peso_prio=0.35,
    seed=42,
    nome_variante="PSO_v2",
):
    """
    PSO v2 em espaço contínuo de prioridades p in [0.05, 1.0]^J,
    com decodificador por Arrependimento (Regret-2), Consolidação de Facilidades Subutilizadas
    e retorno Lamarckiano suave para guiar o enxame contra excesso de Custo Fixo.
    """
    if limite_tempo is None:
        limite_tempo = float(instance.J)

    rng_np = np.random.default_rng(seed)
    timer = StageTimer()
    logger = ConvergenceLogger(nome_variante, timer=timer)
    pool = ElitePool(tamanho_max=15)

    graus_conflito = np.array([len(instance.conflitos[i]) for i in range(instance.I)], dtype=float)
    razao_fc = instance.custos_fixos / np.maximum(instance.capacidades, 1)

    # Normaliza eficiencia base em [0.25, 0.85] para semear prioridades iniciais diversificadas
    r_min, r_max = float(np.min(razao_fc)), float(np.max(razao_fc))
    eficiencia_base = 0.85 - 0.60 * ((razao_fc - r_min) / max(r_max - r_min, 1e-6))

    # 1. Inicializacao do enxame continuo
    t0_init = time.perf_counter()
    pos = np.zeros((n_particulas, instance.J), dtype=float)
    vel = rng_np.uniform(-0.15, 0.15, size=(n_particulas, instance.J))
    folgas = rng_np.uniform(1.04, 1.22, size=n_particulas)

    pbest_pos = np.zeros_like(pos)
    pbest_custo = np.full(n_particulas, float("inf"))

    gbest_sol = None
    gbest_pos = None
    gbest_custo = float("inf")

    for p in range(n_particulas):
        ruido = rng_np.uniform(-0.35, 0.35, size=instance.J)
        pos[p] = np.clip(eficiencia_base + ruido, 0.05, 1.0)

        sol_p, fechadas = alocar_arrependimento_e_consolidar(
            instance, pos[p], folgas[p], graus_conflito, razao_fc, peso_prio=peso_prio, timer=None
        )
        # Feedback Lamarckiano suave: reduz prioridade das facilidades podadas e reforca as mantidas
        if fechadas:
            pos[p, fechadas] *= 0.65
        pos[p] = np.where(sol_p.y == 1, np.maximum(pos[p], 0.55), pos[p] * 0.85)

        pbest_pos[p] = pos[p].copy()
        pbest_custo[p] = sol_p.custo_total
        pool.adicionar(sol_p, origem=nome_variante, seed=seed)

        if sol_p.custo_total < gbest_custo:
            gbest_custo = sol_p.custo_total
            gbest_sol = sol_p.copy()
            gbest_pos = pos[p].copy()

        if p >= 2 and (time.perf_counter() - timer.inicio_global) >= limite_tempo:
            n_particulas = p + 1
            pos, vel, folgas = pos[:n_particulas], vel[:n_particulas], folgas[:n_particulas]
            pbest_pos, pbest_custo = pbest_pos[:n_particulas], pbest_custo[:n_particulas]
            break

    timer.registrar("construcao_inicial", time.perf_counter() - t0_init)
    custo_inicial = int(gbest_custo)
    passo = 0
    logger.registrar(passo, gbest_custo)

    # 2. Laco evolutivo do enxame continuo
    iteracoes_pso = 0
    sem_melhora = 0

    while timer.decorrido() < limite_tempo:
        iteracoes_pso += 1
        passo += 1

        t0_upd = time.perf_counter()
        progresso = min(1.0, timer.decorrido() / max(limite_tempo, 1e-6))
        w = w_max - (w_max - w_min) * progresso

        r1 = rng_np.random((n_particulas, instance.J))
        r2 = rng_np.random((n_particulas, instance.J))

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        vel = np.clip(vel, -v_max, v_max)
        pos = np.clip(pos + vel, 0.05, 1.0)

        # Diversificacao anti-estagnacao nas 35% piores particulas mantendo memoria em torno de gbest
        if sem_melhora >= 7:
            piores_idx = np.argsort(pbest_custo)[-(max(1, n_particulas // 3)):]
            for idx_p in piores_idx:
                base = 0.5 * eficiencia_base + 0.5 * gbest_pos
                pos[idx_p] = np.clip(base + rng_np.uniform(-0.40, 0.40, size=instance.J), 0.05, 1.0)
                vel[idx_p] = rng_np.uniform(-0.25, 0.25, size=instance.J)
                folgas[idx_p] = rng_np.uniform(1.03, 1.20)
            sem_melhora = 0

        timer.registrar("atualizacao_enxame", time.perf_counter() - t0_upd)

        melhorou_iter = False
        for p in range(n_particulas):
            if timer.decorrido() >= limite_tempo and p > 0:
                break

            sol_p, fechadas = alocar_arrependimento_e_consolidar(
                instance, pos[p], folgas[p], graus_conflito, razao_fc, peso_prio=peso_prio, timer=timer
            )

            # Feedback Lamarckiano leve: ensina a particula quais facilidades foram consolidadas/fechadas
            if fechadas:
                pos[p, fechadas] = np.maximum(0.05, pos[p, fechadas] * 0.70)

            if sol_p.custo_total < pbest_custo[p]:
                pbest_custo[p] = sol_p.custo_total
                pbest_pos[p] = np.where(sol_p.y == 1, np.maximum(pos[p], 0.60), np.minimum(pos[p], 0.40))

            if sol_p.custo_total < gbest_custo:
                gbest_custo = sol_p.custo_total
                gbest_sol = sol_p.copy()
                gbest_pos = pbest_pos[p].copy()
                pool.adicionar(gbest_sol, origem=nome_variante, seed=seed)
                melhorou_iter = True

        sem_melhora = 0 if melhorou_iter else (sem_melhora + 1)
        logger.registrar(passo, gbest_custo)

    gbest_sol.avaliar(verificar_conflitos=True)
    resumo_tempo = timer.resumo_dict()
    resumo_tempo["custo_inicial"] = custo_inicial
    resumo_tempo["custo_final"] = int(gbest_sol.custo_total)
    resumo_tempo["iteracoes_pso"] = iteracoes_pso

    return gbest_sol, pool, logger, resumo_tempo


if __name__ == "__main__":
    from instance import load_instance_from_txt

    base_dir = os.path.dirname(os.path.abspath(__file__))
    inst = load_instance_from_txt(os.path.join(base_dir, "instances", "I_50.txt"))
    sol, pool, _, info = pso_v2(inst, limite_tempo=10.0, n_particulas=20, seed=101)
    print(f"Teste rápido PSO v2 em I_50 (10s):")
    print(f"  Inicial: {info['custo_inicial']} -> Final: {info['custo_final']} (Fixo={sol.custo_fixo}, Transp={sol.custo_transporte}, Abertas={int(sol.y.sum())}, Viável={sol.viavel})")
    print(f"  Tempos : { {k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()} }")
