import os
import time
import random
import numpy as np
from solution import Solution, ElitePool, ConvergenceLogger, StageTimer
from greedy import solucao_inicial_gulosa


def construir_conjuntos_atendidos(x):
    """Retorna lista de conjuntos com os clientes atendidos (x[i, j] > 0) em cada facilidade."""
    J = x.shape[1]
    return [set(np.flatnonzero(x[:, j] > 0)) for j in range(J)]


def conflito_apos_saida_set(conflitos_cliente, atendidos_fac, cliente_saindo, sai_totalmente):
    """Verifica conflito em O(grau) usando o conjunto de clientes ativos na facilidade."""
    for outro in conflitos_cliente:
        if outro in atendidos_fac:
            if not (sai_totalmente and outro == cliente_saindo):
                return True
    return False


def vizinhanca_realocacao_fluxo(sol, rng, first_improvement=True, timer=None):
    """
    N1: Transfere fluxo de clientes para facilidades abertas com capacidade residual,
    sem conflito e com menor custo unitário de transporte.
    """
    inst = sol.instance
    abertas = [j for j in range(inst.J) if sol.y[j] == 1]
    if len(abertas) < 2:
        return sol, False

    if first_improvement:
        nova = sol.copy()
        x = nova.x
        y = nova.y
        cap_restante = inst.capacidades * y - x.sum(axis=0)
        atendidos = construir_conjuntos_atendidos(x)
        clientes = list(range(inst.I))
        rng.shuffle(clientes)
        melhorou = False

        for i in clientes:
            facs_atuais = [j for j in abertas if x[i, j] > 0]
            if not facs_atuais:
                continue
            conflitos_i = inst.conflitos[i]
            for j1 in facs_atuais:
                if x[i, j1] == 0:
                    continue
                custo_j1 = inst.custos_transporte[i, j1]
                for j2 in inst.ordem_transp_cliente[i]:
                    j2_int = int(j2)
                    if y[j2_int] == 0 or cap_restante[j2_int] == 0:
                        continue
                    if inst.custos_transporte[i, j2_int] >= custo_j1:
                        break
                    if conflitos_i.isdisjoint(atendidos[j2_int]):
                        delta = int(min(x[i, j1], cap_restante[j2_int]))
                        x[i, j1] -= delta
                        x[i, j2_int] += delta
                        cap_restante[j1] += delta
                        cap_restante[j2_int] -= delta
                        atendidos[j2_int].add(i)
                        if x[i, j1] == 0:
                            atendidos[j1].discard(i)
                        melhorou = True
                        if x[i, j1] == 0:
                            break

        if melhorou:
            fluxo_fac = x.sum(axis=0)
            nova.y = np.where(fluxo_fac > 0, 1, 0)
            nova.avaliar(timer=timer, verificar_conflitos=False)
            return nova, True
        return sol, False

    # Modo Best Improvement: escolhe a unica transferencia de maior economia
    x = sol.x
    y = sol.y
    cap_restante = inst.capacidades * y - x.sum(axis=0)
    atendidos = construir_conjuntos_atendidos(x)
    melhor_economia = 0
    melhor_mov = None

    for i in range(inst.I):
        conflitos_i = inst.conflitos[i]
        for j1 in abertas:
            if x[i, j1] == 0:
                continue
            custo_j1 = inst.custos_transporte[i, j1]
            for j2 in inst.ordem_transp_cliente[i]:
                j2_int = int(j2)
                if y[j2_int] == 0 or cap_restante[j2_int] == 0:
                    continue
                custo_j2 = inst.custos_transporte[i, j2_int]
                if custo_j2 >= custo_j1:
                    break
                if conflitos_i.isdisjoint(atendidos[j2_int]):
                    delta = int(min(x[i, j1], cap_restante[j2_int]))
                    economia = delta * int(custo_j1 - custo_j2)
                    if economia > melhor_economia:
                        melhor_economia = economia
                        melhor_mov = (i, j1, j2_int, delta)

    if melhor_mov is not None:
        i, j1, j2, delta = melhor_mov
        nova = sol.copy()
        nova.x[i, j1] -= delta
        nova.x[i, j2] += delta
        if nova.x[:, j1].sum() == 0:
            nova.y[j1] = 0
        nova.avaliar(timer=timer, verificar_conflitos=False)
        return nova, True

    return sol, False


def vizinhanca_troca_clientes(sol, rng, first_improvement=True, timer=None):
    """
    N2: Troca fluxo entre pares de clientes alocados em facilidades abertas distintas,
    mantendo o uso de capacidade e respeitando conflitos.
    """
    inst = sol.instance
    abertas = [j for j in range(inst.J) if sol.y[j] == 1]
    if len(abertas) < 2:
        return sol, False

    if first_improvement:
        nova = sol.copy()
        x = nova.x
        atendidos = construir_conjuntos_atendidos(x)
        ordem_abertas = abertas.copy()
        rng.shuffle(ordem_abertas)
        # Limita pares avaliados por passagem em instancias muito grandes para manter fluidez
        limite_facs = min(len(ordem_abertas), 80)
        sub_abertas = ordem_abertas[:limite_facs]
        melhorou = False

        for idx1 in range(len(sub_abertas)):
            j1 = sub_abertas[idx1]
            if not atendidos[j1]:
                continue
            for idx2 in range(idx1 + 1, len(sub_abertas)):
                j2 = sub_abertas[idx2]
                if not atendidos[j2]:
                    continue

                clientes_j1 = list(atendidos[j1])
                clientes_j2 = list(atendidos[j2])
                for i1 in clientes_j1:
                    if x[i1, j1] == 0:
                        continue
                    c_i1_j1 = inst.custos_transporte[i1, j1]
                    c_i1_j2 = inst.custos_transporte[i1, j2]
                    for i2 in clientes_j2:
                        if i1 == i2 or x[i2, j2] == 0:
                            continue
                        ganho_unit = int(
                            c_i1_j1 + inst.custos_transporte[i2, j2]
                            - c_i1_j2 - inst.custos_transporte[i2, j1]
                        )
                        if ganho_unit <= 0:
                            continue

                        delta = int(min(x[i1, j1], x[i2, j2]))
                        sai_i2 = (x[i2, j2] == delta)
                        sai_i1 = (x[i1, j1] == delta)

                        if conflito_apos_saida_set(inst.conflitos[i1], atendidos[j2], i2, sai_i2):
                            continue
                        if conflito_apos_saida_set(inst.conflitos[i2], atendidos[j1], i1, sai_i1):
                            continue

                        x[i1, j1] -= delta
                        x[i1, j2] += delta
                        x[i2, j2] -= delta
                        x[i2, j1] += delta

                        if sai_i1:
                            atendidos[j1].discard(i1)
                        if sai_i2:
                            atendidos[j2].discard(i2)
                        atendidos[j2].add(i1)
                        atendidos[j1].add(i2)
                        melhorou = True
                        break

        if melhorou:
            nova.avaliar(timer=timer, verificar_conflitos=False)
            return nova, True
        return sol, False

    # Modo Best Improvement
    x = sol.x
    atendidos = construir_conjuntos_atendidos(x)
    melhor_economia = 0
    melhor_troca = None

    for idx1 in range(len(abertas)):
        j1 = abertas[idx1]
        clientes_j1 = list(atendidos[j1])
        for idx2 in range(idx1 + 1, len(abertas)):
            j2 = abertas[idx2]
            clientes_j2 = list(atendidos[j2])
            for i1 in clientes_j1:
                for i2 in clientes_j2:
                    if i1 == i2:
                        continue
                    ganho_unit = int(
                        inst.custos_transporte[i1, j1] + inst.custos_transporte[i2, j2]
                        - inst.custos_transporte[i1, j2] - inst.custos_transporte[i2, j1]
                    )
                    if ganho_unit <= 0:
                        continue
                    delta = int(min(x[i1, j1], x[i2, j2]))
                    sai_i2 = (x[i2, j2] == delta)
                    sai_i1 = (x[i1, j1] == delta)
                    if conflito_apos_saida_set(inst.conflitos[i1], atendidos[j2], i2, sai_i2):
                        continue
                    if conflito_apos_saida_set(inst.conflitos[i2], atendidos[j1], i1, sai_i1):
                        continue
                    economia = delta * ganho_unit
                    if economia > melhor_economia:
                        melhor_economia = economia
                        melhor_troca = (i1, j1, i2, j2, delta)

    if melhor_troca is not None:
        i1, j1, i2, j2, delta = melhor_troca
        nova = sol.copy()
        nova.x[i1, j1] -= delta
        nova.x[i1, j2] += delta
        nova.x[i2, j2] -= delta
        nova.x[i2, j1] += delta
        nova.avaliar(timer=timer, verificar_conflitos=False)
        return nova, True

    return sol, False


def vizinhanca_estrutura_facilidades(sol, rng, first_improvement=True, timer=None):
    """
    N3: Movimentos estruturais nas facilidades:
    (a) Tenta fechar uma facilidade aberta redistribuindo seus clientes nas demais abertas;
    (b) Tenta substituir uma facilidade aberta por uma fechada mais barata para aquele conjunto de clientes;
    (c) Em instâncias pequenas/médias, tenta evacuar um cliente bloqueador para destravar conflito.
    """
    inst = sol.instance
    x = sol.x
    y = sol.y
    abertas = [j for j in range(inst.J) if y[j] == 1]
    fechadas = [j for j in range(inst.J) if y[j] == 0]
    cap_restante = inst.capacidades * y - x.sum(axis=0)
    atendidos_base = construir_conjuntos_atendidos(x)

    ordem_abertas = abertas.copy()
    rng.shuffle(ordem_abertas)

    # (a) Fechamento de facilidade aberta
    total_livre = int(cap_restante.sum())
    for j_fechar in ordem_abertas:
        fluxo_j = int(x[:, j_fechar].sum())
        if fluxo_j > total_livre - int(cap_restante[j_fechar]):
            continue

        custo_atual_j = int(inst.custos_fixos[j_fechar]) + int(
            np.dot(inst.custos_transporte[:, j_fechar], x[:, j_fechar])
        )
        clientes_realocar = list(atendidos_base[j_fechar])
        cap_temp = cap_restante.copy()
        cap_temp[j_fechar] = 0
        movimentos = []
        novo_custo_transp = 0
        sucesso = True

        # Conjuntos temporarios de clientes adicionados em cada facilidade destino
        adicionados = {}

        for i in clientes_realocar:
            qtd = int(x[i, j_fechar])
            conflitos_i = inst.conflitos[i]
            for j_dest in inst.ordem_transp_cliente[i]:
                j_dest_int = int(j_dest)
                if j_dest_int == j_fechar or y[j_dest_int] == 0 or cap_temp[j_dest_int] == 0:
                    continue
                ja_atendidos = atendidos_base[j_dest_int]
                extras = adicionados.get(j_dest_int, ())
                if conflitos_i.isdisjoint(ja_atendidos) and conflitos_i.isdisjoint(extras):
                    envio = int(min(qtd, cap_temp[j_dest_int]))
                    movimentos.append((i, j_dest_int, envio))
                    novo_custo_transp += envio * int(inst.custos_transporte[i, j_dest_int])
                    cap_temp[j_dest_int] -= envio
                    qtd -= envio
                    if j_dest_int not in adicionados:
                        adicionados[j_dest_int] = set()
                    adicionados[j_dest_int].add(i)
                    if qtd == 0:
                        break
            if qtd > 0:
                sucesso = False
                break

        if sucesso and novo_custo_transp < custo_atual_j:
            nova = sol.copy()
            nova.y[j_fechar] = 0
            nova.x[:, j_fechar] = 0
            for i, j_dest, envio in movimentos:
                nova.x[i, j_dest] += envio
            nova.avaliar(timer=timer, verificar_conflitos=False)
            return nova, True

    # (b) Substituicao direta de facilidade aberta por fechada
    if fechadas:
        ordem_fechadas = fechadas.copy()
        rng.shuffle(ordem_fechadas)
        for j_out in ordem_abertas:
            fluxo_out = int(x[:, j_out].sum())
            clientes_out = list(atendidos_base[j_out])
            custo_out = int(inst.custos_fixos[j_out]) + sum(
                int(x[i, j_out]) * int(inst.custos_transporte[i, j_out]) for i in clientes_out
            )
            for j_in in ordem_fechadas:
                if inst.capacidades[j_in] < fluxo_out:
                    continue
                custo_in = int(inst.custos_fixos[j_in]) + sum(
                    int(x[i, j_out]) * int(inst.custos_transporte[i, j_in]) for i in clientes_out
                )
                if custo_in < custo_out:
                    nova = sol.copy()
                    nova.y[j_out] = 0
                    nova.y[j_in] = 1
                    nova.x[:, j_in] = nova.x[:, j_out]
                    nova.x[:, j_out] = 0
                    nova.avaliar(timer=timer, verificar_conflitos=False)
                    return nova, True

    # (c) Desbloqueio de conflito (focado nas facilidades abertas)
    for j1 in ordem_abertas[:40]:
        for i1 in list(atendidos_base[j1]):
            qtd_i1 = int(x[i1, j1])
            conflitos_i1 = inst.conflitos[i1]
            if not conflitos_i1:
                continue
            for j_aux in abertas:
                if j_aux == j1 or cap_restante[j_aux] < qtd_i1:
                    continue
                if not conflitos_i1.isdisjoint(atendidos_base[j_aux]):
                    continue
                for i2 in conflitos_i1:
                    if conflito_apos_saida_set(inst.conflitos[i2], atendidos_base[j1], i1, True):
                        continue
                    for j2 in abertas:
                        if j2 == j1 or x[i2, j2] == 0:
                            continue
                        cap_disp_j1 = int(cap_restante[j1] + qtd_i1)
                        qtd_i2 = int(min(x[i2, j2], cap_disp_j1))
                        custo_antes = (
                            qtd_i1 * int(inst.custos_transporte[i1, j1])
                            + qtd_i2 * int(inst.custos_transporte[i2, j2])
                        )
                        custo_depois = (
                            qtd_i1 * int(inst.custos_transporte[i1, j_aux])
                            + qtd_i2 * int(inst.custos_transporte[i2, j1])
                        )
                        if custo_depois < custo_antes:
                            nova = sol.copy()
                            nova.x[i1, j1] = 0
                            nova.x[i1, j_aux] += qtd_i1
                            nova.x[i2, j2] -= qtd_i2
                            nova.x[i2, j1] += qtd_i2
                            if nova.x[:, j2].sum() == 0:
                                nova.y[j2] = 0
                            nova.avaliar(timer=timer, verificar_conflitos=False)
                            return nova, True

    return sol, False


def vnd(sol_inicial, rng, logger=None, pool=None, timer=None, passo_inicial=0, first_improvement=True):
    """Executa a Busca em Vizinhança Variável Descendente (VND) nas vizinhanças N1, N2 e N3."""
    t0_vnd = time.perf_counter()
    vizinhancas = [
        ("vnd_n1_realocacao", vizinhanca_realocacao_fluxo),
        ("vnd_n2_swap", vizinhanca_troca_clientes),
        ("vnd_n3_facilidades", vizinhanca_estrutura_facilidades),
    ]
    atual = sol_inicial.copy()
    passo = passo_inicial

    k = 0
    while k < len(vizinhancas):
        passo += 1
        nome_viz, func_viz = vizinhancas[k]
        t0_viz = time.perf_counter()
        vizinha, melhorou = func_viz(atual, rng=rng, first_improvement=first_improvement, timer=timer)
        if timer is not None:
            timer.registrar(nome_viz, time.perf_counter() - t0_viz)

        if melhorou and vizinha.custo_total < atual.custo_total:
            atual = vizinha
            if pool is not None:
                pool.adicionar(atual)
            if logger is not None:
                logger.registrar(passo, atual.custo_total)
            k = 0
        else:
            if logger is not None:
                logger.registrar(passo, atual.custo_total)
            k += 1

    if timer is not None:
        timer.registrar("busca_local", time.perf_counter() - t0_vnd)

    return atual, passo


def perturbacao_vns(sol, nivel_k, rng, timer=None):
    """
    Perturbação (Shaking) de nível k:
    abre facilidade(s) fechada(s) e aplica transferências/trocas aleatórias viáveis.
    """
    t0 = time.perf_counter()
    inst = sol.instance
    nova = sol.copy()
    fechadas = [j for j in range(inst.J) if nova.y[j] == 0]

    # Abre ate min(2, nivel_k) facilidades fechadas para diversificar a configuracao
    if fechadas and rng.random() < 0.7:
        qtd_abrir = min(len(fechadas), max(1, nivel_k // 2))
        for j_abrir in rng.sample(fechadas, qtd_abrir):
            nova.y[j_abrir] = 1

    abertas = [j for j in range(inst.J) if nova.y[j] == 1]
    cap_restante = inst.capacidades * nova.y - nova.x.sum(axis=0)
    atendidos = construir_conjuntos_atendidos(nova.x)

    n_movimentos = max(1, nivel_k * max(1, inst.I // 40))
    for _ in range(n_movimentos):
        i1 = rng.randrange(inst.I)
        facs_i1 = [j for j in abertas if nova.x[i1, j] > 0]
        if not facs_i1:
            continue
        j1 = rng.choice(facs_i1)
        conflitos_i1 = inst.conflitos[i1]

        candidatas_espaco = [
            j for j in abertas
            if j != j1 and cap_restante[j] > 0 and conflitos_i1.isdisjoint(atendidos[j])
        ]
        if candidatas_espaco:
            j2 = rng.choice(candidatas_espaco)
            delta = int(min(nova.x[i1, j1], cap_restante[j2]))
            nova.x[i1, j1] -= delta
            nova.x[i1, j2] += delta
            cap_restante[j1] += delta
            cap_restante[j2] -= delta
            atendidos[j2].add(i1)
            if nova.x[i1, j1] == 0:
                atendidos[j1].discard(i1)
        else:
            outras_abertas = [j for j in abertas if j != j1 and atendidos[j]]
            if outras_abertas:
                j2 = rng.choice(outras_abertas)
                clientes_j2 = list(atendidos[j2])
                rng.shuffle(clientes_j2)
                for i2 in clientes_j2[:10]:
                    if i2 == i1 or nova.x[i2, j2] == 0:
                        continue
                    delta = int(min(nova.x[i1, j1], nova.x[i2, j2]))
                    sai_i2 = (nova.x[i2, j2] == delta)
                    sai_i1 = (nova.x[i1, j1] == delta)
                    if not conflito_apos_saida_set(conflitos_i1, atendidos[j2], i2, sai_i2) and not conflito_apos_saida_set(
                        inst.conflitos[i2], atendidos[j1], i1, sai_i1
                    ):
                        nova.x[i1, j1] -= delta
                        nova.x[i1, j2] += delta
                        nova.x[i2, j2] -= delta
                        nova.x[i2, j1] += delta
                        if sai_i1:
                            atendidos[j1].discard(i1)
                        if sai_i2:
                            atendidos[j2].discard(i2)
                        atendidos[j2].add(i1)
                        atendidos[j1].add(i2)
                        break

    fluxo_fac = nova.x.sum(axis=0)
    nova.y = np.where(fluxo_fac > 0, 1, 0)
    nova.avaliar(timer=timer, verificar_conflitos=False)

    if timer is not None:
        timer.registrar("perturbacao", time.perf_counter() - t0)

    return nova


def vns_vnd(instance, limite_tempo=None, k_max=4, seed=42, first_improvement=True, nome_variante="VNS+VND"):
    """
    Executa a meta-heurística VNS + VND com critério de parada por tempo (padrão: J segundos).
    O cronômetro inicia antes da construção da solução inicial gulosa.
    """
    if limite_tempo is None:
        limite_tempo = float(instance.J)

    rng = random.Random(seed)
    timer = StageTimer()
    logger = ConvergenceLogger(nome_variante, timer=timer)
    pool = ElitePool(tamanho_max=10)

    # 1. Construcao da solucao inicial gulosa
    sol_inicial = solucao_inicial_gulosa(instance, timer=timer)
    custo_inicial = sol_inicial.custo_total
    pool.adicionar(sol_inicial)

    passo = 0
    logger.registrar(passo, sol_inicial.custo_total)

    # 2. Primeira descida com VND se ainda houver tempo
    melhor = sol_inicial
    if timer.decorrido() < limite_tempo:
        melhor, passo = vnd(
            melhor, rng=rng, logger=logger, pool=pool, timer=timer,
            passo_inicial=passo, first_improvement=first_improvement,
        )

    # 3. Laco principal do VNS controlado pelo limite de tempo
    iteracoes_vns = 0
    while timer.decorrido() < limite_tempo:
        iteracoes_vns += 1
        k = 1
        while k <= k_max and timer.decorrido() < limite_tempo:
            candidata = perturbacao_vns(melhor, k, rng, timer=timer)
            candidata, passo = vnd(
                candidata, rng=rng, logger=logger, pool=pool, timer=timer,
                passo_inicial=passo, first_improvement=first_improvement,
            )

            if candidata.viavel and candidata.custo_total < melhor.custo_total:
                melhor = candidata
                pool.adicionar(melhor)
                k = 1
            else:
                k += 1

    # Verificacao completa final de viabilidade (incluindo conflitos) para garantia absoluta
    melhor.avaliar(verificar_conflitos=True)
    resumo_tempo = timer.resumo_dict()
    resumo_tempo["custo_inicial"] = custo_inicial
    resumo_tempo["custo_final"] = melhor.custo_total
    resumo_tempo["iteracoes_vns"] = iteracoes_vns
    resumo_tempo["passos_vnd"] = passo

    return melhor, pool, logger, resumo_tempo


if __name__ == "__main__":
    from instance import load_instance_from_txt

    base_dir = os.path.dirname(__file__)
    caminho = os.path.join(base_dir, "instances", "I_50.txt")
    inst = load_instance_from_txt(caminho)
    melhor, pool, logger, info = vns_vnd(inst, limite_tempo=10.0, k_max=4, seed=42)
    print(f"Instância I_50 (teste rápido 10s):")
    print(f"Custo Inicial: {info['custo_inicial']} -> Custo Final: {info['custo_final']} (Viável: {melhor.viavel})")
    print(f"Tempos por etapa: { {k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()} }")
