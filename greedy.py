import os
import time
import numpy as np
from solution import Solution


def tem_conflito_na_facilidade(instance, x, cliente, facilidade):
    """Verifica se o cliente possui conflito com algum cliente já atendido na facilidade."""
    return bool(np.any(instance.matriz_conflito[cliente] & (x[:, facilidade] > 0)))


def solucao_inicial_gulosa(instance, timer=None):
    """
    Heurística construtiva gulosa determinística conforme especificação da disciplina:
    abre facilidades pela menor razão CustoFixo/Capacidade e aloca sequencialmente.
    """
    t0 = time.perf_counter()
    y = np.zeros(instance.J, dtype=int)
    x = np.zeros((instance.I, instance.J), dtype=int)

    capacidade_acumulada = 0
    facilidades_abertas = []

    for j in instance.ordem_custo_cap:
        if capacidade_acumulada >= instance.demanda_total:
            break
        j_int = int(j)
        y[j_int] = 1
        facilidades_abertas.append(j_int)
        capacidade_acumulada += int(instance.capacidades[j_int])

    demanda_restante = instance.demandas.copy()
    capacidade_restante = instance.capacidades * y

    def alocar():
        for j in facilidades_abertas:
            if capacidade_restante[j] == 0:
                continue
            atendidos_j = set(np.flatnonzero(x[:, j] > 0))
            for i in range(instance.I):
                if demanda_restante[i] == 0 or capacidade_restante[j] == 0:
                    continue
                if instance.conflitos[i].isdisjoint(atendidos_j):
                    envio = int(min(demanda_restante[i], capacidade_restante[j]))
                    x[i, j] += envio
                    demanda_restante[i] -= envio
                    capacidade_restante[j] -= envio
                    atendidos_j.add(i)

    alocar()

    for j in instance.ordem_custo_cap:
        if np.sum(demanda_restante) == 0:
            break
        j_int = int(j)
        if y[j_int] == 0:
            y[j_int] = 1
            facilidades_abertas.append(j_int)
            capacidade_restante[j_int] = instance.capacidades[j_int]
            alocar()

    if timer is not None:
        timer.registrar("construcao_inicial", time.perf_counter() - t0)

    return Solution(instance, y=y, x=x, timer=timer, verificar_conflitos=False)


def alocar_clientes_guloso(instance, y_binario, ordem_clientes=None, timer=None):
    """
    Dado um vetor binário y de facilidades abertas (ex: posição de uma partícula do PSO),
    garante capacidade suficiente e aloca os clientes priorizando menor custo de transporte.
    """
    t0 = time.perf_counter()
    y = np.array(y_binario, dtype=int)
    x = np.zeros((instance.I, instance.J), dtype=int)

    cap_acumulada = int(np.dot(instance.capacidades, y))
    if cap_acumulada < instance.demanda_total:
        for j in instance.ordem_custo_cap:
            j_int = int(j)
            if y[j_int] == 0:
                y[j_int] = 1
                cap_acumulada += int(instance.capacidades[j_int])
                if cap_acumulada >= instance.demanda_total:
                    break

    demanda_restante = instance.demandas.copy()
    capacidade_restante = instance.capacidades * y
    atendidos_por_fac = [set() for _ in range(instance.J)]

    clientes_iter = range(instance.I) if ordem_clientes is None else ordem_clientes

    for i in clientes_iter:
        if demanda_restante[i] == 0:
            continue
        conflitos_i = instance.conflitos[i]
        for j in instance.ordem_transp_cliente[i]:
            j_int = int(j)
            if capacidade_restante[j_int] == 0:
                continue
            if conflitos_i.isdisjoint(atendidos_por_fac[j_int]):
                envio = int(min(demanda_restante[i], capacidade_restante[j_int]))
                x[i, j_int] += envio
                demanda_restante[i] -= envio
                capacidade_restante[j_int] -= envio
                atendidos_por_fac[j_int].add(i)
                if demanda_restante[i] == 0:
                    break

    # Caso conflitos deixem demanda pendente, abre novas facilidades pela razao CustoFixo/Cap
    if np.sum(demanda_restante) > 0:
        pendentes = [i for i in range(instance.I) if demanda_restante[i] > 0]
        for j in instance.ordem_custo_cap:
            if not pendentes:
                break
            j_int = int(j)
            if y[j_int] == 0:
                y[j_int] = 1
                capacidade_restante[j_int] = instance.capacidades[j_int]
            if capacidade_restante[j_int] == 0:
                continue
            novos_pendentes = []
            for i in pendentes:
                if demanda_restante[i] > 0 and capacidade_restante[j_int] > 0:
                    if instance.conflitos[i].isdisjoint(atendidos_por_fac[j_int]):
                        envio = int(min(demanda_restante[i], capacidade_restante[j_int]))
                        x[i, j_int] += envio
                        demanda_restante[i] -= envio
                        capacidade_restante[j_int] -= envio
                        atendidos_por_fac[j_int].add(i)
                if demanda_restante[i] > 0:
                    novos_pendentes.append(i)
            pendentes = novos_pendentes

    # Fecha facilidades que permaneceram vazias
    fluxo_fac = x.sum(axis=0)
    y = np.where(fluxo_fac > 0, 1, 0)

    if timer is not None:
        timer.registrar("alocacao_gulosa", time.perf_counter() - t0)

    return Solution(instance, y=y, x=x, timer=timer, verificar_conflitos=False)


if __name__ == "__main__":
    from instance import load_instance_from_txt

    caminho = os.path.join(os.path.dirname(__file__), "instances", "I_50.txt")
    inst = load_instance_from_txt(caminho)
    sol = solucao_inicial_gulosa(inst)
    print(sol.resumo())
