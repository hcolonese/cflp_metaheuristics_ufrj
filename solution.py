import time
import numpy as np


class StageTimer:
    """Contabiliza o tempo gasto e o número de chamadas em cada etapa do algoritmo."""

    def __init__(self):
        self.inicio_global = time.perf_counter()
        self.tempos = {}
        self.chamadas = {}

    def decorrido(self):
        return time.perf_counter() - self.inicio_global

    def registrar(self, etapa, duracao):
        self.tempos[etapa] = self.tempos.get(etapa, 0.0) + duracao
        self.chamadas[etapa] = self.chamadas.get(etapa, 0) + 1

    def resumo_dict(self):
        dados = {"tempo_total": self.decorrido()}
        for etapa, t in self.tempos.items():
            dados[f"tempo_{etapa}"] = t
            dados[f"chamadas_{etapa}"] = self.chamadas[etapa]
        return dados


class Solution:
    def __init__(self, instance, y=None, x=None, timer=None, verificar_conflitos=True):
        self.instance = instance
        self.y = np.zeros(instance.J, dtype=int) if y is None else np.array(y, dtype=int)
        self.x = np.zeros((instance.I, instance.J), dtype=int) if x is None else np.array(x, dtype=int)

        self.custo_fixo = 0
        self.custo_transporte = 0
        self.custo_total = 0
        self.violacao_demanda = 0
        self.violacao_capacidade = 0
        self.violacao_conflito = 0
        self.viavel = False
        self.avaliar(timer=timer, verificar_conflitos=verificar_conflitos)

    def copy(self):
        nova = Solution.__new__(Solution)
        nova.instance = self.instance
        nova.y = self.y.copy()
        nova.x = self.x.copy()
        nova.custo_fixo = self.custo_fixo
        nova.custo_transporte = self.custo_transporte
        nova.custo_total = self.custo_total
        nova.violacao_demanda = self.violacao_demanda
        nova.violacao_capacidade = self.violacao_capacidade
        nova.violacao_conflito = self.violacao_conflito
        nova.viavel = self.viavel
        nova.fitness = self.fitness
        return nova

    def avaliar(self, peso_penalidade=10000, timer=None, verificar_conflitos=True):
        t0 = time.perf_counter()
        inst = self.instance

        fluxo_por_fac = self.x.sum(axis=0)
        self.y = np.where(fluxo_por_fac > 0, 1, self.y)

        self.custo_fixo = int(np.dot(inst.custos_fixos, self.y))
        self.custo_transporte = int(np.sum(inst.custos_transporte * self.x))
        self.custo_total = self.custo_fixo + self.custo_transporte

        atendido_cliente = self.x.sum(axis=1)
        self.violacao_demanda = int(np.sum(np.abs(inst.demandas - atendido_cliente)))

        limite_cap = inst.capacidades * self.y
        excesso = np.maximum(0, fluxo_por_fac - limite_cap)
        self.violacao_capacidade = int(np.sum(excesso))

        if verificar_conflitos:
            conflitos = 0
            abertas = np.flatnonzero(fluxo_por_fac > 0)
            for j in abertas:
                atendidos = np.flatnonzero(self.x[:, j] > 0)
                if len(atendidos) > 1:
                    sub_mat = inst.matriz_conflito[np.ix_(atendidos, atendidos)]
                    if np.any(sub_mat):
                        us, vs = np.nonzero(np.triu(sub_mat, k=1))
                        for idx_u, idx_v in zip(us, vs):
                            u, v = atendidos[idx_u], atendidos[idx_v]
                            conflitos += int(min(self.x[u, j], self.x[v, j]))
            self.violacao_conflito = conflitos
        else:
            self.violacao_conflito = 0

        total_violacoes = self.violacao_demanda + self.violacao_capacidade + self.violacao_conflito
        self.viavel = (total_violacoes == 0)
        self.fitness = self.custo_total + peso_penalidade * total_violacoes

        if timer is not None:
            timer.registrar("avaliacao", time.perf_counter() - t0)

        return self.fitness

    def resumo(self):
        inst = self.instance
        fluxo_fac = self.x.sum(axis=0)
        abertas = [j + 1 for j in range(inst.J) if self.y[j] == 1]
        linhas = [
            f"Viável: {self.viavel} | Custo Total: {self.custo_total} "
            f"(Fixo: {self.custo_fixo}, Transporte: {self.custo_transporte})",
            f"Facilidades abertas ({len(abertas)}/{inst.J}): {abertas[:20]}"
            + ("..." if len(abertas) > 20 else ""),
        ]
        if inst.J <= 15:
            for j in range(inst.J):
                if self.y[j] == 1:
                    clientes_j = [f"C{i+1}({self.x[i, j]})" for i in range(inst.I) if self.x[i, j] > 0]
                    linhas.append(
                        f"  Facilidade {j+1}: uso {fluxo_fac[j]}/{inst.capacidades[j]} -> {', '.join(clientes_j)}"
                    )
        if not self.viavel:
            linhas.append(
                f"  Violações -> Demanda: {self.violacao_demanda}, "
                f"Capacidade: {self.violacao_capacidade}, Conflito: {self.violacao_conflito}"
            )
        return "\n".join(linhas)


class ElitePool:
    """Mantém um conjunto das melhores soluções viáveis e distintas encontradas."""

    def __init__(self, tamanho_max=15):
        self.tamanho_max = tamanho_max
        self.solucoes = []

    def adicionar(self, solucao, origem=None, seed=None):
        if not solucao.viavel:
            return False

        if self.solucoes and len(self.solucoes) >= self.tamanho_max:
            if solucao.custo_total >= self.solucoes[-1].custo_total:
                return False

        for s in self.solucoes:
            if s.custo_total == solucao.custo_total and np.array_equal(s.y, solucao.y) and np.array_equal(s.x, solucao.x):
                return False

        copia = solucao.copy()
        copia.origem = origem if origem is not None else getattr(solucao, "origem", "MH")
        copia.seed = seed if seed is not None else getattr(solucao, "seed", -1)

        self.solucoes.append(copia)
        self.solucoes.sort(key=lambda s: s.custo_total)

        if len(self.solucoes) > self.tamanho_max:
            self.solucoes.pop()
        return True

    def absorver(self, outro_pool, origem=None, seed=None):
        adicionadas = 0
        for s in outro_pool.solucoes:
            if self.adicionar(s, origem=origem, seed=seed):
                adicionadas += 1
        return adicionadas

    def melhor(self):
        return self.solucoes[0] if self.solucoes else None

    def estatisticas_diversidade(self):
        n = len(self.solucoes)
        if n == 0:
            return {"qtd_solucoes": 0, "configuracoes_y_distintas": 0, "hamming_medio_y": 0.0}
        ys = [tuple(s.y.tolist()) for s in self.solucoes]
        distintas_y = len(set(ys))
        if n < 2:
            return {
                "qtd_solucoes": n,
                "melhor_custo": self.solucoes[0].custo_total,
                "pior_custo_pool": self.solucoes[-1].custo_total,
                "configuracoes_y_distintas": distintas_y,
                "hamming_medio_y": 0.0,
            }
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(int(np.sum(self.solucoes[i].y != self.solucoes[j].y)))
        return {
            "qtd_solucoes": n,
            "melhor_custo": int(self.solucoes[0].custo_total),
            "pior_custo_pool": int(self.solucoes[-1].custo_total),
            "configuracoes_y_distintas": distintas_y,
            "hamming_medio_y": round(float(np.mean(dists)), 2),
        }

    def salvar_npz(self, caminho_npz):
        if not self.solucoes:
            return
        ys = np.stack([s.y for s in self.solucoes], axis=0)
        xs = np.stack([s.x for s in self.solucoes], axis=0)
        custos = np.array([s.custo_total for s in self.solucoes], dtype=int)
        origens = np.array([getattr(s, "origem", "MH") for s in self.solucoes])
        seeds = np.array([getattr(s, "seed", -1) for s in self.solucoes], dtype=int)
        np.savez_compressed(caminho_npz, ys=ys, xs=xs, custos=custos, origens=origens, seeds=seeds)

    @classmethod
    def carregar_npz(cls, instance, caminho_npz, tamanho_max=20):
        dados = np.load(caminho_npz, allow_pickle=False)
        pool = cls(tamanho_max=tamanho_max)
        ys = dados["ys"]
        xs = dados["xs"]
        origens = dados["origens"]
        seeds = dados["seeds"]
        for idx in range(len(ys)):
            sol = Solution(instance, y=ys[idx], x=xs[idx], verificar_conflitos=True)
            pool.adicionar(sol, origem=str(origens[idx]), seed=int(seeds[idx]))
        return pool


class ConvergenceLogger:
    """Registra o histórico de convergência por passo e por tempo."""

    def __init__(self, nome_metodo, timer=None):
        self.nome_metodo = nome_metodo
        self.timer = timer
        self.inicio = time.perf_counter()
        self.historico = []
        self.melhor_custo = float("inf")

    def registrar(self, passo, custo_atual):
        tempo = self.timer.decorrido() if self.timer is not None else (time.perf_counter() - self.inicio)
        if custo_atual < self.melhor_custo:
            self.melhor_custo = custo_atual
        self.historico.append({
            "passo": int(passo),
            "tempo": round(tempo, 4),
            "custo_atual": int(custo_atual),
            "melhor_custo": int(self.melhor_custo),
        })
