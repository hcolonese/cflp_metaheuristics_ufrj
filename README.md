# Localização de Facilidades Capacitadas com Conflitos entre Clientes (MS-CFLP-CI)

Implementação e avaliação experimental de meta-heurísticas ponto-a-ponto e populacionais para o **Problema de Localização de Facilidades Capacitadas Multi-Fonte considerando Conflitos entre Clientes** (*Multi-Source Capacitated Facility Location Problem with Customer Incompatibilities* — MS-CFLP-CI).

**Autores:** Henrique Colonese e Eduardo Martins  
**Disciplina:** Metaheurísticas em Otimização Combinatória — COPPE/UFRJ (Profª Laura Bahiense)

---

## 1. Formulação do Problema

Dado um conjunto de facilidades candidatas $J$ (cada uma com capacidade $C_j$ e custo fixo de abertura $F_j$), um conjunto de clientes $I$ (cada um com demanda $D_i$ e custo unitário de transporte $T_{ij}$) e um conjunto de pares de clientes conflitantes $E \subseteq I \times I$, busca-se determinar quais facilidades abrir ($y_j \in \{0, 1\}$) e as quantidades inteiras transportadas ($x_{ij} \in \mathbb{Z}_{\ge 0}$) de modo a minimizar:

$$\min Z = \sum_{j \in J} F_j y_j + \sum_{i \in I} \sum_{j \in J} T_{ij} x_{ij}$$

Sujeito a:
- **Atendimento integral (multi-fonte):** $\sum_{j \in J} x_{ij} = D_i, \quad \forall i \in I$
- **Limite de capacidade:** $\sum_{i \in I} x_{ij} \le C_j y_j, \quad \forall j \in J$
- **Incompatibilidade (conflitos):** para todo $(i_1, i_2) \in E$ e toda facilidade $j \in J$, não é permitido que $x_{i_1, j} > 0$ e $x_{i_2, j} > 0$ simultaneamente.

---

## 2. Métodos Implementados

- **Heurística Construtiva Gulosa (`greedy.py`):** abre facilidades em ordem crescente da razão `CustoFixo / Capacidade` até cobrir a demanda total e aloca sequencialmente os clientes respeitando capacidade residual e conflitos.
- **Abordagem Ponto-a-Ponto — `VNS + VND` (`vns_vnd.py`):**
  - **VND interno (*First Improvement*):** explora três vizinhanças em ordem crescente de custo computacional:
    1. $N_1$ (*Realocação com poda*): transfere carga para facilidades já abertas mais baratas com folga e sem conflito, fechando imediatamente facilidades que zerarem seu envio;
    2. $N_2$ (*Swap 1-para-1*): troca carga entre pares de clientes alocados em facilidades saturadas, permitindo entrada de cliente conflitante caso 100% da carga do cliente antigo saia na troca;
    3. $N_3$ (*Estrutura de facilidades*): fechamento de facilidade aberta com redistribuição de clientes, substituição de facilidade aberta por fechada (*Clopen*) e realocação de cliente bloqueador de conflito.
  - **VNS externo:** aplica perturbação estocástica viável de intensidade $k \in \{1, \dots, k_{\max}\}$ (abrindo $\max(1, \lfloor k/2 \rfloor)$ facilidades fechadas e movendo $k \cdot \lfloor I/40 \rfloor$ clientes), avaliando as variantes $k_{\max} = 4$ e $k_{\max} = 8$.
- **Abordagem Populacional — `PSO v1` e `PSO v2` (`pso.py`, `pso_v2.py`):**
  - **`PSO v1` (Binário):** discretização da velocidade via função sigmoide sobre o vetor de abertura $y \in \{0,1\}^J$, reparo de capacidade, decodificador guloso ordenado pelo grau do cliente no grafo de conflitos e reinicialização parcial (30% piores partículas) após 8 gerações sem redução do `gbest`.
  - **`PSO v2` (Prioridade Contínua + Arrependimento + Consolidação):** evolução projetada para eliminar o excesso de custo fixo observado no `PSO v1`. Opera em espaço contínuo de prioridades $p \in [0.05, 1.0]^J$ modulando o custo efetivo de transporte, aloca clientes por ordem dinâmica de **Arrependimento (*Regret-2*)** somado ao grau de conflito, executa uma etapa de **consolidação estrutural** para fechar facilidades subutilizadas e realimenta suavemente a memória da partícula. Avaliado com populações de 20 e 35 partículas.
- **Pool de Elite e Path Relinking Bidirecional (`solution.py`, `path_relinking.py`):** armazenamento das melhores soluções viáveis estruturalmente distintas e reconexão por caminhos (*Back-and-Forth*) sobre pares de alta qualidade e maior distância de Hamming em $y$, com reconstrução de fluxos guiada pelas soluções de elite e intensificação via VND nas melhores soluções intermediárias.
- **Validador Matemático Independente (`validador_solucoes.py`):** módulo isolado que relê os arquivos `.txt` originais e audita todas as soluções salvas nos pools (`.npz`), verificando integridade, 100% das demandas, capacidades, ausência total de conflitos e recálculo exato da função objetivo.

---

## 3. Estrutura do Repositório

```text
cflp_metaheuristics/
├── instance.py               # Classe Instance e parser load_instance_from_txt
├── solution.py               # Avaliação Solution, StageTimer, ConvergenceLogger e ElitePool
├── greedy.py                 # Heurística construtiva gulosa e alocador guloso por transporte
├── vns_vnd.py                # Meta-heurística ponto-a-ponto VNS + VND (N1, N2, N3)
├── pso.py                    # Meta-heurística populacional PSO v1 (Binary PSO)
├── pso_v2.py                 # Meta-heurística populacional PSO v2 (Regret-2 + Consolidação)
├── path_relinking.py         # Path Relinking Bidirecional sobre o Pool de Elite
├── experimentos.py           # Executor CLI para rodadas individuais e exportação CSV/LaTeX
├── rodar_tudo.py             # Executor paralelo (10 núcleos isolados) de VNS+VND e PSO v1
├── rodar_pso_v2.py           # Executor paralelo (10 núcleos isolados) com checkpoint do PSO v2
├── plots.py                  # Geração de gráficos comparativos e decomposição de tempo
├── validador_solucoes.py     # Auditor independente de viabilidade das soluções salvas
├── requirements.txt          # Dependências do projeto
├── instances/                # 13 instâncias oficiais (I_50.txt a I_1000.txt)
├── notebooks/                # Notebooks autocontidos compatíveis com Jupyter e Google Colab
│   ├── vns_vnd_essencial.ipynb
│   ├── pso_essencial.ipynb
│   └── pso_v2_essencial.ipynb
└── resultados/               # Tabelas resumo, logs detalhados por seed, pools (.npz) e auditoria
    ├── I_50_ofc_paralelo/ ... I_1000_ofc_paralelo/
    ├── pso_v2_oficial/
    ├── consolidado_oficial/
    └── auditoria_validacao/
```

---

## 4. Protocolo Experimental e Resultados Consolidados

Conforme protocolo oficial da disciplina:
- **Instâncias:** 13 instâncias padronizadas (`I_50` a `I_1000`, correspondentes à série `wlp01`–`wlp13` da competição *MESS-2020+1*).
- **Critério único de parada:** tempo de relógio igual a $J$ segundos por execução (50s para `I_50` até 1.000s para `I_1000`), contabilizado desde o início da construção inicial.
- **Amostragem:** 10 execuções independentes por família de meta-heurística com sementes distintas (`101, 202, ..., 1010`), divididas `5 + 5` entre variantes paramétricas ($k_{\max} \in \{4, 8\}$ no `VNS + VND`; $\text{Pop} \in \{20, 35\}$ no `PSO`).
- **Paralelismo sem interferência:** execução distribuída em 10 processos independentes com isolamento de threads (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).

| Instância (Limite) | VNS `BIni` | VNS+VND `Best` | VNS+VND `AvgV` | Após Path Relinking | PSO v1 `Best` | PSO v2 `Best` | PSO v2 `AvgV` | `BKS_Lit` (SA*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`I_50`** (50s) | 90.966 | **28.815** | 29.149,0 | **28.815** | 30.504 | 29.237 | 29.594,2 | 29.002 |
| **`I_100`** (100s) | 194.460 | **53.912** | 54.390,9 | **53.912** | 61.546 | 55.346 | 55.928,0 | 53.838 |
| **`I_150`** (150s) | 257.068 | **66.347** | 67.248,8 | **66.347** | 74.934 | 67.674 | 68.323,9 | 65.358 |
| **`I_200`** (200s) | 366.139 | **88.712** | 89.214,9 | **88.712** | 100.829 | 89.464 | 90.040,6 | 85.882 |
| **`I_250`** (250s) | 477.272 | **108.813** | 109.609,0 | **108.813** | 124.195 | 110.159 | 110.553,1 | 105.814 |
| **`I_300`** (300s) | 521.922 | **116.335** | 117.745,6 | **116.335** | 136.600 | 118.556 | 119.450,4 | 113.499 |
| **`I_400`** (400s) | 783.563 | **171.970** | 173.825,8 | **171.970** | 197.568 | 172.928 | 173.782,4 | 164.847 |
| **`I_500`** (500s) | 976.916 | 203.079 | 205.574,4 | 203.079 | 231.929 | **201.010** | 202.149,8 | 191.002 |
| **`I_600`** (600s) | 1.147.894 | 232.893 | 236.147,5 | **232.744** | 269.086 | 234.737 | 236.093,8 | 222.176 |
| **`I_700`** (700s) | 1.324.549 | 262.258 | 267.746,5 | 262.258 | 304.575 | **262.087** | 263.605,6 | 249.110 |
| **`I_800`** (800s) | 1.542.632 | 314.722 | 316.559,4 | 314.165 | 359.138 | **310.406** | 312.182,9 | 293.179 |
| **`I_900`** (900s) | 1.655.016 | 321.177 | 323.207,4 | 320.283 | 372.774 | **318.000** | 320.632,0 | 301.602 |
| **`I_1000`** (1000s) | 1.764.567 | 347.236 | 352.369,2 | 344.712 | 392.179 | **337.850** | 339.889,7 | 319.647 |

*\*Nota sobre `BKS_Lit`: valores reportados por Ceschia & Schaerf (2024) utilizando Simulated Annealing em C++ sob restrição heurística adicional de no máximo 2 facilidades por cliente (Two-Source Restriction). Na formulação multi-fonte irrestrita do problema oficial, nossa solução auditada na `I_50` (`28.815`) utiliza 3 facilidades em 2 dos 115 clientes para fechar capacidades residuais sem conflito.*

---

## 5. Como Executar

### Instalação das dependências

```bash
pip install -r requirements.txt
```

### Execução rápida em uma instância específica

```bash
# Executa VNS+VND e PSO v1 na I_50 com protocolo oficial (50s por rodada)
python experimentos.py --instancias I_50 --metodos VNS_VND VNS_VND_k8 PSO_P20 PSO_P35 --rodadas 5 --tag teste_i50

# Executa PSO v2 em instâncias selecionadas (paralelo com checkpoint)
python rodar_pso_v2.py --instancias I_50 I_100
```

### Reprodução completa da bateria oficial (13 instâncias em paralelo)

```bash
# 1. Bateria completa VNS+VND e PSO v1 (10 workers isolados)
python rodar_tudo.py --workers 10

# 2. Bateria completa PSO v2 (10 workers isolados)
python rodar_pso_v2.py --workers 10

# 3. Path Relinking Bidirecional sobre os Pools de Elite salvos
python path_relinking.py

# 4. Auditoria matemática independente de todas as soluções salvas
python validador_solucoes.py
```

---

## 6. Principais Referências

- Maia, M. R. H., Plastino, A., Souza, U. S., Ceschia, S., & Schaerf, A. (2023). *Multi-source capacitated facility location with customer incompatibilities*. Soft Computing, 27, 4685–4698.
- Ceschia, S., & Schaerf, A. (2024). *Multi-neighborhood simulated annealing for the capacitated facility location problem with customer incompatibilities*. Computers & Industrial Engineering, 188, 109858.
- Mladenović, N., & Hansen, P. (1997). *Variable neighborhood search*. Computers & Operations Research, 24(11), 1097–1100.
- Hansen, P., Mladenović, N., & Moreno Pérez, J. A. (2010). *Variable neighbourhood search: methods and applications*. Annals of Operations Research, 175, 367–407.
- Kennedy, J., & Eberhart, R. C. (1995). *Particle swarm optimization*. Proceedings of ICNN'95, 1942–1948.
- Kennedy, J., & Eberhart, R. C. (1997). *A discrete binary version of the particle swarm algorithm*. IEEE ICSMC, 4104–4108.
- Glover, F. (1997). *Tabu search and adaptive memory programming — advances, applications and challenges*. Interfaces in Computer Science and Operations Research, 1–75.
- Resende, M. G. C., & Ribeiro, C. C. (2005). *GRASP with path-relinking: Recent advances and applications*. Metaheuristics: Progress as Real Problem Solvers, 29–63.
