# OmniGuard

Trabalho prático de Inteligência Artificial, LEI, Universidade do Minho, 2026/2027.

Simulador de um edifício que muda durante a missão, onde drones coordenados tentam apanhar
intrusos com algoritmos de procura. Só precisa de Python 3; os gráficos precisam também do
matplotlib.

## Como correr

```
python3 demo.py --level medium --seed 1    # uma missão no terminal, tick a tick
python3 compare.py levels                  # compara as duas estratégias em cada nível
python3 hypotheses.py --level hard         # testa as quatro hipóteses
python3 graphs.py                          # desenha os gráficos das tabelas de results/
```

O `compare.py` tem oito estudos: `levels`, `searches`, `heuristics`, `fleets`, `intruders`,
`distributions` (bens espalhados ou agrupados), `dynamics` (edifício parado, com as mudanças
normais ou com o triplo) e `adaptation` (com `off`, os drones planeiam como se nada fechasse e
param nas portas fechadas). Os dois scripts aceitam `--level`, por exemplo
`python3 compare.py searches --level hard`, e guardam as tabelas em `results/`. O `--runs` muda o
número de missões, mas substitui a tabela que lá estiver.

## Hipóteses

1. Mais drones capturam mais.
2. A cooperação reduz o custo operacional.
3. A coordenação acrescenta mais quando há mais drones.
4. Os drones que se adaptam às mudanças do edifício capturam mais.

O `hypotheses.py` corre as mesmas missões com várias estratégias e com 1 a 4 drones. A `independent`
prevê as rotas como a `cooperative`, mas cada drone decide sozinho: a diferença entre as duas é o
que a coordenação acrescenta, e é com ela que se testam as hipóteses 2 e 3. A `unadapted` é a
`cooperative` a planear como se nada fechasse, e testa a hipótese 4. A `direct` serve de
referência. Uma hipótese só conta como confirmada ou refutada se a diferença for
maior do que a margem de erro (95%).

As tabelas que estão em `results/` foram feitas com estes comandos, e repeti-los dá os mesmos
números:

```
python3 hypotheses.py --level hard
python3 hypotheses.py --level medium
python3 compare.py levels
python3 compare.py searches
python3 compare.py heuristics
python3 compare.py fleets
python3 compare.py intruders
python3 compare.py distributions
python3 compare.py distributions --level hard
python3 compare.py dynamics
python3 compare.py dynamics --level hard
python3 compare.py adaptation
python3 compare.py adaptation --level hard
```

Sem `--level`, o `compare.py` usa o nível médio.

O `graphs.py` desenha cada tabela numa imagem com o mesmo nome, também em `results/`. Só as
`*_missions.csv` não têm imagem: têm uma linha por missão e as médias já as resumem.

## Ficheiros

| Ficheiro | O que tem |
|---|---|
| `omniguard/building.py` | O edifício em grafo e o que pode abrir e fechar |
| `omniguard/scenario.py` | Níveis de dificuldade, geração do edifício e distribuição dos bens |
| `omniguard/agents.py` | Drones e intrusos: o oportunista rouba os três bens mais perto, o evasivo só o mais valioso e desvia-se dos drones que vê |
| `omniguard/simulation.py` | A missão, tick a tick |
| `omniguard/strategies.py` | Perseguição direta e interceção, com e sem cooperação |
| `omniguard/search/` | BFS, DFS, greedy, A*, hill climbing e heurísticas |

## Cada tick

1. O edifício muda, mas ninguém fica sem saída:
   - as portas abrem e fecham ao acaso;
   - as barreiras fecham durante 10 ticks depois de um roubo;
   - as estações podem deixar de recarregar, mas deixam passar.
2. Os drones veem os intrusos que estão perto, em linha reta e sem estantes, portas ou barreiras
   fechadas pelo meio. O que um vê, todos sabem.
3. A estratégia escolhe o destino de cada drone. Não sabe o perfil do intruso: supõe que ele vai ao
   bem com mais valor para a distância a que está.
4. Os intrusos andam e depois andam os drones. Há captura quando ficam no mesmo nó. O evasivo nunca
   passa por um drone que está a ver: se não tiver outro caminho, espera.
