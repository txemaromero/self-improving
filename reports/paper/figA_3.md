# Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)

Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.

Escala **paper**: los modelos, datos y presupuestos de la memoria.

![Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)](figA_3.png)

## Meseta de Acc(M_t)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| meseta, BFS sobre M0 (último paso: 100,000) | 0.8555 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre M0 | 0.8556 | — | — |
| meseta, BFS sobre current (último paso: 100,000) | 0.8555 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre current | 0.8556 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Acc(M_t), V = 100, p = 0,03

Medido:

| Serie | t (pasos) | Acc(M_t) |
|---|---|---|
| simulado, BFS sobre M0 | 1 | 0.02922 |
| simulado, BFS sobre M0 | 7 | 0.03098 |
| simulado, BFS sobre M0 | 22 | 0.0347 |
| simulado, BFS sobre M0 | 64 | 0.04557 |
| simulado, BFS sobre M0 | 186 | 0.07438 |
| simulado, BFS sobre M0 | 532 | 0.1426 |
| simulado, BFS sobre M0 | 1518 | 0.2791 |
| simulado, BFS sobre M0 | 4327 | 0.4926 |
| simulado, BFS sobre M0 | 1.233e+04 | 0.7217 |
| simulado, BFS sobre M0 | 3.511e+04 | 0.8438 |
| simulado, BFS sobre M0 | 1e+05 | 0.8555 |
| simulado, BFS sobre current | 1 | 0.02922 |
| simulado, BFS sobre current | 7 | 0.03098 |
| simulado, BFS sobre current | 22 | 0.03443 |
| simulado, BFS sobre current | 64 | 0.04356 |
| simulado, BFS sobre current | 186 | 0.06369 |
| simulado, BFS sobre current | 532 | 0.1035 |
| simulado, BFS sobre current | 1518 | 0.1827 |
| simulado, BFS sobre current | 4327 | 0.349 |
| simulado, BFS sobre current | 1.233e+04 | 0.6292 |
| simulado, BFS sobre current | 3.511e+04 | 0.8333 |
| simulado, BFS sobre current | 1e+05 | 0.8555 |

Referencia (memoria):

| Serie | t (pasos) | Acc(M_t) | Fuente |
|---|---|---|---|
| Fig. A.3 | 100 | 0.05 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 500 | 0.105 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1000 | 0.152 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2000 | 0.224 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 4000 | 0.347 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 8000 | 0.53 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1.2e+04 | 0.659 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2e+04 | 0.799 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 3.5e+04 | 0.88 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 5e+04 | 0.898 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1e+05 | 0.903 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |

## Notas

- La meseta depende del grafo M₀ sorteado (semilla 0); la figura publicada no da su semilla.
- Puntos de referencia: Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada); no son texto de la memoria.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph theory toy --steps 100000 --bfs-graph M0 --out artifacts/reproduce/paper/figA_3/toy_M0.json`
  - `csia entigraph theory toy --steps 100000 --bfs-graph current --out artifacts/reproduce/paper/figA_3/toy_current.json`
- steps_seconds: 5.7
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
