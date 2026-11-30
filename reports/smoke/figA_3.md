# Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)

Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)](figA_3.png)

## Meseta de Acc(M_t)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| meseta, BFS sobre M0 (último paso: 2,000) | 0.3281 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre M0 | 0.8556 | — | — |
| meseta, BFS sobre current (último paso: 2,000) | 0.2157 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre current | 0.8556 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Acc(M_t), V = 100, p = 0,03

Medido:

| Serie | t (pasos) | Acc(M_t) |
|---|---|---|
| simulado, BFS sobre M0 | 2 | 0.02949 |
| simulado, BFS sobre M0 | 6 | 0.03066 |
| simulado, BFS sobre M0 | 14 | 0.03275 |
| simulado, BFS sobre M0 | 30 | 0.03688 |
| simulado, BFS sobre M0 | 62 | 0.04551 |
| simulado, BFS sobre M0 | 125 | 0.06053 |
| simulado, BFS sobre M0 | 250 | 0.08785 |
| simulado, BFS sobre M0 | 501 | 0.1377 |
| simulado, BFS sobre M0 | 1001 | 0.2155 |
| simulado, BFS sobre M0 | 2000 | 0.3281 |
| simulado, BFS sobre current | 2 | 0.02949 |
| simulado, BFS sobre current | 6 | 0.03062 |
| simulado, BFS sobre current | 14 | 0.03258 |
| simulado, BFS sobre current | 30 | 0.03632 |
| simulado, BFS sobre current | 62 | 0.04354 |
| simulado, BFS sobre current | 125 | 0.05461 |
| simulado, BFS sobre current | 250 | 0.07222 |
| simulado, BFS sobre current | 501 | 0.1009 |
| simulado, BFS sobre current | 1001 | 0.145 |
| simulado, BFS sobre current | 2000 | 0.2157 |

Referencia (memoria):

| Serie | t (pasos) | Acc(M_t) | Fuente |
|---|---|---|---|
| Fig. A.3 | 100 | 0.05 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 500 | 0.105 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1000 | 0.152 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2000 | 0.224 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |

## Notas

- La meseta depende del grafo M₀ sorteado (semilla 0); la figura publicada no da su semilla.
- Puntos de referencia: Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada); no son texto de la memoria.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph theory toy --steps 2000 --bfs-graph M0 --out artifacts/reproduce/smoke/figA_3/toy_M0.json`
  - `csia entigraph theory toy --steps 2000 --bfs-graph current --out artifacts/reproduce/smoke/figA_3/toy_current.json`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
