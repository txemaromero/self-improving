# Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo

Fuente: Fig. 4.7 (L3398), §4.5.3 (L3373–3407).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo](fig4_7.png)

## Mejor value con el mismo presupuesto de ideas (Fig. 4.7)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · N = 6 (época 0): best-of-N | 0.411 | — | — |
| toy (sin equivalente en la memoria) · N = 6 (época 0): búsqueda, mejor acumulado | 0.446 | — | — |
| toy (sin equivalente en la memoria) · N = 12 (época 1): best-of-N | 0.456 | — | — |
| toy (sin equivalente en la memoria) · N = 12 (época 1): búsqueda, mejor acumulado | 0.515 | — | — |
| toy (sin equivalente en la memoria) · N = 18 (época 2): best-of-N | 0.467 | — | — |
| toy (sin equivalente en la memoria) · N = 18 (época 2): búsqueda, mejor acumulado | 0.779 | — | — |
| nanoGPT · GPT-5 · N = 80 (época 0): best-of-N | no medido | 0.3089 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 80 (época 0): búsqueda | no medido | 0.3087 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 160 (época 1): best-of-N | no medido | 0.3089 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 160 (época 1): búsqueda | no medido | 0.3117 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 240 (época 2): best-of-N | no medido | 0.3091 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 240 (época 2): búsqueda | no medido | 0.3128 | Fig. 4.7 (p.64; vector-extracted) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Best-of-N frente a búsqueda (toy (sin equivalente en la memoria))

Medido:

| Serie | época t (presupuesto N = 6·(t + 1)) | exactitud (toy) |
|---|---|---|
| best-of-N (MockLLM) | 0 | 0.411 |
| best-of-N (MockLLM) | 1 | 0.456 |
| best-of-N (MockLLM) | 2 | 0.467 |
| búsqueda: mejor acumulado (MockLLM) | 0 | 0.446 |
| búsqueda: mejor acumulado (MockLLM) | 1 | 0.515 |
| búsqueda: mejor acumulado (MockLLM) | 2 | 0.779 |
| búsqueda: máximo de la época (MockLLM) | 0 | 0.446 |
| búsqueda: máximo de la época (MockLLM) | 1 | 0.515 |
| búsqueda: máximo de la época (MockLLM) | 2 | 0.779 |

### Best-of-N frente a búsqueda (nanoGPT): solo memoria

Referencia (memoria):

| Serie | época t (N = 80·(t + 1)) | recompensa (1/pérdida) | Fuente |
|---|---|---|---|
| Best-of-N, GPT-5 | 0 | 0.3089 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Best-of-N, GPT-5 | 1 | 0.3089 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Best-of-N, GPT-5 | 2 | 0.3091 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 0 | 0.3087 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 1 | 0.3117 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 2 | 0.3128 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |

## Notas

- Mismo presupuesto de muestreo (§4.5.3, L3375–3381): la época t de la búsqueda ha muestreado 6·(t + 1) ideas, y best-of-N usa las primeras N de un único pool (DECISIONS D-RES-18).
- La memoria compara las 3 primeras épocas de la búsqueda con GPT-5 (lote 80) con best-of-N para N ∈ {80, 160, 240}. Sus valores de «búsqueda» coinciden con el máximo por época de la Fig. 4.6, que en esas épocas es también el mejor acumulado; aquí se dibujan las dos curvas medidas.
- Valores de la memoria leídos de la geometría vectorial de la Fig. 4.7 (aproximados).
- Aquí las dos curvas medidas de la búsqueda coinciden: cada época mejora a las anteriores.
- El entorno `toy` no tiene equivalente en la memoria; la curva de la memoria (nanoGPT, GPT-5) va en un panel aparte.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher best-of-n -c configs/researcher/toy_smoke.yaml --set best_of_n.budgets=[6,12,18]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
