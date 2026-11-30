# Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo

Fuente: Fig. B.2 (L4964), Ap. B.1.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo](figB_2.png)

### (a) Histograma de similitud de los candidatos top-k

Medido:

| Serie | Similitud (intervalos de 0,05) | Fracción de pares |
|---|---|---|
| candidatos top-k | 0.025 | 0 |
| candidatos top-k | 0.075 | 0.001852 |
| candidatos top-k | 0.125 | 0.02099 |
| candidatos top-k | 0.175 | 0.1654 |
| candidatos top-k | 0.225 | 0.2858 |
| candidatos top-k | 0.275 | 0.1198 |
| candidatos top-k | 0.325 | 0.02346 |
| candidatos top-k | 0.375 | 0.002469 |
| candidatos top-k | 0.425 | 0 |
| candidatos top-k | 0.475 | 0 |
| candidatos top-k | 0.525 | 0.002469 |
| candidatos top-k | 0.575 | 0.007407 |
| candidatos top-k | 0.625 | 0.03086 |
| candidatos top-k | 0.675 | 0.08889 |
| candidatos top-k | 0.725 | 0.116 |
| candidatos top-k | 0.775 | 0.09753 |
| candidatos top-k | 0.825 | 0.03333 |
| candidatos top-k | 0.875 | 0.003704 |
| candidatos top-k | 0.925 | 0 |
| candidatos top-k | 0.975 | 0 |

Referencia (memoria):

| Serie | Similitud (intervalos de 0,05) | Fracción de pares | Fuente |
|---|---|---|---|
| 100K pares submuestreados | 0.325 | 0.0006 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.375 | 0.0041 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.425 | 0.0181 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.475 | 0.0559 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.525 | 0.1264 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.575 | 0.201 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.625 | 0.231 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.675 | 0.189 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.725 | 0.1107 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.775 | 0.046 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.825 | 0.014 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.875 | 0.0027 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.925 | 0.0004 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.975 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

### (b) Pair-copying por intervalo de similitud

Medido:

| Serie | Similitud | Pair-copying (fracción) |
|---|---|---|
| juez Pair-copying | 0.325 | 0 |
| juez Pair-copying | 0.375 | 0 |
| juez Pair-copying | 0.525 | 0 |
| juez Pair-copying | 0.575 | 0 |
| juez Pair-copying | 0.625 | 0 |
| juez Pair-copying | 0.675 | 0 |
| juez Pair-copying | 0.725 | 0 |
| juez Pair-copying | 0.775 | 0 |
| juez Pair-copying | 0.825 | 0 |
| juez Pair-copying | 0.875 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.775 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.825 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.875 | 0 |

Referencia (memoria):

| Serie | Similitud | Pair-copying (fracción) | Fuente |
|---|---|---|---|
| Pair-copying | 0.3 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.35 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.4 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.45 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.5 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.55 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.6 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.65 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.7 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.75 | 0.006 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.8 | 0.02 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.85 | 0.04 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.9 | 0.045 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.91 | 0.069 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.92 | 0.08 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.93 | 0.133 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.94 | 0.243 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.95 | 0.452 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.96 | 0.551 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.97 | 0.699 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.98 | 0.856 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.99 | 0.792 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 1 | 0.933 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

### (c) Pair-irrelevance por intervalo de similitud

Medido:

| Serie | Similitud | Pair-irrelevance (fracción) |
|---|---|---|
| juez Pair-irrelevance | 0.325 | 0 |
| juez Pair-irrelevance | 0.375 | 0 |
| juez Pair-irrelevance | 0.525 | 0 |
| juez Pair-irrelevance | 0.575 | 0 |
| juez Pair-irrelevance | 0.625 | 0 |
| juez Pair-irrelevance | 0.675 | 0 |
| juez Pair-irrelevance | 0.725 | 0 |
| juez Pair-irrelevance | 0.775 | 0 |
| juez Pair-irrelevance | 0.825 | 0 |
| juez Pair-irrelevance | 0.875 | 0 |

Referencia (memoria):

| Serie | Similitud | Pair-irrelevance (fracción) | Fuente |
|---|---|---|---|
| Pair-irrelevance | 0.3 | 0.784 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.35 | 0.76 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.4 | 0.697 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.45 | 0.607 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.5 | 0.48 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.55 | 0.43 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.6 | 0.38 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.65 | 0.29 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.7 | 0.221 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.75 | 0.177 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.8 | 0.138 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.85 | 0.142 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.9 | 0.026 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.95 | 0.119 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 1 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

## Notas

- Emparejado (Ap. B.1.1): 1.620 candidatos top-20 → 218 con similitud > α = 0,75 → 0 casi-duplicados eliminados → 218 pares en D_ST (embedder hash-bow:d256:s0).
- (a) La memoria dibuja un histograma de 100K pares submuestreados (las barras suman ≈118K); aquí se usan los recuentos exactos de todos los candidatos (D-SBP-17), ambos como fracción por intervalo de 0,05.
- (b, c) La memoria rotula los ejes con «(%)», pero los valores son fracciones; el pie de (c) dice «relevance rate» y el eje Pair-irrelevance, que es lo que se dibuja (verification/sbp.md).
- Juez: mock/mock-judge; 48 pares muestreados, hasta 5 por intervalo (la memoria usa 1K); n por intervalo: 0,30: 5, 0,35: 4, 0,50: 4, 0,55: 5, 0,60: 5, 0,65: 5, 0,70: 5, 0,75: 5, 0,80: 5, 0,85: 5.
- Smoke: HashEmbedder y jueces MockLLM (reglas sobre solapamiento de palabras); valida la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
