# Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)

Fuente: Fig. 4.5 (L3172), §4.4.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)](fig4_5.png)

### (a) Escalado secuencial con budget forcing (AIME24)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 404 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 1000 | 13.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2000 | 30 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3933 | 43.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 5300 | 50 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 6656 | 53.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 7320 | 56.7 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 8458 | 56.7 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

### (b) Escalado paralelo con voto mayoritario (GPQA Diamond)

Medido:

| Serie | Tokens de salida (suma sobre todas las preguntas) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 16 | 0 |
| s1 + budget forcing | 400 | 0 |
| s1 + budget forcing | 1612 | 0 |
| modelo base + voto mayoritario | 256 | 0 |
| modelo base + voto mayoritario | 512 | 0 |

Referencia (memoria):

| Serie | Tokens de salida (suma sobre todas las preguntas) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B + budget forcing | 3.45e+05 | 51 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B + budget forcing | 6.4e+05 | 57.6 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B + budget forcing | 9.21e+05 | 59.6 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 1.27e+05 | 45.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 5.1e+05 | 48.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 1.02e+06 | 50.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 2.04e+06 | 50 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 4.08e+06 | 51.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 8.15e+06 | 51 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

## Notas

- AIME 2024, puntos medidos: wait-2 («Wait» ×2) → 404 tok, 0,0 %.
- GPQA Diamond, voto mayoritario medido: k = 2 → 256 tok, 0,0 %; k = 4 → 512 tok, 0,0 %.
- GPQA Diamond, puntos medidos: max-16 (tope de 16 tok) → 16 tok en total, 0,0 %; no-forcing (sin forzar) → 400 tok en total, 0,0 %; wait-2 («Wait» ×2) → 1.612 tok en total, 0,0 %.
- (a) Los tres puntos más a la derecha de la memoria suprimen el fin del pensamiento 2, 4 y 6 veces añadiendo «Wait» (L3173–L3174); aquí son los ajustes wait-N. El texto dice que budget forcing lleva AIME24 del 50 % al 57 % (L3196–L3197) y que se aplana a las seis supresiones (L3186–L3187).
- (b) x de budget forcing = tokens de pensamiento medios × nº de preguntas, como en la memoria (sus tres puntos son los de la Fig. 4.4 × 198); x del voto mayoritario = tokens de salida de las k muestras sumados sobre las preguntas. El voto se hace con el modelo base a temperatura 1 (DECISIONS D-S1-8).
- (b) Según el pie (L3175–L3176) los seis puntos de voto de la memoria son k = 2, 4, …, 64, aunque su espaciado en x es 1:4:8:16:32:64 (docs/verification/s1.md).
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 14.0
- date: 2026-11-27 07:31 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
