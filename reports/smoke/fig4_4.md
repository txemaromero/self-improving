# Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing

Fuente: Fig. 4.4 (L3124), §4.4.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing](fig4_4.png)

### Resolución de problemas matemáticos (MATH500)

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 499 | 64 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 983 | 80 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1814 | 85.6 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2868 | 90.6 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3199 | 93.2 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

### Matemáticas de competición (AIME24)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 404 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 500 | 0 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1000 | 13.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2000 | 30 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3933 | 43.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 5299 | 50 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 6657 | 53.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 7319 | 56.7 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

### Ciencia de nivel doctoral (GPQA Diamond)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 4 | 0 |
| s1 + budget forcing | 100 | 0 |
| s1 + budget forcing | 403 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 500 | 37.9 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 985 | 49.5 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1742 | 51 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3231 | 57.6 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 4649 | 59.6 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

## Notas

- MATH 500: no evaluado en esta ejecución (eval.benchmarks).
- AIME 2024, puntos medidos: wait-2 («Wait» ×2) → 404 tok, 0,0 %.
- GPQA Diamond, puntos medidos: max-16 (tope de 16 tok) → 4 tok, 0,0 %; no-forcing (sin forzar) → 100 tok, 0,0 %; wait-2 («Wait» ×2) → 403 tok, 0,0 %.
- Cada punto medido es un ajuste de budget forcing del modelo s1K (topes máximos de pensamiento, sin forzar y supresiones del fin del pensamiento con «Wait»); barras: IC 95 % por bootstrap.
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 7.9
- date: 2026-11-27 07:30 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
