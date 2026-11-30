# Tabla 3.2: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición

Fuente: Tabla 3.2 (L2386), §3.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Tabla 3.2, escala 200B (medido: sbp-200b, smoke)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 5.74 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| OpenWebText2 ↓: Δ SBP | no medido | -0.53 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| OpenWebText2 ↓: Δ oráculo | no medido | -1.02 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: línea base | no medido | 6.87 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: Δ SBP | no medido | -0.85 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: Δ oráculo | no medido | -1.86 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: línea base | no medido | 3.83 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.36 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.51 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 35.32% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 1.28pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 2.82pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: línea base | no medido | 68.94% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 2.65pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 4.29pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: línea base | no medido | 90.5% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: Δ SBP | no medido | 1pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 2.4pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: línea base | no medido | 60.14% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 1.9pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 5.53pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: línea base | no medido | 22.51% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 3.36pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 7.37pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: línea base | no medido | 8.56% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: Δ SBP | no medido | 3.74pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 10.83pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: línea base | no medido | 47.66% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: Δ SBP | no medido | 2.32pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: Δ oráculo | no medido | 5.54pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 42% | §3.5.1 text: 'SBP captures 2.32/5.54 =42%' (L2412) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla 3.2, escala 1T (3B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 4.51 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| OpenWebText2 ↓: Δ SBP | no medido | -0.02 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| OpenWebText2 ↓: Δ oráculo | no medido | -0.12 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: línea base | no medido | 4.33 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: Δ SBP | no medido | -0.03 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: Δ oráculo | no medido | -0.22 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: línea base | no medido | 3.17 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.05 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 42.66% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 1.62pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 3.84pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: línea base | no medido | 75.63% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 0.42pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 2.11pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: línea base | no medido | 93.2% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: Δ SBP | no medido | 0.8pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 0.5pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: línea base | no medido | 65.19% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 1.42pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 2.92pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: línea base | no medido | 36.07% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 0.25pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 0.59pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: línea base | no medido | 19.34% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: Δ SBP | no medido | 0.54pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 0.44pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: línea base | no medido | 55.35% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: Δ SBP | no medido | 0.84pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: Δ oráculo | no medido | 1.73pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 48% | §3.5.1 text: '0.84/1.73 =48%' (L2452) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla 3.2, escala 1T (6B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 4.25 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| OpenWebText2 ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| OpenWebText2 ↓: Δ oráculo | no medido | -0.21 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: línea base | no medido | 3.63 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: Δ oráculo | no medido | -0.25 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: línea base | no medido | 3.08 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.08 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.13 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 47.44% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 0.77pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 0.17pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: línea base | no medido | 78.7% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 0.51pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 0.85pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: línea base | no medido | 92.9% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: Δ SBP | no medido | 1.9pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 1.8pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: línea base | no medido | 70.17% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 0.47pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 2.36pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: línea base | no medido | 40.64% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 0.49pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 3.19pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: línea base | no medido | 19.88% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: Δ SBP | no medido | 3.79pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 5.22pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: línea base | no medido | 58.29% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: Δ SBP | no medido | 1.32pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: Δ oráculo | no medido | 2.26pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 58% | §3.5.1 text: '1.32/2.26 = 58%' (L2454) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Sustitutos medidos en sbp-200b (smoke); sin referencia

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| heldout del pool (perplejidad por token) ↓: línea base | 68.18 | — | — |
| heldout del pool (perplejidad por token) ↓: Δ SBP | -2.169 | — | — |
| heldout del pool (perplejidad por token) ↓: Δ oráculo | -1.137 | — | — |
| heldout del pool (perplejidad por token) ↓: % del Δ del oráculo que capta SBP | 190.8% | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: línea base | 4537 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: Δ SBP | 5350 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: Δ oráculo | 5418 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: % del Δ del oráculo que capta SBP | 98.75% | — | — |
| opción múltiple sintética (exactitud, %) ↑: línea base | 25% | — | — |
| opción múltiple sintética (exactitud, %) ↑: Δ SBP | 6.25pp | — | — |
| opción múltiple sintética (exactitud, %) ↑: Δ oráculo | 6.25pp | — | — |
| opción múltiple sintética (exactitud, %) ↑: % del Δ del oráculo que capta SBP | 100% | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- La normalización de las perplejidades de la memoria es desconocida (DECISIONS D-SBP-7): compara los Δ y el % captado, no los valores absolutos.
- El % captado de la memoria es el del texto (2,32/5,54 = 42 %, L2412; 0,84/1,73 = 48 %, L2452; 1,32/2,26 = 58 %, L2454); el pie de la tabla dice «roughly 43 %» (D-SBP-11).
- Sin ejecución en este plan para: escala 1T (3B), escala 1T (6B); se muestran solo los valores de la memoria.
- Fuera de `paper` no hay OpenWebText2, LAMBADA ni MMLU locales y la QA es sintética (smoke) o lm-eval sobre un modelo pequeño (dev); la memoria advierte que SBP «cannot be scaled down» (§3.7.1).

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
