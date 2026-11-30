# Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B

Fuente: Fig. B.3 (L5061), Ap. B.1.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B](figB_3.png)

## Fig. B.3: valores por cantidad de tokens sintéticos (escala 200B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓, 0B (0 %) | no medido | 5.74 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| OpenWebText2 ↓, 25B (12,5 %) | no medido | 5.42 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| OpenWebText2 ↓, 50B (25 %) | no medido | 5.3 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| OpenWebText2 ↓, 75B (37,5 %) | no medido | 5.21 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| OpenWebText2 ↓, 100B (50 %) | no medido | 5.14 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| OpenWebText2 ↓, oráculo | no medido | 4.72 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| LAMBADA ↓, 0B (0 %) | no medido | 6.87 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| LAMBADA ↓, 25B (12,5 %) | no medido | 6.53 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| LAMBADA ↓, 50B (25 %) | no medido | 6.16 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| LAMBADA ↓, 75B (37,5 %) | no medido | 6.02 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| LAMBADA ↓, 100B (50 %) | no medido | 5.95 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| LAMBADA ↓, oráculo | no medido | 5.01 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Five-shot MMLU ↓, 0B (0 %) | no medido | 3.83 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| Five-shot MMLU ↓, 25B (12,5 %) | no medido | 3.62 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| Five-shot MMLU ↓, 50B (25 %) | no medido | 3.57 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| Five-shot MMLU ↓, 75B (37,5 %) | no medido | 3.47 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| Five-shot MMLU ↓, 100B (50 %) | no medido | 3.47 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| Five-shot MMLU ↓, oráculo | no medido | 3.32 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Challenge (0-shot) ↑, 0B (0 %) | no medido | 35.32% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| ARC-Challenge (0-shot) ↑, 25B (12,5 %) | no medido | 34.7% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| ARC-Challenge (0-shot) ↑, 50B (25 %) | no medido | 36.3% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| ARC-Challenge (0-shot) ↑, 75B (37,5 %) | no medido | 36.6% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| ARC-Challenge (0-shot) ↑, 100B (50 %) | no medido | 35% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| ARC-Challenge (0-shot) ↑, oráculo | no medido | 38.14% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Easy (0-shot) ↑, 0B (0 %) | no medido | 68.94% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| ARC-Easy (0-shot) ↑, 25B (12,5 %) | no medido | 70.2% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| ARC-Easy (0-shot) ↑, 50B (25 %) | no medido | 70.3% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| ARC-Easy (0-shot) ↑, 75B (37,5 %) | no medido | 71.59% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| ARC-Easy (0-shot) ↑, 100B (50 %) | no medido | 71.4% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| ARC-Easy (0-shot) ↑, oráculo | no medido | 73.23% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| SciQ (0-shot) ↑, 0B (0 %) | no medido | 90.5% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| SciQ (0-shot) ↑, 25B (12,5 %) | no medido | 89.8% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| SciQ (0-shot) ↑, 50B (25 %) | no medido | 91.8% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| SciQ (0-shot) ↑, 75B (37,5 %) | no medido | 91.5% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| SciQ (0-shot) ↑, 100B (50 %) | no medido | 90.8% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| SciQ (0-shot) ↑, oráculo | no medido | 92.9% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Winogrande (0-shot) ↑, 0B (0 %) | no medido | 60.14% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| Winogrande (0-shot) ↑, 25B (12,5 %) | no medido | 60.9% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| Winogrande (0-shot) ↑, 50B (25 %) | no medido | 61.9% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| Winogrande (0-shot) ↑, 75B (37,5 %) | no medido | 62.04% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| Winogrande (0-shot) ↑, 100B (50 %) | no medido | 61% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| Winogrande (0-shot) ↑, oráculo | no medido | 65.67% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| TriviaQA (1-shot) ↑, 0B (0 %) | no medido | 22.51% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| TriviaQA (1-shot) ↑, 25B (12,5 %) | no medido | 24% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| TriviaQA (1-shot) ↑, 50B (25 %) | no medido | 24.5% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| TriviaQA (1-shot) ↑, 75B (37,5 %) | no medido | 25.87% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| TriviaQA (1-shot) ↑, 100B (50 %) | no medido | 26.1% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| TriviaQA (1-shot) ↑, oráculo | no medido | 29.88% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| WebQS (1-shot) ↑, 0B (0 %) | no medido | 8.56% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| WebQS (1-shot) ↑, 25B (12,5 %) | no medido | 11.5% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| WebQS (1-shot) ↑, 50B (25 %) | no medido | 8.5% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| WebQS (1-shot) ↑, 75B (37,5 %) | no medido | 12.3% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| WebQS (1-shot) ↑, 100B (50 %) | no medido | 17.5% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| WebQS (1-shot) ↑, oráculo | no medido | 19.39% | Tabla 3.2 (L2386): línea base + Δ oráculo |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### heldout del pool (perplejidad por token) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 68.18 |
| SBP | 12.5 | 63.41 |
| SBP | 25 | 61.54 |
| SBP | 37.5 | 66.01 |
| oráculo | 0 | 67.04 |
| oráculo | 37.5 | 67.04 |

### MMLU sintético 5-shot (perplejidad) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 4537 |
| SBP | 12.5 | 6825 |
| SBP | 25 | 1.064e+04 |
| SBP | 37.5 | 9888 |
| oráculo | 0 | 9955 |
| oráculo | 37.5 | 9955 |

### opción múltiple sintética (exactitud, %) ↑

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Exactitud (%) |
|---|---|---|
| SBP | 0 | 25 |
| SBP | 12.5 | 31.25 |
| SBP | 25 | 25 |
| SBP | 37.5 | 31.25 |
| oráculo | 0 | 31.25 |
| oráculo | 37.5 | 31.25 |

## Notas

- Medido: brazos baseline (0 %), sbp-15360 (12,5 %), sbp-30720 (25 %), sbp (37,5 %) de sbp-200b-mixture; oráculo de sbp-200b. El eje x va en % del presupuesto (memoria: 0, 25, 50, 75, 100B de 200B) para comparar escalas.
- Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).
- Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.
- Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
