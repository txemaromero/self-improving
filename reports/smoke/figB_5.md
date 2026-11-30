# Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)

Fuente: Fig. B.5 (L5173), Ap. B.1.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)](figB_5.png)

## Fig. B.5: valores por cantidad de tokens sintéticos (escala 1T (6B))

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓, 0B (0 %) | no medido | 4.25 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| OpenWebText2 ↓, 125B (12,5 %) | no medido | 4.21 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| OpenWebText2 ↓, 250B (25 %) | no medido | 4.19 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| OpenWebText2 ↓, oráculo | no medido | 4.04 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| LAMBADA ↓, 0B (0 %) | no medido | 3.63 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| LAMBADA ↓, 125B (12,5 %) | no medido | 3.65 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| LAMBADA ↓, 250B (25 %) | no medido | 3.57 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| LAMBADA ↓, oráculo | no medido | 3.38 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Five-shot MMLU ↓, 0B (0 %) | no medido | 3.08 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| Five-shot MMLU ↓, 125B (12,5 %) | no medido | 3.03 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| Five-shot MMLU ↓, 250B (25 %) | no medido | 3 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| Five-shot MMLU ↓, oráculo | no medido | 2.95 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Challenge (0-shot) ↑, 0B (0 %) | no medido | 47.44% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| ARC-Challenge (0-shot) ↑, 125B (12,5 %) | no medido | 47.95% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| ARC-Challenge (0-shot) ↑, 250B (25 %) | no medido | 48.21% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| ARC-Challenge (0-shot) ↑, oráculo | no medido | 47.61% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Easy (0-shot) ↑, 0B (0 %) | no medido | 78.7% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| ARC-Easy (0-shot) ↑, 125B (12,5 %) | no medido | 79.04% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| ARC-Easy (0-shot) ↑, 250B (25 %) | no medido | 79.21% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| ARC-Easy (0-shot) ↑, oráculo | no medido | 79.55% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| SciQ (0-shot) ↑, 0B (0 %) | no medido | 92.9% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| SciQ (0-shot) ↑, 125B (12,5 %) | no medido | 95% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| SciQ (0-shot) ↑, 250B (25 %) | no medido | 94.8% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| SciQ (0-shot) ↑, oráculo | no medido | 94.7% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Winogrande (0-shot) ↑, 0B (0 %) | no medido | 70.17% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| Winogrande (0-shot) ↑, 125B (12,5 %) | no medido | 72.4% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| Winogrande (0-shot) ↑, 250B (25 %) | no medido | 70.64% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| Winogrande (0-shot) ↑, oráculo | no medido | 72.53% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| TriviaQA (1-shot) ↑, 0B (0 %) | no medido | 40.64% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| TriviaQA (1-shot) ↑, 125B (12,5 %) | no medido | 41.28% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| TriviaQA (1-shot) ↑, 250B (25 %) | no medido | 41.13% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| TriviaQA (1-shot) ↑, oráculo | no medido | 43.83% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| WebQS (1-shot) ↑, 0B (0 %) | no medido | 19.88% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| WebQS (1-shot) ↑, 125B (12,5 %) | no medido | 23.4% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| WebQS (1-shot) ↑, 250B (25 %) | no medido | 23.67% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| WebQS (1-shot) ↑, oráculo | no medido | 25.1% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Fracción sintética con la mejor exactitud QA media | no medido | 25% | App. B.1.2 discussion (L5007-5008): 'approximately 25% for 6B' |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### heldout del pool (perplejidad por token) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 68.18 |
| SBP | 12.5 | 63.41 |
| SBP | 25 | 61.54 |
| oráculo | 0 | 67.04 |
| oráculo | 25 | 67.04 |

### MMLU sintético 5-shot (perplejidad) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 4537 |
| SBP | 12.5 | 6825 |
| SBP | 25 | 1.064e+04 |
| oráculo | 0 | 9955 |
| oráculo | 25 | 9955 |

### opción múltiple sintética (exactitud, %) ↑

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Exactitud (%) |
|---|---|---|
| SBP | 0 | 25 |
| SBP | 12.5 | 31.25 |
| SBP | 25 | 25 |
| oráculo | 0 | 31.25 |
| oráculo | 25 | 31.25 |

## Notas

- Medido: brazos baseline (0 %), sbp-15360 (12,5 %), sbp-30720 (25 %) de sbp-200b-mixture; oráculo de sbp-200b. El eje x va en % del presupuesto (memoria: 0, 125, 250B de 1000B) para comparar escalas.
- Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).
- Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.
- Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla.
- No hay escala 1T en smoke: se reutilizan las ejecuciones de la Fig. B.3 con las mismas fracciones (hasta el 25 %), sin distinción de tamaño de modelo.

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
