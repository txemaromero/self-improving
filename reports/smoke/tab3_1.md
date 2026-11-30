# Tabla 3.1: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond

Fuente: Tabla 3.1 (L1998), §3.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Tabla 3.1: AIME 2024 (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 44.6% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 70% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 74.4% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | 0% [0, 0] (n=4) | 26.7% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 50% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 79.8% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 72.6% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 43.3% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 63.3% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | 0% [0, 0] (n=4) | 50% | Table 3.1 (L2027), no budget forcing |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla 3.1: MATH 500 (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 85.5% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 90% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 94.8% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | no medido | 84% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 90.6% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 97.3% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 94.3% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 82.4% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 93% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | no medido | 92.6% | Table 3.1 (L2027) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla 3.1: GPQA Diamond (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 73.3% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 60% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 77.3% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | 0% [0, 0] (n=4) | 49% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 54.5% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 71.5% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 62.1% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 56.8% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 58.1% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | 0% [0, 0] (n=4) | 59.6% | Table 3.1 (L2027) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla 3.1: nº de ejemplos del ajuste de razonamiento (# ex., en miles)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| s1-32B: ejemplos de la selección s1K | 0.04K | 1K | Table 3.1 (L2027): '1K' |
| Bespoke-32B | no medido | 17K | Table 3.1 (L2025): '17K' |
| Sky-T1 | no medido | 17K | Table 3.1 (L2023): '17K' |
| r1-distill | no medido | 800K | Table 3.1 (L2018–L2019): '800K' |
| r1 | no medido | 800K | Table 3.1 (L2017): '≫800K', a lower bound |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Solo se miden las filas s1-32B (modelo ajustado con la selección s1K, ajuste «no-forcing») y Qwen2.5-32B-Instruct (el modelo base, evaluado igual). Las demás filas proceden de los informes respectivos (pie de la tabla, L1999–L2000) y no se miden.
- La memoria da otras cifras de s1-32B en la Tabla B.11 (fila s1K) y en la Fig. 4.4 (DECISIONS D-S1-10); aquí la referencia es la Tabla 3.1. Las curvas con budget forcing están en la Fig. 4.4.
- # ex. de o1-preview, o1-mini, o1, Qwen2.5-32B-Instruct y QwQ-32B: «N.A.» en la memoria (L2008–L2016). El pie dice que también se evalúa Gemini, pero la tabla no tiene esa fila.
- Benchmarks evaluados en esta ejecución: AIME 2024, GPQA Diamond; el resto figura como «no medido».
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 19.0
- date: 2026-11-27 07:30 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
