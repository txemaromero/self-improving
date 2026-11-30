# Tabla 4.1: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano

Fuente: Tabla 4.1 (L2886), §4.1 (L2873–2877) y §4.5.2 (L3343–3372).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Resultados principales (Tabla 4.1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria): línea base β (`researcher baseline`) | 0.351 | — | — |
| toy (sin equivalente en la memoria): búsqueda guiada por ejecución, mejor exactitud | 0.986 | — | — |
| GRPO: línea base, exactitud en MATH (`researcher baseline`) | no medido | 48% | Table 4.1 (L2886-2896, p.54) |
| GRPO: búsqueda guiada por ejecución, mejor exactitud | no medido | 69.4% | Table 4.1 (L2886-2896, p.54) |
| GRPO: mejor experto humano (CS336) | no medido | 68.8% | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: línea base, minutos hasta 3,28 en 8×H100 | no medido | 35.9min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: búsqueda guiada por ejecución, minutos hasta 3,28 en 8×H100 | no medido | 19.7min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: mejor experto humano (modded-nanogpt, dic. 2025) | no medido | 2.1min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: búsqueda, mínima pérdida de validación con 25 min (la métrica que optimiza la búsqueda) | no medido | 3.141 | §4.5.2: Opus reaches 3.1407 at epoch 9 (L3352-3353) |
| nanoGPT: línea base, pérdida de validación con 25 min (`researcher baseline`) | no medido | 3.255 | Fig. 4.3 caption (L3063-3064), 25-min budget |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Mejor idea en toy (sin equivalente en la memoria): MockLLM, época 3, value = 0,986.
- Lo que mide nuestra métrica de nanoGPT: value = 1/pérdida de validación tras 25 minutos fijos de entrenamiento (L2959–2964, D-RES-2), calculada por el evaluador protegido token a token con hiperparámetros congelados (L2970–2978, D-RES-8 y D-RES-24). La Tabla 4.1 da otra cosa: los minutos de entrenamiento hasta llegar a 3,28 en 8×H100, medidos solo para la mejor solución (L2967–2969, L3354–3357). Por eso la fila «mínima pérdida con 25 min» se compara con el 3,1407 del texto, no con los 19,7 min.
- Los minutos se miden aparte, en 8×H100, con `csia researcher time-to-target --of best|baseline`, que ejecuta `envs/nanogpt/protected/time_to_target.sh` en dos sandboxes (N-7, D-RES-26) y escribe `time_to_target_{search,baseline}.json` en el directorio de la búsqueda de nanoGPT.
- [REVISAR] β = 3,255 se midió en un hardware que la memoria no indica; en 8×H100 el calendario de 24.576 pasos necesita ~35,9 min, así que el tope de 25 min lo trunca y la pérdida de la línea base a 25 min será peor (N-9). El evaluador ejecuta el código del candidato; el riesgo residual está en N-5.
- [REVISAR] GRPO: el value es el máximo, sobre ≤ 5 checkpoints, de la exactitud en MATH test (G-1, D-RES-7), muestreada con T = 1,0 (G-4), con presupuesto de 2 h (D-RES-6, G-9) y dos opciones de `run_job.sh` que la memoria no muestra (G-7). La línea base 0,480 es la de la memoria: la búsqueda la usa como β; `csia researcher baseline` la vuelve a medir en tu hardware.
- El entorno `toy` no tiene equivalente en la memoria: sus filas no se comparan con ninguna referencia; las filas de GRPO y nanoGPT quedan «no medido» a esta escala.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher baseline --env toy -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 07:39 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
