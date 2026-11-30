# Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)

Fuente: Fig. 2.2 (L1396), §2.4.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)](fig2_2.png)

## Precisión en QuALITY QA (libro cerrado)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| Modelo base (en la memoria: Llama 3 8B Base) | 0% [0, 0] (n=12) | 39.49% | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Raw CPT | 0% [0, 0] (n=12) | 38.15% | Fig. 2.2 (L1381) |
| EntiGraph CPT, mayor punto de la rejilla (0,012 M tokens) | 0% [0, 0] (n=12) | 56.22% | Fig. 2.2, §2.4.2 (L1409) |
| Rephrase CPT, mayor punto de la rejilla (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| GPT-3.5 libro cerrado | no medido | 44.81% | §2.3 (L1333) |
| GPT-4 libro cerrado | no medido | 51.3% | §2.3 (L1333) |

- La referencia de EntiGraph CPT es la de 455M tokens (L1409).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### QuALITY QA frente a tokens sintéticos

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph CPT | 0.001 | 0 |
| EntiGraph CPT | 0.002 | 0 |
| EntiGraph CPT | 0.003 | 0 |
| EntiGraph CPT | 0.0045 | 0 |
| EntiGraph CPT | 0.006 | 0 |
| EntiGraph CPT | 0.009 | 0 |
| EntiGraph CPT | 0.012 | 0 |
| Rephrase CPT | 0.0005 | 0 |
| Rephrase CPT | 0.001 | 0 |
| Rephrase CPT | 0.002 | 0 |
| Raw CPT (0,00 %) | 0.0005 | 0 |
| Raw CPT (0,00 %) | 455 | 0 |
| Modelo base (0,00 %) | 0.0005 | 0 |
| Modelo base (0,00 %) | 455 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| GPT-4 libro cerrado (51,30 %) | 0.0005 | 51.3 | §2.3 (L1333) |
| GPT-4 libro cerrado (51,30 %) | 455 | 51.3 | §2.3 (L1333) |
| GPT-3.5 libro cerrado (44,81 %) | 0.0005 | 44.81 | §2.3 (L1333) |
| GPT-3.5 libro cerrado (44,81 %) | 455 | 44.81 | §2.3 (L1333) |
| Llama 3 8B Base (39,49 %) | 0.0005 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Llama 3 8B Base (39,49 %) | 455 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Raw CPT (38,15 %) | 0.0005 | 38.15 | Fig. 2.2 (L1381) |
| Raw CPT (38,15 %) | 455 | 38.15 | Fig. 2.2 (L1381) |
| EntiGraph CPT, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

## Notas

- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- Las rectas medidas (Raw CPT y modelo base) vienen de la ejecución de Raw CPT; GPT-3.5 y GPT-4 no se evalúan.
- La curva de Rephrase CPT de la memoria no tiene valores en el texto: no se dibuja como referencia.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/raw_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
