# Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT

Fuente: Fig. A.2 (L4060), Ap. A.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT](figA_2.png)

## Mayor punto de cada rejilla

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph CPT (0,012 M tokens) | 0% [0, 0] (n=12) | 56.22% | Fig. 2.2, §2.4.2 (L1409) |
| Rephrase CPT (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| QA SFT (0,0015 M tokens) | 0% [0, 0] (n=12) | — | — |

- La referencia de EntiGraph CPT es la de 455M tokens (L1409).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### EntiGraph CPT, Rephrase CPT y QA SFT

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
| QA SFT | 0.0005 | 0 |
| QA SFT | 0.001 | 0 |
| QA SFT | 0.0015 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| EntiGraph CPT, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

## Notas

- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- QA SFT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- La memoria no da cifras de las curvas de Rephrase CPT y QA SFT; generar los 28M tokens de QA SFT costó más de $5K (L4070–4073).

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph scale -c configs/entigraph/qa_sft_smoke.yaml --set scale.grid_tokens=[500,1000,1500] --set eval.models=[cpt]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
