# Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA

Fuente: Fig. 2.5 (L1667), §2.5.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA](fig2_5.png)

## Coursera Exam QA (libro cerrado)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| Llama 3 8B Base | no medido | 48.26% | Fig. 2.5, §2.5.3 (L1655) |
| EntiGraph CPT, mayor punto de la rejilla (0,012 M tokens) | 0% [0, 0] (n=12) | 53.87% | §2.5.3 (L1671–1672) |
| Rephrase con MockLLM (0,00215 M tokens) | 0% [0, 0] (n=12) | — | — |

- La referencia de EntiGraph CPT es la de 32M tokens (L1671–1672).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Coursera Exam QA

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en Coursera Exam QA (%) |
|---|---|---|
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.002 | 0 |
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.006 | 0 |
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.012 | 0 |
| Rephrase con MockLLM | 0.002155 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en Coursera Exam QA (%) | Fuente |
|---|---|---|---|
| Llama 3 8B Base (48,26 %) | 0.002 | 48.26 | Fig. 2.5, §2.5.3 (L1655) |
| Llama 3 8B Base (48,26 %) | 32 | 48.26 | Fig. 2.5, §2.5.3 (L1655) |
| EntiGraph CPT, 32M (53,87 %) | 32 | 53.87 | §2.5.3 (L1671–1672) |

## Notas

- Criterio de la memoria (L1644–1650): solo se dibujan los modelos con menos del 5 % de muestras sin respuesta válida; aquí cumplen 0 de 3 puntos de EntiGraph.
- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Rephrase con MockLLM: tasa de muestras sin respuesta válida 1.
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- Plan smoke: El corpus de prueba sustituye a las transcripciones (smoke no descarga nada); se ejercita la evaluación con varias respuestas correctas.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/coursera_smoke.yaml --set scale.grid_tokens=[2000,6000,12000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/coursera_smoke.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
