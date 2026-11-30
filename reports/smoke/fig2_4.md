# Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct

Fuente: Fig. 2.4 (L1555), §2.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct](fig2_4.png)

## Mayor punto de cada rejilla

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph con MockLLM (0,012 M tokens) | 0% [0, 0] (n=12) | — | — |
| Rephrase con MockLLM (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| Llama 3 8B Base | no medido | 39.49% | Fig. 2.2, §2.4.2 (L1381, L1409) |
| GPT-4 libro cerrado | no medido | 51.3% | §2.3 (L1333) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Generador fuerte frente a débil

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph con MockLLM | 0.001 | 0 |
| EntiGraph con MockLLM | 0.002 | 0 |
| EntiGraph con MockLLM | 0.003 | 0 |
| EntiGraph con MockLLM | 0.0045 | 0 |
| EntiGraph con MockLLM | 0.006 | 0 |
| EntiGraph con MockLLM | 0.009 | 0 |
| EntiGraph con MockLLM | 0.012 | 0 |
| Rephrase con MockLLM | 0.0005 | 0 |
| Rephrase con MockLLM | 0.001 | 0 |
| Rephrase con MockLLM | 0.002 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| GPT-4 libro cerrado (51,30 %) | 0.0005 | 51.3 | §2.3 (L1333) |
| GPT-4 libro cerrado (51,30 %) | 455 | 51.3 | §2.3 (L1333) |
| Llama 3 8B Base (39,49 %) | 0.0005 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Llama 3 8B Base (39,49 %) | 455 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| EntiGraph con GPT-4-Turbo, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

## Notas

- EntiGraph con MockLLM: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase con MockLLM: tasa de muestras sin respuesta válida 1 (3 modelos).
- Todos los brazos usan el mismo generador (MockLLM): esta ejecución no compara generadores.
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- La memoria no da cifras de las curvas con Llama 3.1 8B Instruct: con 334M tokens, EntiGraph supera a GPT-4 de libro cerrado (L1558–1559).
- Plan smoke: En smoke los dos brazos usan MockLLM, que no depende del modelo: la comparación entre generadores no tiene sentido a esta escala y solo se comprueba la cadena EntiGraph frente a Rephrase.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
