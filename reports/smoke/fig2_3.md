# Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano

Fuente: Fig. 2.3 (L1473), §2.4.3 y Ap. A.7.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano](fig2_3.png)

## Afirmaciones de los resúmenes, relativas al resumen humano (= 1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph Instruct, corto: afirmaciones salientes | 0 [0, 0] (n=3) | 0.499 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, corto: afirmaciones falsas | no medido | 0.86 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, largo: afirmaciones salientes | 0 [0, 0] (n=3) | 1.181 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, largo: afirmaciones falsas | no medido | 3.95 | Fig. 2.3, read from the figure (approx.) |
| Raw Instruct, corto: afirmaciones salientes | 0 [0, 0] (n=3) | — | — |
| Raw Instruct, corto: afirmaciones falsas | no medido | — | — |
| Raw Instruct, largo: afirmaciones salientes | 0 [0, 0] (n=3) | — | — |
| Raw Instruct, largo: afirmaciones falsas | no medido | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Resúmenes de libro cerrado

Referencia (memoria):

| Serie | Afirmaciones salientes / humano | Afirmaciones falsas / humano | Fuente |
|---|---|---|---|
| EntiGraph Instruct (corto → largo) | 0.499 | 0.86 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct (corto → largo) | 1.181 | 3.95 | Fig. 2.3, read from the figure (approx.) |
| Resumen humano | 1 | 1 | Fig. 2.3: recuentos normalizados por los del resumen humano (L1473–1474, L1489–1490) |

## Notas

- EntiGraph Instruct, resumen corto: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- EntiGraph Instruct, resumen largo: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- EntiGraph Instruct: el resumen «humano» es un sustituto de prueba (primer párrafo).
- Raw Instruct, resumen corto: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- Raw Instruct, resumen largo: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- Raw Instruct: el resumen «humano» es un sustituto de prueba (primer párrafo).
- Las referencias de EntiGraph Instruct están leídas de la figura (aproximadas). Los puntos de Raw Instruct, GPT-3.5 y GPT-4 de la figura no están transcritos.
- Cada serie une el resumen corto con el largo.
- Plan smoke: El resumen «humano» es el primer párrafo de cada artículo (`human: fixture`): los cocientes solo prueban la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
