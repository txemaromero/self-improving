# Tabla 2.4: QA en QuALITY con RAG de libro abierto: precisión y Recall@8

Fuente: Tabla 2.4 (L1682), §2.6 y Ap. A.4.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## QuALITY QA con RAG (test)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph CPT + RAG: precisión | 0% [0, 0] (n=22) | 62.6% | Table 2.4 (L1680) |
| EntiGraph CPT + RAG: Recall@8 | 100% | 99.63% | Table 2.4 (L1680) |
| Modelo base + RAG (en la memoria: Llama 3 8B Base): precisión | 0% [0, 0] (n=22) | 60.35% | Table 2.4 (L1680) |
| Modelo base + RAG (en la memoria: Llama 3 8B Base): Recall@8 | 100% | 99.63% | Table 2.4 (L1680) |
| GPT-4 + Oracle RAG: precisión | no medido | 86.09% | Table 2.4 (L1680) |
| GPT-4 + Oracle RAG: Recall@8 | no medido | 100% | Table 2.4 (L1680) |
| GPT-3.5 + Oracle RAG: precisión | no medido | 72.6% | Table 2.4 (L1680) |
| GPT-3.5 + Oracle RAG: Recall@8 | no medido | 100% | Table 2.4 (L1680) |
| Oracle RAG con EntiGraph CPT (no está en la memoria) | 0% [0, 0] (n=22) | — | — |
| Oracle RAG con el modelo base (no está en la memoria) | 0% [0, 0] (n=22) | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- EntiGraph CPT + RAG: mejor configuración en validación: chunk_size = 256, top_k = 1, order = best_first, temperature = 0.1.
- Modelo base + RAG (en la memoria: Llama 3 8B Base): mejor configuración en validación: chunk_size = 256, top_k = 1, order = best_first, temperature = 0.1.
- Recall@8: proporción de preguntas cuyo artículo aparece entre los 8 primeros fragmentos reordenados (L1684–1685). GPT-4 y GPT-3.5 no se evalúan.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/rag_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
