# Tabla 2.3: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente

Fuente: Tabla 2.3 (L1613), §2.5.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Solapamiento de n-gramas de tokens con el documento fuente (%)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph, n = 2 | 62.26% | 23.4% | Table 2.3 (L1610) |
| EntiGraph, n = 4 | 49.64% | 3.66% | Table 2.3 (L1610) |
| EntiGraph, n = 8 | 36.4% | 0.24% | Table 2.3 (L1610) |
| EntiGraph, n = 16 | 15.5% | 0% | Table 2.3 (L1610) |
| Rephrase, n = 2 | 84.34% | 21.35% | Table 2.3 (L1611) |
| Rephrase, n = 4 | 69.99% | 3.04% | Table 2.3 (L1611) |
| Rephrase, n = 8 | 44.13% | 0.51% | Table 2.3 (L1611) |
| Rephrase, n = 16 | 16.79% | 0.22% | Table 2.3 (L1611) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Recuento de §2.5.2 (L1600–1606): n-gramas del texto sintético de cada artículo presentes en el artículo, sumados y divididos por los tokens sintéticos, sobre 100 artículos al azar.
- La memoria tokeniza con Llama 3.1; cada escala usa el tokenizador de su config.
- Plan smoke: MockLLM compone su texto con frases del artículo, así que el solapamiento es mucho mayor que en la memoria: no es comparable.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/quality_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/rephrase_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
