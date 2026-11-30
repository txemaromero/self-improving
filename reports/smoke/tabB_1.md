# Tabla B.1: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio)

Fuente: Tabla B.1 (L5191), Ap. B.1.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Tabla B.1: similitud coseno media entre d1 y el documento objetivo

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| Paired docs: media | 0.782 (n=40) | 0.79 | Table B.1 (L5191-5199; rendered PDF p.105, idx 121) |
| Random docs: media | 0.1846 (n=40) | 0.15 | Table B.1 (L5191-5199; rendered PDF p.105, idx 121) |
| Generated (SBP): media | 0.5985 (n=40) | 0.66 | Table B.1 (L5191-5199; rendered PDF p.105, idx 121) |
| Generated (Random): media | 0.5432 (n=40) | 0.32 | Table B.1 (L5191-5199; rendered PDF p.105, idx 121) |
| Paired docs: desviación típica (la memoria no la da) | 0.03027 (n=40) | — | — |
| Random docs: desviación típica (la memoria no la da) | 0.1985 (n=40) | — | — |
| Generated (SBP): desviación típica (la memoria no la da) | 0.175 (n=40) | — | — |
| Generated (Random): desviación típica (la memoria no la da) | 0.2204 (n=40) | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Embedder: hash-bow:d256:s0 (memoria: Qwen3-Embedding-0.6B); las similitudes solo son comparables con el mismo embedder.
- Sintetizador de pares aleatorios: 218 pares (los d1 de D_ST con un d2 al azar), 28 pasos desde la línea base con la receta del sintetizador de SBP; la memoria no dice cómo sorteó los pares (App. B.1.3).
- Smoke: HashEmbedder (bolsa de palabras con hash) y sintetizadores diminutos (28 pasos de synthesizer-tuning); valida la cadena, no el efecto de la memoria.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
