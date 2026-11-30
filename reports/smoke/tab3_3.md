# Tabla 3.3: Calidad de los documentos sintetizados a escala 200B y 1T

Fuente: Tabla 3.3 (L2564), §3.5.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Tabla 3.3: calidad de los documentos sintetizados (todas las métricas, menor es mejor)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| escala 200B / Repetition ↓ | 0% [0, 0] (n=40) | 4.3% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 200B-scale |
| escala 200B / Duplicate@1M ↓ | 0.1803% (n=1109) | 0.8% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 200B-scale |
| escala 200B / Non-factual ↓ | 0% [0, 0] (n=40) | 15.1% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 200B-scale |
| escala 200B / Pair-irrelevance ↓ | 2.5% [0, 7.5] (n=40) | 25.6% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 200B-scale |
| escala 200B / Pair-copying ↓ | 0% [0, 0] (n=40) | 0.1% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 200B-scale |
| escala 1T (3B) / Repetition ↓ | no medido | 3.9% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (3B) |
| escala 1T (3B) / Duplicate@1M ↓ | no medido | 0.8% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (3B) |
| escala 1T (3B) / Non-factual ↓ | no medido | 8.7% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (3B) |
| escala 1T (3B) / Pair-irrelevance ↓ | no medido | 7.8% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (3B) |
| escala 1T (3B) / Pair-copying ↓ | no medido | 0.9% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (3B) |
| escala 1T (6B) / Repetition ↓ | no medido | 2.6% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (6B) |
| escala 1T (6B) / Duplicate@1M ↓ | no medido | 0.3% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (6B) |
| escala 1T (6B) / Non-factual ↓ | no medido | 6.5% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (6B) |
| escala 1T (6B) / Pair-irrelevance ↓ | no medido | 6% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (6B) |
| escala 1T (6B) / Pair-copying ↓ | no medido | 0.3% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), 1T-scale (6B) |
| datos reales / Repetition ↓ | 0% [0, 0] (n=40) | 1.8% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), Real data |
| datos reales / Duplicate@1M ↓ | 0% (n=81) | 0.7% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), Real data |
| datos reales / Non-factual ↓ | 0% [0, 0] (n=40) | 1.8% | Table 3.3 (L2564-2572; rendered PDF p.46, idx 62), Real data |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Repetition, Pair-irrelevance y Pair-copying usan prompts de juez diseñados (la memoria no los publica, D-SBP-3); Non-factual usa el prompt literal de B.2.2. Intervalos: bootstrap al 95 % sobre los ítems.
- Duplicate@1M = fracción de documentos con un casi-duplicado de Jaccard ≥ 0,6 por MinHash (D-SBP-6); la memoria lo define como «fraction of unique documents» pero lo trata como menor-es-mejor.
- Datos reales: muestra de D_pretrain de sbp-200b; Pair-irrelevance y Pair-copying son «n.a.» para datos reales en la memoria.
- Smoke: jueces MockLLM (reglas sobre solapamiento de palabras); los valores no miden calidad.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp run -c configs/sbp/scale200b_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
