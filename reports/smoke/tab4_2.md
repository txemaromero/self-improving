# Tabla 4.2: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda

Fuente: Tabla 4.2 (L3322), §4.5.4 (L3409–3418).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Ideas de hiperparámetros frente a algorítmicas en toda la búsqueda (Tabla 4.2)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · MockLLM · hiperparámetro: proporción | 79.17% | — | — |
| toy (sin equivalente en la memoria) · MockLLM · hiperparámetro: media | 0.5473 | — | — |
| toy (sin equivalente en la memoria) · MockLLM · hiperparámetro: mejor | 0.986 | — | — |
| toy (sin equivalente en la memoria) · MockLLM · algorítmica: proporción | 20.83% | — | — |
| toy (sin equivalente en la memoria) · MockLLM · algorítmica: media | 0.3925 | — | — |
| toy (sin equivalente en la memoria) · MockLLM · algorítmica: mejor | 0.455 | — | — |
| GRPO · GPT-5 · hiperparámetro: proporción | no medido | 5% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · GPT-5 · hiperparámetro: media | no medido | 45% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · GPT-5 · hiperparámetro: mejor | no medido | 50.2% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · GPT-5 · algorítmica: proporción | no medido | 95% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · GPT-5 · algorítmica: media | no medido | 44.5% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · GPT-5 · algorítmica: mejor | no medido | 60% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · hiperparámetro: proporción | no medido | 41.1% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · hiperparámetro: media | no medido | 48.4% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · hiperparámetro: mejor | no medido | 69.4% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · algorítmica: proporción | no medido | 58.9% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · algorítmica: media | no medido | 45% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Sonnet · algorítmica: mejor | no medido | 67.4% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · hiperparámetro: proporción | no medido | 3.7% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · hiperparámetro: media | no medido | 44.4% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · hiperparámetro: mejor | no medido | 50.4% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · algorítmica: proporción | no medido | 96.3% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · algorítmica: media | no medido | 46.5% | Table 4.2 (p.63, verified on the rendered page) |
| GRPO · Claude-4.5-Opus · algorítmica: mejor | no medido | 61.6% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · hiperparámetro: proporción | no medido | 15.4% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · hiperparámetro: media | no medido | 3.254 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · hiperparámetro: mejor | no medido | 3.195 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · algorítmica: proporción | no medido | 84.6% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · algorítmica: media | no medido | 3.894 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · GPT-5 · algorítmica: mejor | no medido | 3.17 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · hiperparámetro: proporción | no medido | 31.3% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · hiperparámetro: media | no medido | 3.251 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · hiperparámetro: mejor | no medido | 3.208 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · algorítmica: proporción | no medido | 68.7% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · algorítmica: media | no medido | 3.679 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Sonnet · algorítmica: mejor | no medido | 3.208 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · hiperparámetro: proporción | no medido | 8.7% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · hiperparámetro: media | no medido | 3.329 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · hiperparámetro: mejor | no medido | 3.147 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · algorítmica: proporción | no medido | 91.3% | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · algorítmica: media | no medido | 3.419 | Table 4.2 (p.63, verified on the rendered page) |
| nanoGPT · Claude-4.5-Opus · algorítmica: mejor | no medido | 3.141 | Table 4.2 (p.63, verified on the rendered page) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- MockLLM (toy (sin equivalente en la memoria)): 24 ideas de la búsqueda; 19 de hiperparámetros, 5 algorítmicas, 0 sin clasificar. Media y mejor sobre las ejecutadas con éxito, en exactitud (toy).
- La memoria clasifica todas las ideas de la búsqueda (N = 500 en GRPO y 800 en nanoGPT, L3324) con un juez LLM que no identifica (L3412–3415); el prompt `classify_v1` y el modelo juez son nuestros (D-RES-21, D-RES-13). Solo cuentan las ideas de `search`; las de best-of-N que `analyze` también clasifica se excluyen.
- En la escala smoke el juez es `MockLLM`, que llama «hiperparámetro» a toda idea que solo cambia opciones del lanzador (`researcher/mock.py`): la proporción mide el catálogo del mock, no a un modelo.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher analyze -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
