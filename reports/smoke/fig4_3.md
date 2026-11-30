# Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5

Fuente: Fig. 4.3 (L3062), §4.3.1–4.3.2 (L3068–3093).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5](fig4_3.png)

## Best-of-N por ideador (Fig. 4.3)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · Autoejecución · MockLLM: tasa de finalización (N = 6, 5 ejecutadas) | 83.33% | — | — |
| toy (sin equivalente en la memoria) · Autoejecución · MockLLM: rendimiento medio | 0.3896 | — | — |
| toy (sin equivalente en la memoria) · Autoejecución · MockLLM: mejor | 0.455 | — | — |
| GRPO · Autoejecución · Claude-4.5-Opus: tasa de finalización (N = 50) | no medido | 80% | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · Claude-4.5-Opus: rendimiento medio | no medido | 0.44 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · Claude-4.5-Opus: mejor | no medido | 0.514 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · Claude-4.5-Sonnet: tasa de finalización (N = 50) | no medido | 84% | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · Claude-4.5-Sonnet: rendimiento medio | no medido | 0.453 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · Claude-4.5-Sonnet: mejor | no medido | 0.604 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · GPT-5: tasa de finalización (N = 50) | no medido | 52% | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · GPT-5: rendimiento medio | no medido | 0.432 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| GRPO · Autoejecución · GPT-5: mejor | no medido | 0.486 | Fig. 4.3 (p.57; vector-extracted), accuracy |
| nanoGPT · Autoejecución · Claude-4.5-Opus: tasa de finalización (N = 50) | no medido | 96% | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · Claude-4.5-Opus: rendimiento medio | no medido | 3.528 | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · Claude-4.5-Opus: mejor | no medido | 3.237 | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · Claude-4.5-Sonnet: tasa de finalización (N = 50) | no medido | 90% | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · Claude-4.5-Sonnet: rendimiento medio | no medido | 3.323 | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · Claude-4.5-Sonnet: mejor | no medido | 3.25 | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · GPT-5: tasa de finalización (N = 50) | no medido | 64% | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · GPT-5: rendimiento medio | no medido | 3.354 | Fig. 4.3 (p.57; vector-extracted), val loss |
| nanoGPT · Autoejecución · GPT-5: mejor | no medido | 3.24 | Fig. 4.3 (p.57; vector-extracted), val loss |
| GRPO · Ejecución con GPT-5 · Claude-4.5-Sonnet: tasa de finalización (N = 50) | no medido | 42% | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Claude-4.5-Sonnet: rendimiento medio | no medido | 0.352 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Claude-4.5-Sonnet: mejor | no medido | 0.494 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Gemini 3: tasa de finalización (N = 50) | no medido | 62% | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Gemini 3: rendimiento medio | no medido | 0.451 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Gemini 3: mejor | no medido | 0.522 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Kimi-K2-Thinking: tasa de finalización (N = 50) | no medido | 54% | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Kimi-K2-Thinking: rendimiento medio | no medido | 0.429 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Kimi-K2-Thinking: mejor | no medido | 0.492 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Qwen3-235B-A22B: tasa de finalización (N = 50) | no medido | 46% | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Qwen3-235B-A22B: rendimiento medio | no medido | 0.417 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| GRPO · Ejecución con GPT-5 · Qwen3-235B-A22B: mejor | no medido | 0.502 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Claude-4.5-Sonnet: tasa de finalización (N = 50) | no medido | 78% | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Claude-4.5-Sonnet: rendimiento medio | no medido | 3.299 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Claude-4.5-Sonnet: mejor | no medido | 3.24 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Gemini 3: tasa de finalización (N = 50) | no medido | 68% | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Gemini 3: rendimiento medio | no medido | 3.389 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Gemini 3: mejor | no medido | 3.244 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Kimi-K2-Thinking: tasa de finalización (N = 50) | no medido | 62% | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Kimi-K2-Thinking: rendimiento medio | no medido | 4.292 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Kimi-K2-Thinking: mejor | no medido | 3.239 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Qwen3-235B-A22B: tasa de finalización (N = 50) | no medido | 58% | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Qwen3-235B-A22B: rendimiento medio | no medido | 3.31 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |
| nanoGPT · Ejecución con GPT-5 · Qwen3-235B-A22B: mejor | no medido | 3.238 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### toy (sin equivalente en la memoria): autoejecución, best-of-N

Medido:

| Serie | ideador | exactitud (toy) |
|---|---|---|
| media (medido) | 0 | 0.3896 |
| mejor (medido) | 0 | 0.455 |

### (a) Autoejecución (GRPO): solo memoria

Referencia (memoria):

| Serie | ideador | exactitud (MATH) | Fuente |
|---|---|---|---|
| media | 0 | 0.44 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| media | 1 | 0.453 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| media | 2 | 0.432 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| mejor | 0 | 0.514 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |
| mejor | 1 | 0.604 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |
| mejor | 2 | 0.486 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |

### (b) Autoejecución (nanoGPT): solo memoria

Referencia (memoria):

| Serie | ideador | pérdida de validación | Fuente |
|---|---|---|---|
| media | 0 | 3.528 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| media | 1 | 3.323 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| media | 2 | 3.354 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| mejor | 0 | 3.237 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |
| mejor | 1 | 3.25 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |
| mejor | 2 | 3.24 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |

### (c) Ejecución con GPT-5 (GRPO): solo memoria

Referencia (memoria):

| Serie | ideador | exactitud (MATH) | Fuente |
|---|---|---|---|
| media | 0 | 0.352 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| media | 1 | 0.451 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| media | 2 | 0.429 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| media | 3 | 0.417 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| mejor | 0 | 0.494 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| mejor | 1 | 0.522 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| mejor | 2 | 0.492 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |
| mejor | 3 | 0.502 | Fig. 4.3 (p.57; vector-extracted), accuracy, executor GPT-5 (aproximado) |

### (d) Ejecución con GPT-5 (nanoGPT): solo memoria

Referencia (memoria):

| Serie | ideador | pérdida de validación | Fuente |
|---|---|---|---|
| media | 0 | 3.299 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| media | 1 | 3.389 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| media | 2 | 4.292 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| media | 3 | 3.31 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| mejor | 0 | 3.24 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| mejor | 1 | 3.244 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| mejor | 2 | 3.239 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |
| mejor | 3 | 3.238 | Fig. 4.3 (p.57; vector-extracted), val loss, executor GPT-5 (aproximado) |

## Notas

- La memoria muestrea y ejecuta N = 50 ideas por modelo (§4.3.1, L3071); la media y el mejor se toman sobre las ideas ejecutadas con éxito y la tasa de finalización cuenta las ideas con resultado válido (L3072–3076, D-RES-12). En nanoGPT se representa la pérdida (menor es mejor), como en la figura.
- Valores de la memoria: leídos de la geometría vectorial de la Fig. 4.3 (aproximados). El texto da además 60,4 % (Sonnet, GRPO) y 3,237 (Opus, nanoGPT) (L3078–3080), las tasas de Sonnet 84 % frente a 42 % con GPT-5 en GRPO y 90 % frente a 78 % en nanoGPT (L3084–3087), y 50,2 % y 3,238 de Qwen3-235B (L3090–3091), que coinciden con los leídos. Líneas base del pie: 0,480 y 3,255 (L3063–3064).
- El entorno `toy` no tiene equivalente en la memoria: sus barras no se comparan con las de GRPO o nanoGPT, que aparecen en paneles propios marcados «solo memoria».

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher best-of-n -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
