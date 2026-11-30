# Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución

Fuente: Fig. 4.6 (L3242), §4.5.1–4.5.2 (L3297–3357) y Algoritmo 1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución](fig4_6.png)

## Mejor idea de toda la búsqueda (§4.5.2)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · MockLLM: mejor exactitud (toy) (época 3) | 0.986 | — | — |
| GRPO · Claude-4.5-Sonnet: mejor exactitud | no medido | 69.4% | §4.5.2: Sonnet reaches 69.4% at epoch 2 (L3350-3351) |
| nanoGPT · Claude-4.5-Opus: mínima pérdida de validación | no medido | 3.141 | §4.5.2: Opus reaches 3.1407 at epoch 9 (L3352-3353) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### máxima exactitud por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | exactitud (toy) |
|---|---|---|
| MockLLM | 0 | 0.446 |
| MockLLM | 1 | 0.515 |
| MockLLM | 2 | 0.779 |
| MockLLM | 3 | 0.986 |

### máxima recompensa (1/pérdida) por época (nanoGPT): solo memoria

Referencia (memoria):

| Serie | época | recompensa (1/pérdida) | Fuente |
|---|---|---|---|
| Claude-4.5-Opus | 0 | 0.309 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 1 | 0.3107 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 2 | 0.3131 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 3 | 0.3147 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 4 | 0.3165 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 5 | 0.3177 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 6 | 0.318 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 7 | 0.3182 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 8 | 0.3182 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 9 | 0.3184 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 0 | 0.3084 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 1 | 0.3108 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 2 | 0.3109 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 3 | 0.3113 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 4 | 0.3117 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 5 | 0.3116 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 6 | 0.3117 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 7 | 0.3117 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 8 | 0.3116 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 9 | 0.3116 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 0 | 0.3087 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 1 | 0.3117 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 2 | 0.3128 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 3 | 0.3155 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 4 | 0.3152 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 5 | 0.3135 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 6 | 0.3125 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 7 | 0.3139 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 8 | 0.3121 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 9 | 0.3136 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |

### máxima exactitud por época (GRPO): solo memoria

Referencia (memoria):

| Serie | época | exactitud (MATH) | Fuente |
|---|---|---|---|
| Claude-4.5-Opus | 0 | 0.514 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 1 | 0.508 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 2 | 0.524 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 3 | 0.546 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 4 | 0.522 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 5 | 0.574 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 6 | 0.606 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 7 | 0.592 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 8 | 0.616 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Opus | 9 | 0.592 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 0 | 0.604 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 1 | 0.668 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 2 | 0.694 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 3 | 0.674 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 4 | 0.638 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 5 | 0.664 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 6 | 0.66 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 7 | 0.622 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 8 | 0.686 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| Claude-4.5-Sonnet | 9 | 0.672 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 0 | 0.494 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 1 | 0.502 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 2 | 0.55 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 3 | 0.582 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 4 | 0.542 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 5 | 0.5 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 6 | 0.588 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 7 | 0.576 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 8 | 0.5 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |
| GPT-5 | 9 | 0.6 | Fig. 4.6 (p.61; vector-extracted) (aproximado) |

## Notas

- MockLLM (toy (sin equivalente en la memoria), 24 ideas en 4 épocas): mejor acumulado por época = 0,446; 0,515; 0,779; 0,986; tasa de finalización por época = 83,33; 83,33; 100; 83,33 %.
- La Fig. 4.6 representa el máximo dentro de cada época, que no es monótono (D-RES-12); el mejor acumulado va en estas notas. En nanoGPT, value = 1/pérdida (L2959–2962, D-RES-2).
- Curvas de la memoria leídas de la geometría vectorial de la figura (aproximadas; ±0,002 en exactitud). El texto da 69,4 % de Claude-4.5-Sonnet en la época 2 (GRPO, L3349–3351) y 3,1407 de Claude-4.5-Opus en la época 9 (nanoGPT, L3352–3353).
- El entorno `toy` no tiene equivalente en la memoria: su curva va en un panel propio; los paneles «solo memoria» muestran las búsquedas de la memoria en nanoGPT y GRPO.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
