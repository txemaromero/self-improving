# Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época

Fuente: Fig. C.1 (L7108), App. C.2 (L7067–7175).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época](figC_1.png)

## Recompensa del RL por época (Fig. C.1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · MockLLM: recompensa media, primera época (0) | 0.3176 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa máxima, primera época (0) | 0.475 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa media, última época (2) | 0.3299 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa máxima, última época (2) | 0.475 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### recompensa media por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | recompensa |
|---|---|---|
| MockLLM | 0 | 0.3176 |
| MockLLM | 1 | 0.378 |
| MockLLM | 2 | 0.3299 |

### recompensa media por época (GRPO): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.277 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| Fig. C.1 | 40 | 0.36 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| texto de C.2.2 | 0 | 0.253 | App. C.2.2 text (L7157-7158); App. C.2.2 text (L7157-7158), after 40 epochs |
| texto de C.2.2 | 40 | 0.343 | App. C.2.2 text (L7157-7158); App. C.2.2 text (L7157-7158), after 40 epochs |

### recompensa media por época (nanoGPT): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.296 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| Fig. C.1 | 68 | 0.303 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| texto de C.2.2 | 0 | 0.194 | App. C.2.2 text (L7159-7161); App. C.2.2 text (L7159-7161), after 68 epochs |
| texto de C.2.2 | 68 | 0.246 | App. C.2.2 text (L7159-7161); App. C.2.2 text (L7159-7161), after 68 epochs |

### recompensa máxima por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | recompensa |
|---|---|---|
| MockLLM | 0 | 0.475 |
| MockLLM | 1 | 0.477 |
| MockLLM | 2 | 0.475 |

### recompensa máxima por época (GRPO): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.532 | Fig. C.1 (p.139; vector-extracted) (aproximado) |

## Notas

- Recompensa = exactitud (GRPO) o 1/pérdida (nanoGPT), y 0 si la ejecución falla o el rollout no trae una idea analizable (App. C.2.1, L7142–7150; D-RES-19). Media y máximo sobre los rollouts de cada época.
- La Fig. C.1 y el texto de C.2.2 no coinciden (D-RES-14): el texto da 0,253 → 0,343 (GRPO) y 0,194 → 0,246 (nanoGPT) (L7157–7161); la figura, ~0,277 → 0,360 (GRPO) y, en nanoGPT, un eje de 0,2875 a 0,3057. Se dibujan las dos. La máxima de GRPO fluctúa entre 0,500 y 0,542 sin tendencia; para la máxima de nanoGPT no hay valores transcritos.
- «Después de 40 / 68 épocas» se dibuja en x = 40 / 68; con `rl.epochs` = 40 / 68 la última época medida es la 39 / 67.
- El entorno `toy` no tiene equivalente en la memoria, y su política es la simulada (`rl.backend = mock`, una categórica sobre el catálogo del mock): sus curvas solo prueban la cadena. Los paneles «solo memoria» muestran GRPO y nanoGPT.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher rl -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
