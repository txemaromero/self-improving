# Tabla B.11: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K

Fuente: Tabla B.11 (L5745), Ap. B.4.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

## Tabla B.11: AIME 2024 (exactitud, %; IC 95 % pareado de la diferencia con s1K)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| 1K-random: exactitud | 0% [0, 0] (n=4) | 36.7% | Table B.11 |
| 1K-random − s1K: extremo inferior del IC | 0% | -26.7% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-random − s1K: extremo superior del IC | 0% | -3.3% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-diverse: exactitud | 0% [0, 0] (n=4) | 26.7% | Table B.11 |
| 1K-diverse − s1K: extremo inferior del IC | 0% | -40% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-diverse − s1K: extremo superior del IC | 0% | -10% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-longest: exactitud | 0% [0, 0] (n=4) | 33.3% | Table B.11 |
| 1K-longest − s1K: extremo inferior del IC | 0% | -36.7% | Table B.11 (L5764, 1K-longest − s1K) |
| 1K-longest − s1K: extremo superior del IC | 0% | 0% | Table B.11 (L5764, 1K-longest − s1K) |
| 59K-full: exactitud | 0% [0, 0] (n=4) | 53.3% | Table B.11 |
| 59K-full − s1K: extremo inferior del IC | 0% | -13.3% | Table B.11 (L5768, 59K-full − s1K) |
| 59K-full − s1K: extremo superior del IC | 0% | 20% | Table B.11 (L5768, 59K-full − s1K) |
| s1K: exactitud | 0% [0, 0] (n=4) | 50% | Table B.11 (s1K row, rendered page) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla B.11: MATH 500 (exactitud, %; IC 95 % pareado de la diferencia con s1K)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| 1K-random: exactitud | no medido | 90.6% | Table B.11 |
| 1K-random − s1K: extremo inferior del IC | no medido | -4.8% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-random − s1K: extremo superior del IC | no medido | 0% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-diverse: exactitud | no medido | 91.2% | Table B.11 |
| 1K-diverse − s1K: extremo inferior del IC | no medido | -4% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-diverse − s1K: extremo superior del IC | no medido | 0.2% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-longest: exactitud | no medido | 90.4% | Table B.11 |
| 1K-longest − s1K: extremo inferior del IC | no medido | -5% | Table B.11 (L5764, 1K-longest − s1K) |
| 1K-longest − s1K: extremo superior del IC | no medido | -0.2% | Table B.11 (L5764, 1K-longest − s1K) |
| 59K-full: exactitud | no medido | 92.8% | Table B.11 |
| 59K-full − s1K: extremo inferior del IC | no medido | -2.6% | Table B.11 (L5768, 59K-full − s1K) |
| 59K-full − s1K: extremo superior del IC | no medido | 2.2% | Table B.11 (L5768, 59K-full − s1K) |
| s1K: exactitud | no medido | 93% | Table B.11 (s1K row, rendered page) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Tabla B.11: GPQA Diamond (exactitud, %; IC 95 % pareado de la diferencia con s1K)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| 1K-random: exactitud | 0% [0, 0] (n=4) | 52% | Table B.11 |
| 1K-random − s1K: extremo inferior del IC | 0% | -12.6% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-random − s1K: extremo superior del IC | 0% | 2.5% | Table B.11 (L5756, 1K-random − s1K) |
| 1K-diverse: exactitud | 0% [0, 0] (n=4) | 54.6% | Table B.11 |
| 1K-diverse − s1K: extremo inferior del IC | 0% | -10.1% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-diverse − s1K: extremo superior del IC | 0% | 5.1% | Table B.11 (L5760, 1K-diverse − s1K) |
| 1K-longest: exactitud | 0% [0, 0] (n=4) | 59.6% | Table B.11 |
| 1K-longest − s1K: extremo inferior del IC | 0% | -5.1% | Table B.11 (L5764, 1K-longest − s1K) |
| 1K-longest − s1K: extremo superior del IC | 0% | 10.1% | Table B.11 (L5764, 1K-longest − s1K) |
| 59K-full: exactitud | 0% [0, 0] (n=4) | 58.1% | Table B.11 |
| 59K-full − s1K: extremo inferior del IC | 0% | -6.6% | Table B.11 (L5768, 59K-full − s1K) |
| 59K-full − s1K: extremo superior del IC | 0% | 8.6% | Table B.11 (L5768, 59K-full − s1K) |
| s1K: exactitud | 0% [0, 0] (n=4) | 57.6% | Table B.11 (s1K row, rendered page) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

## Notas

- Exactitud en el ajuste no-forcing (sin forzar). Los IC son de la diferencia con s1K sobre las mismas preguntas: bootstrap pareado al 95 % con 10.000 remuestreos, como en el pie de la tabla (L5745–L5746).
- Diferencias medidas (estimación puntual): 1K-random − s1K en AIME 2024: +0,0 pp; 1K-diverse − s1K en AIME 2024: +0,0 pp; 1K-longest − s1K en AIME 2024: +0,0 pp; 59K-full − s1K en AIME 2024: +0,0 pp; 1K-random − s1K en GPQA Diamond: +0,0 pp; 1K-diverse − s1K en GPQA Diamond: +0,0 pp; 1K-longest − s1K en GPQA Diamond: +0,0 pp; 59K-full − s1K en GPQA Diamond: +0,0 pp.
- Tamaño de cada selección en esta ejecución: s1K 40, 1K-random 40, 1K-diverse 40, 1K-longest 40, 59K-full 191. En la memoria, 1.000 ejemplos por selección y 59K-full entrena con todo el pool (L5779–L5781); aquí, con el pool filtrado por calidad.
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/ablations_smoke.yaml --set "select.ablations=[s1k, random, diverse, longest, full]" --set "eval.models=[s1k, random, diverse, longest, full]"`
- steps_seconds: 330.3
- date: 2026-11-27 07:36 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
