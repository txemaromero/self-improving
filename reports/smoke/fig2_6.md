# Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT

Fuente: Fig. 2.6 (L1829), §2.7.3 y Ap. A.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT](fig2_6.png)

## Parámetros de y(x) = a − b₁·r₁ˣ − b₂·r₂ˣ − b₃·r₃ˣ (x en millones de tokens)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| a | -2.025e-25 | 64.55 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| b1 | 15.22 | 13.84 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| b2 | 2.657e-06 | 8.47 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| b3 | 9.899e-07 | 3.932 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| r1 | 0 | 0.9989 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| r2 | 0 | 0.8961 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| r3 | 0 | 0.0546 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| RMSE del ajuste (puntos %) | 2.025e-25 | — | — |
| puntos ajustados | 7 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### Ajuste de mezcla de exponenciales

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph CPT (puntos medidos) | 0.001 | 0 |
| EntiGraph CPT (puntos medidos) | 0.002 | 0 |
| EntiGraph CPT (puntos medidos) | 0.003 | 0 |
| EntiGraph CPT (puntos medidos) | 0.0045 | 0 |
| EntiGraph CPT (puntos medidos) | 0.006 | 0 |
| EntiGraph CPT (puntos medidos) | 0.009 | 0 |
| EntiGraph CPT (puntos medidos) | 0.012 | 0 |
| Ajuste a los puntos medidos | 0.001 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.00114 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.001299 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.00148 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.001687 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.001923 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.002192 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.002498 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.002847 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.003245 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.003698 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.004215 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.004804 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.005475 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.00624 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.007112 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.008106 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.009238 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.01053 | -2.025e-25 |
| Ajuste a los puntos medidos | 0.012 | -2.025e-25 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| Ajuste publicado (Ap. A.5.1) | 0.1 | 39.39 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 0.1558 | 39.89 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 0.2427 | 40.52 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 0.3781 | 41.28 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 0.589 | 42.07 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 0.9176 | 42.79 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 1.429 | 43.43 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 2.227 | 44.1 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 3.469 | 44.97 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 5.404 | 46.11 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 8.419 | 47.47 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 13.12 | 48.9 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 20.43 | 50.12 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 31.83 | 50.93 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 49.59 | 51.41 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 77.25 | 51.84 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 120.3 | 52.43 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 187.5 | 53.29 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 292.1 | 54.51 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |
| Ajuste publicado (Ap. A.5.1) | 455 | 56.16 | Ap. A.5.1, memoria.txt L4507 (thesis p.89) |

## Notas

- El ajuste es el de `csia entigraph scale` (tres términos, mínimos cuadrados no lineales con SciPy; arranques y cotas propios, ver `csia.entigraph.theory.mixture_exp_fit`).
- La curva de referencia es la fórmula publicada (L4507), dibujada de 0,1 a 455 M tokens; la memoria no da los puntos de la figura.
- Todos los puntos medidos valen 0,00 %: el ajuste es degenerado y sus parámetros no significan nada.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
