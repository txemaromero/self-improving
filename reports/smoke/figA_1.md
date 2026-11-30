# Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph

Fuente: Fig. A.1 (L3969), Ap. A.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph](figA_1.png)

## Resumen de los corpus Raw y EntiGraph

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| artículos | 6 | 265 | §2.3 (L1316), Fig. A.1 (L3969) |
| tokens por artículo (media) | 228.2 tokens | 5000 tokens | §2.3 (L1317) |
| tokens del corpus Raw | 0.001369M tokens | 1.3M tokens | §2.4 (L1343) |
| tokens del corpus EntiGraph | 0.01901M tokens | 455M tokens | §2.4 (L1343) |
| entidades por artículo (media) | 6 | — | — |
| artículos sin síntesis (fallos) | 0 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

### (a) Tokens del artículo

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 0.2282 | 0.216 | 0.24 |

### (b) Entidades extraídas

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 6 | 6 | 6 |

### (c) Tokens de EntiGraph por libro

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 3.167 | 3.029 | 3.285 |

## Notas

- Tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), no del tokenizador de Llama; la memoria no da los valores de los histogramas.
- Plan smoke: 6 artículos de prueba con `max_entities: 6`: los histogramas son triviales.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph synth -c configs/entigraph/quality_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
