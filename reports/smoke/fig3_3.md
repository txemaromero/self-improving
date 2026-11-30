# Fig. 3.3: Dinámica de entrenamiento a escala 200B

Fuente: Fig. 3.3 (L2450), §3.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 3.3: Dinámica de entrenamiento a escala 200B](fig3_3.png)

### (a) Pérdida de test

Medido:

| Serie | Cómputo (% del presupuesto de tokens) | Pérdida de test (nats/token) |
|---|---|---|
| línea base (heldout del pool) | 33.33 | 4.7 |
| línea base (heldout del pool) | 66.67 | 4.223 |
| línea base (heldout del pool) | 100 | 4.222 |
| SBP (heldout del pool) | 33.33 | 4.747 |
| SBP (heldout del pool) | 66.67 | 4.266 |
| SBP (heldout del pool) | 100 | 4.19 |
| oráculo (heldout del pool) | 33.33 | 4.876 |
| oráculo (heldout del pool) | 66.67 | 4.343 |
| oráculo (heldout del pool) | 100 | 4.205 |

Referencia (memoria):

| Serie | Cómputo (% del presupuesto de tokens) | Pérdida de test (nats/token) | Fuente |
|---|---|---|---|
| línea base (OpenWebText2) | 8.389 | 2.695 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| línea base (OpenWebText2) | 12.58 | 2.603 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| línea base (OpenWebText2) | 16.78 | 2.555 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| línea base (OpenWebText2) | 20.97 | 2.529 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| línea base (OpenWebText2) | 37.75 | 2.472 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| línea base (OpenWebText2) | 88.08 | 2.448 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 8.389 | 2.749 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 12.58 | 2.641 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 16.78 | 2.592 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 20.97 | 2.558 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 37.75 | 2.489 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| SBP (OpenWebText2) | 88.08 | 2.371 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 8.389 | 2.686 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 12.58 | 2.584 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 16.78 | 2.532 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 20.97 | 2.5 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 37.75 | 2.425 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |
| oráculo (OpenWebText2) | 88.08 | 2.258 | Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada) |

### (b) SBP − línea base

Medido:

| Serie | Cómputo (% del presupuesto de tokens) | Δ pérdida (nats/token) |
|---|---|---|
| SBP − línea base (heldout del pool) | 33.33 | 0.04716 |
| SBP − línea base (heldout del pool) | 66.67 | 0.04347 |
| SBP − línea base (heldout del pool) | 100 | -0.03233 |

Referencia (memoria):

| Serie | Cómputo (% del presupuesto de tokens) | Δ pérdida (nats/token) | Fuente |
|---|---|---|---|
| SBP − línea base | 8.389 | 0.054 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| SBP − línea base | 12.58 | 0.038 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| SBP − línea base | 16.78 | 0.037 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| SBP − línea base | 20.97 | 0.029 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| SBP − línea base | 37.75 | 0.017 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| SBP − línea base | 88.08 | -0.077 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |

### (c) oráculo − línea base

Medido:

| Serie | Cómputo (% del presupuesto de tokens) | Δ pérdida (nats/token) |
|---|---|---|
| oráculo − línea base (heldout del pool) | 33.33 | 0.1758 |
| oráculo − línea base (heldout del pool) | 66.67 | 0.1198 |
| oráculo − línea base (heldout del pool) | 100 | -0.01681 |

Referencia (memoria):

| Serie | Cómputo (% del presupuesto de tokens) | Δ pérdida (nats/token) | Fuente |
|---|---|---|---|
| oráculo − línea base | 8.389 | -0.009 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| oráculo − línea base | 12.58 | -0.019 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| oráculo − línea base | 16.78 | -0.023 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| oráculo − línea base | 20.97 | -0.029 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| oráculo − línea base | 37.75 | -0.047 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |
| oráculo − línea base | 88.08 | -0.19 | Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada) |

## Notas

- Medido: heldout del pool, una instantánea cada 20 pasos y el modelo final; presupuesto de 122.880 tokens por brazo. Memoria: OpenWebText2, 200B tokens; sus marcadores caen en los pasos 2.000, 3.000, 4.000, 5.000, 9.000 y 21.000 de 8.388.608 tokens (8,4–88 % del presupuesto).
- En la memoria SBP empieza por encima de la línea base y acaba por debajo mientras la línea base se estanca (§3.5.1, L2415-2424): sus curvas ajustadas se cruzan hacia 67B tokens (34 % del presupuesto); en los marcadores, SBP sigue por encima a 75,5B y queda por debajo a 176,2B.
- Los paneles (b) y (c) restan la línea base, que es la comparación que la normalización desconocida de la memoria permite (D-SBP-7); por debajo de 0, el brazo tiene menos pérdida que la línea base.
- Medido al final: SBP 4,1898 frente a línea base 4,2221 (por debajo); oráculo 4,2053.

## Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
