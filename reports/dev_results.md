# Resultados medidos

Este informe lo genera `csia reproduce report` a partir de `reports/<escala>/<id>.json`, que escribe
`csia reproduce run`. Solo contiene valores medidos en ejecuciones de este repositorio. Los valores de la
memoria van siempre en su propia columna («Referencia (memoria)») o, en las figuras, como series
punteadas marcadas «(memoria)».

## Alcance

- **Máquina.** Windows 11, CPU de 12 núcleos lógicos y 16 GB de RAM, sin GPU. Hugging Face es inaccesible desde esta red (DECISIONS D-ENV-2) y no hay claves de API de LLM.
- **Escala `dev`: no ejecutada.** La especificación inicial pide una ejecución `dev` de al menos un experimento por módulo «si hay GPU», y aquí no la hay (D-REP-4).
- **Escala `smoke`: todos los resultados.** Usa modelos diminutos, datos de prueba y `MockLLM`. Sus cifras demuestran que cada tabla y figura se construye de punta a punta a partir de ejecuciones reales del código; **no** reproducen los números de la memoria.
- **Escala `paper`: solo los resultados que necesitan nada más que CPU** (la teoría del Cap. 2). Esos sí son comparables con la memoria.
- **Para medir en `dev`.** En una máquina con GPU, acceso a Hugging Face y claves en variables de entorno:

  ```bash
  csia reproduce run --all --scale dev --dry-run   # comprobar el coste estimado
  csia reproduce run --all --scale dev --yes
  csia reproduce report --preface reports/preface.md
  ```

## Entorno de la última ejecución

- date: 2026-11-27 07:39 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

## Resumen

| Resultado | smoke | dev | paper |
|---|---|---|---|
| Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M) | [medido](#fig2_2-smoke) | no ejecutado | no ejecutado |
| Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano | [medido](#fig2_3-smoke) | no ejecutado | no ejecutado |
| Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct | [medido](#fig2_4-smoke) | no ejecutado | no ejecutado |
| Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA | [medido](#fig2_5-smoke) | no ejecutado | no ejecutado |
| Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT | [medido](#fig2_6-smoke) | no ejecutado | no ejecutado |
| Tabla 2.3: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente | [medido](#tab2_3-smoke) | no ejecutado | no ejecutado |
| Tabla 2.4: QA en QuALITY con RAG de libro abierto: precisión y Recall@8 | [medido](#tab2_4-smoke) | no ejecutado | no ejecutado |
| Fig. 3.3: Dinámica de entrenamiento a escala 200B | [medido](#fig3_3-smoke) | no ejecutado | no ejecutado |
| Tabla 3.1: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond | [medido](#tab3_1-smoke) | no ejecutado | no ejecutado |
| Tabla 3.2: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición | [medido](#tab3_2-smoke) | no ejecutado | no ejecutado |
| Tabla 3.3: Calidad de los documentos sintetizados a escala 200B y 1T | [medido](#tab3_3-smoke) | no ejecutado | no ejecutado |
| Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5 | [medido](#fig4_3-smoke) | no ejecutado | no ejecutado |
| Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing | [medido](#fig4_4-smoke) | no ejecutado | no ejecutado |
| Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario) | [medido](#fig4_5-smoke) | no ejecutado | no ejecutado |
| Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución | [medido](#fig4_6-smoke) | no ejecutado | no ejecutado |
| Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo | [medido](#fig4_7-smoke) | no ejecutado | no ejecutado |
| Tabla 4.1: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano | [medido](#tab4_1-smoke) | no ejecutado | no ejecutado |
| Tabla 4.2: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda | [medido](#tab4_2-smoke) | no ejecutado | no ejecutado |
| Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph | [medido](#figA_1-smoke) | no ejecutado | no ejecutado |
| Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT | [medido](#figA_2-smoke) | no ejecutado | no ejecutado |
| Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03) | [medido](#figA_3-smoke) | no ejecutado | [medido](#figA_3-paper) |
| Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo | [medido](#figB_2-smoke) | no ejecutado | no ejecutado |
| Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B | [medido](#figB_3-smoke) | no ejecutado | no ejecutado |
| Fig. B.4: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B) | [medido](#figB_4-smoke) | no ejecutado | no ejecutado |
| Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B) | [medido](#figB_5-smoke) | no ejecutado | no ejecutado |
| Tabla B.1: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio) | [medido](#tabB_1-smoke) | no ejecutado | no ejecutado |
| Tabla B.11: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K | [medido](#tabB_11-smoke) | no ejecutado | no ejecutado |
| Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época | [medido](#figC_1-smoke) | no ejecutado | no ejecutado |

## Escala smoke

<a id="fig2_2-smoke"></a>

### Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)

Fuente: Fig. 2.2 (L1396), §2.4.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)](smoke/fig2_2.png)

#### Precisión en QuALITY QA (libro cerrado)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| Modelo base (en la memoria: Llama 3 8B Base) | 0% [0, 0] (n=12) | 39.49% | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Raw CPT | 0% [0, 0] (n=12) | 38.15% | Fig. 2.2 (L1381) |
| EntiGraph CPT, mayor punto de la rejilla (0,012 M tokens) | 0% [0, 0] (n=12) | 56.22% | Fig. 2.2, §2.4.2 (L1409) |
| Rephrase CPT, mayor punto de la rejilla (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| GPT-3.5 libro cerrado | no medido | 44.81% | §2.3 (L1333) |
| GPT-4 libro cerrado | no medido | 51.3% | §2.3 (L1333) |

- La referencia de EntiGraph CPT es la de 455M tokens (L1409).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### QuALITY QA frente a tokens sintéticos

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph CPT | 0.001 | 0 |
| EntiGraph CPT | 0.002 | 0 |
| EntiGraph CPT | 0.003 | 0 |
| EntiGraph CPT | 0.0045 | 0 |
| EntiGraph CPT | 0.006 | 0 |
| EntiGraph CPT | 0.009 | 0 |
| EntiGraph CPT | 0.012 | 0 |
| Rephrase CPT | 0.0005 | 0 |
| Rephrase CPT | 0.001 | 0 |
| Rephrase CPT | 0.002 | 0 |
| Raw CPT (0,00 %) | 0.0005 | 0 |
| Raw CPT (0,00 %) | 455 | 0 |
| Modelo base (0,00 %) | 0.0005 | 0 |
| Modelo base (0,00 %) | 455 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| GPT-4 libro cerrado (51,30 %) | 0.0005 | 51.3 | §2.3 (L1333) |
| GPT-4 libro cerrado (51,30 %) | 455 | 51.3 | §2.3 (L1333) |
| GPT-3.5 libro cerrado (44,81 %) | 0.0005 | 44.81 | §2.3 (L1333) |
| GPT-3.5 libro cerrado (44,81 %) | 455 | 44.81 | §2.3 (L1333) |
| Llama 3 8B Base (39,49 %) | 0.0005 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Llama 3 8B Base (39,49 %) | 455 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Raw CPT (38,15 %) | 0.0005 | 38.15 | Fig. 2.2 (L1381) |
| Raw CPT (38,15 %) | 455 | 38.15 | Fig. 2.2 (L1381) |
| EntiGraph CPT, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

#### Notas

- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- Las rectas medidas (Raw CPT y modelo base) vienen de la ejecución de Raw CPT; GPT-3.5 y GPT-4 no se evalúan.
- La curva de Rephrase CPT de la memoria no tiene valores en el texto: no se dibuja como referencia.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/raw_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig2_3-smoke"></a>

### Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano

Fuente: Fig. 2.3 (L1473), §2.4.3 y Ap. A.7.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano](smoke/fig2_3.png)

#### Afirmaciones de los resúmenes, relativas al resumen humano (= 1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph Instruct, corto: afirmaciones salientes | 0 [0, 0] (n=3) | 0.499 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, corto: afirmaciones falsas | no medido | 0.86 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, largo: afirmaciones salientes | 0 [0, 0] (n=3) | 1.181 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct, largo: afirmaciones falsas | no medido | 3.95 | Fig. 2.3, read from the figure (approx.) |
| Raw Instruct, corto: afirmaciones salientes | 0 [0, 0] (n=3) | — | — |
| Raw Instruct, corto: afirmaciones falsas | no medido | — | — |
| Raw Instruct, largo: afirmaciones salientes | 0 [0, 0] (n=3) | — | — |
| Raw Instruct, largo: afirmaciones falsas | no medido | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Resúmenes de libro cerrado

Referencia (memoria):

| Serie | Afirmaciones salientes / humano | Afirmaciones falsas / humano | Fuente |
|---|---|---|---|
| EntiGraph Instruct (corto → largo) | 0.499 | 0.86 | Fig. 2.3, read from the figure (approx.) |
| EntiGraph Instruct (corto → largo) | 1.181 | 3.95 | Fig. 2.3, read from the figure (approx.) |
| Resumen humano | 1 | 1 | Fig. 2.3: recuentos normalizados por los del resumen humano (L1473–1474, L1489–1490) |

#### Notas

- EntiGraph Instruct, resumen corto: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- EntiGraph Instruct, resumen largo: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- EntiGraph Instruct: el resumen «humano» es un sustituto de prueba (primer párrafo).
- Raw Instruct, resumen corto: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- Raw Instruct, resumen largo: cociente indefinido (ningún artículo con recuento humano > 0); el punto no se dibuja.
- Raw Instruct: el resumen «humano» es un sustituto de prueba (primer párrafo).
- Las referencias de EntiGraph Instruct están leídas de la figura (aproximadas). Los puntos de Raw Instruct, GPT-3.5 y GPT-4 de la figura no están transcritos.
- Cada serie une el resumen corto con el largo.
- Plan smoke: El resumen «humano» es el primer párrafo de cada artículo (`human: fixture`): los cocientes solo prueban la cadena.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig2_4-smoke"></a>

### Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct

Fuente: Fig. 2.4 (L1555), §2.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct](smoke/fig2_4.png)

#### Mayor punto de cada rejilla

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph con MockLLM (0,012 M tokens) | 0% [0, 0] (n=12) | — | — |
| Rephrase con MockLLM (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| Llama 3 8B Base | no medido | 39.49% | Fig. 2.2, §2.4.2 (L1381, L1409) |
| GPT-4 libro cerrado | no medido | 51.3% | §2.3 (L1333) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Generador fuerte frente a débil

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph con MockLLM | 0.001 | 0 |
| EntiGraph con MockLLM | 0.002 | 0 |
| EntiGraph con MockLLM | 0.003 | 0 |
| EntiGraph con MockLLM | 0.0045 | 0 |
| EntiGraph con MockLLM | 0.006 | 0 |
| EntiGraph con MockLLM | 0.009 | 0 |
| EntiGraph con MockLLM | 0.012 | 0 |
| Rephrase con MockLLM | 0.0005 | 0 |
| Rephrase con MockLLM | 0.001 | 0 |
| Rephrase con MockLLM | 0.002 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| GPT-4 libro cerrado (51,30 %) | 0.0005 | 51.3 | §2.3 (L1333) |
| GPT-4 libro cerrado (51,30 %) | 455 | 51.3 | §2.3 (L1333) |
| Llama 3 8B Base (39,49 %) | 0.0005 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| Llama 3 8B Base (39,49 %) | 455 | 39.49 | Fig. 2.2, §2.4.2 (L1381, L1409) |
| EntiGraph con GPT-4-Turbo, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

#### Notas

- EntiGraph con MockLLM: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase con MockLLM: tasa de muestras sin respuesta válida 1 (3 modelos).
- Todos los brazos usan el mismo generador (MockLLM): esta ejecución no compara generadores.
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- La memoria no da cifras de las curvas con Llama 3.1 8B Instruct: con 334M tokens, EntiGraph supera a GPT-4 de libro cerrado (L1558–1559).
- Plan smoke: En smoke los dos brazos usan MockLLM, que no depende del modelo: la comparación entre generadores no tiene sentido a esta escala y solo se comprueba la cadena EntiGraph frente a Rephrase.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig2_5-smoke"></a>

### Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA

Fuente: Fig. 2.5 (L1667), §2.5.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA](smoke/fig2_5.png)

#### Coursera Exam QA (libro cerrado)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| Llama 3 8B Base | no medido | 48.26% | Fig. 2.5, §2.5.3 (L1655) |
| EntiGraph CPT, mayor punto de la rejilla (0,012 M tokens) | 0% [0, 0] (n=12) | 53.87% | §2.5.3 (L1671–1672) |
| Rephrase con MockLLM (0,00215 M tokens) | 0% [0, 0] (n=12) | — | — |

- La referencia de EntiGraph CPT es la de 32M tokens (L1671–1672).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Coursera Exam QA

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en Coursera Exam QA (%) |
|---|---|---|
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.002 | 0 |
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.006 | 0 |
| EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja) | 0.012 | 0 |
| Rephrase con MockLLM | 0.002155 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en Coursera Exam QA (%) | Fuente |
|---|---|---|---|
| Llama 3 8B Base (48,26 %) | 0.002 | 48.26 | Fig. 2.5, §2.5.3 (L1655) |
| Llama 3 8B Base (48,26 %) | 32 | 48.26 | Fig. 2.5, §2.5.3 (L1655) |
| EntiGraph CPT, 32M (53,87 %) | 32 | 53.87 | §2.5.3 (L1671–1672) |

#### Notas

- Criterio de la memoria (L1644–1650): solo se dibujan los modelos con menos del 5 % de muestras sin respuesta válida; aquí cumplen 0 de 3 puntos de EntiGraph.
- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Rephrase con MockLLM: tasa de muestras sin respuesta válida 1.
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- Plan smoke: El corpus de prueba sustituye a las transcripciones (smoke no descarga nada); se ejercita la evaluación con varias respuestas correctas.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/coursera_smoke.yaml --set scale.grid_tokens=[2000,6000,12000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/coursera_smoke.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig2_6-smoke"></a>

### Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT

Fuente: Fig. 2.6 (L1829), §2.7.3 y Ap. A.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT](smoke/fig2_6.png)

#### Parámetros de y(x) = a − b₁·r₁ˣ − b₂·r₂ˣ − b₃·r₃ˣ (x en millones de tokens)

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

##### Ajuste de mezcla de exponenciales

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

#### Notas

- El ajuste es el de `csia entigraph scale` (tres términos, mínimos cuadrados no lineales con SciPy; arranques y cotas propios, ver `csia.entigraph.theory.mixture_exp_fit`).
- La curva de referencia es la fórmula publicada (L4507), dibujada de 0,1 a 455 M tokens; la memoria no da los puntos de la figura.
- Todos los puntos medidos valen 0,00 %: el ajuste es degenerado y sus parámetros no significan nada.

#### Ejecución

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

<a id="tab2_3-smoke"></a>

### Tabla 2.3: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente

Fuente: Tabla 2.3 (L1613), §2.5.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Solapamiento de n-gramas de tokens con el documento fuente (%)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph, n = 2 | 62.26% | 23.4% | Table 2.3 (L1610) |
| EntiGraph, n = 4 | 49.64% | 3.66% | Table 2.3 (L1610) |
| EntiGraph, n = 8 | 36.4% | 0.24% | Table 2.3 (L1610) |
| EntiGraph, n = 16 | 15.5% | 0% | Table 2.3 (L1610) |
| Rephrase, n = 2 | 84.34% | 21.35% | Table 2.3 (L1611) |
| Rephrase, n = 4 | 69.99% | 3.04% | Table 2.3 (L1611) |
| Rephrase, n = 8 | 44.13% | 0.51% | Table 2.3 (L1611) |
| Rephrase, n = 16 | 16.79% | 0.22% | Table 2.3 (L1611) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Notas

- Recuento de §2.5.2 (L1600–1606): n-gramas del texto sintético de cada artículo presentes en el artículo, sumados y divididos por los tokens sintéticos, sobre 100 artículos al azar.
- La memoria tokeniza con Llama 3.1; cada escala usa el tokenizador de su config.
- Plan smoke: MockLLM compone su texto con frases del artículo, así que el solapamiento es mucho mayor que en la memoria: no es comparable.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/quality_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/rephrase_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="tab2_4-smoke"></a>

### Tabla 2.4: QA en QuALITY con RAG de libro abierto: precisión y Recall@8

Fuente: Tabla 2.4 (L1682), §2.6 y Ap. A.4.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### QuALITY QA con RAG (test)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph CPT + RAG: precisión | 0% [0, 0] (n=22) | 62.6% | Table 2.4 (L1680) |
| EntiGraph CPT + RAG: Recall@8 | 100% | 99.63% | Table 2.4 (L1680) |
| Modelo base + RAG (en la memoria: Llama 3 8B Base): precisión | 0% [0, 0] (n=22) | 60.35% | Table 2.4 (L1680) |
| Modelo base + RAG (en la memoria: Llama 3 8B Base): Recall@8 | 100% | 99.63% | Table 2.4 (L1680) |
| GPT-4 + Oracle RAG: precisión | no medido | 86.09% | Table 2.4 (L1680) |
| GPT-4 + Oracle RAG: Recall@8 | no medido | 100% | Table 2.4 (L1680) |
| GPT-3.5 + Oracle RAG: precisión | no medido | 72.6% | Table 2.4 (L1680) |
| GPT-3.5 + Oracle RAG: Recall@8 | no medido | 100% | Table 2.4 (L1680) |
| Oracle RAG con EntiGraph CPT (no está en la memoria) | 0% [0, 0] (n=22) | — | — |
| Oracle RAG con el modelo base (no está en la memoria) | 0% [0, 0] (n=22) | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Notas

- EntiGraph CPT + RAG: mejor configuración en validación: chunk_size = 256, top_k = 1, order = best_first, temperature = 0.1.
- Modelo base + RAG (en la memoria: Llama 3 8B Base): mejor configuración en validación: chunk_size = 256, top_k = 1, order = best_first, temperature = 0.1.
- Recall@8: proporción de preguntas cuyo artículo aparece entre los 8 primeros fragmentos reordenados (L1684–1685). GPT-4 y GPT-3.5 no se evalúan.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph run -c configs/entigraph/rag_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig3_3-smoke"></a>

### Fig. 3.3: Dinámica de entrenamiento a escala 200B

Fuente: Fig. 3.3 (L2450), §3.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 3.3: Dinámica de entrenamiento a escala 200B](smoke/fig3_3.png)

##### (a) Pérdida de test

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

##### (b) SBP − línea base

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

##### (c) oráculo − línea base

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

#### Notas

- Medido: heldout del pool, una instantánea cada 20 pasos y el modelo final; presupuesto de 122.880 tokens por brazo. Memoria: OpenWebText2, 200B tokens; sus marcadores caen en los pasos 2.000, 3.000, 4.000, 5.000, 9.000 y 21.000 de 8.388.608 tokens (8,4–88 % del presupuesto).
- En la memoria SBP empieza por encima de la línea base y acaba por debajo mientras la línea base se estanca (§3.5.1, L2415-2424): sus curvas ajustadas se cruzan hacia 67B tokens (34 % del presupuesto); en los marcadores, SBP sigue por encima a 75,5B y queda por debajo a 176,2B.
- Los paneles (b) y (c) restan la línea base, que es la comparación que la normalización desconocida de la memoria permite (D-SBP-7); por debajo de 0, el brazo tiene menos pérdida que la línea base.
- Medido al final: SBP 4,1898 frente a línea base 4,2221 (por debajo); oráculo 4,2053.

#### Ejecución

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

<a id="tab3_1-smoke"></a>

### Tabla 3.1: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond

Fuente: Tabla 3.1 (L1998), §3.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Tabla 3.1: AIME 2024 (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 44.6% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 70% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 74.4% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | 0% [0, 0] (n=4) | 26.7% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 50% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 79.8% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 72.6% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 43.3% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 63.3% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | 0% [0, 0] (n=4) | 50% | Table 3.1 (L2027), no budget forcing |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Tabla 3.1: MATH 500 (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 85.5% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 90% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 94.8% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | no medido | 84% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 90.6% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 97.3% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 94.3% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 82.4% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 93% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | no medido | 92.6% | Table 3.1 (L2027) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Tabla 3.1: GPQA Diamond (exactitud, %)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| o1-preview (solo API) | no medido | 73.3% | Table 3.1 (L2008) |
| o1-mini (solo API) | no medido | 60% | Table 3.1 (L2009) |
| o1 (solo API) | no medido | 77.3% | Table 3.1 (L2010) |
| Qwen2.5-32B-Instruct (pesos abiertos, modelo base) | 0% [0, 0] (n=4) | 49% | Table 3.1 (L2014) |
| QwQ-32B (pesos abiertos) | no medido | 54.5% | Table 3.1 (L2016) |
| r1 (pesos abiertos) | no medido | 71.5% | Table 3.1 (L2017) |
| r1-distill (pesos abiertos) | no medido | 62.1% | Table 3.1 (L2018) |
| Sky-T1 (pesos y datos abiertos) | no medido | 56.8% | Table 3.1 (L2023) |
| Bespoke-32B (pesos y datos abiertos) | no medido | 58.1% | Table 3.1 (L2025) |
| s1-32B (pesos y datos abiertos, sin budget forcing) | 0% [0, 0] (n=4) | 59.6% | Table 3.1 (L2027) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Tabla 3.1: nº de ejemplos del ajuste de razonamiento (# ex., en miles)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| s1-32B: ejemplos de la selección s1K | 0.04K | 1K | Table 3.1 (L2027): '1K' |
| Bespoke-32B | no medido | 17K | Table 3.1 (L2025): '17K' |
| Sky-T1 | no medido | 17K | Table 3.1 (L2023): '17K' |
| r1-distill | no medido | 800K | Table 3.1 (L2018–L2019): '800K' |
| r1 | no medido | 800K | Table 3.1 (L2017): '≫800K', a lower bound |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Notas

- Solo se miden las filas s1-32B (modelo ajustado con la selección s1K, ajuste «no-forcing») y Qwen2.5-32B-Instruct (el modelo base, evaluado igual). Las demás filas proceden de los informes respectivos (pie de la tabla, L1999–L2000) y no se miden.
- La memoria da otras cifras de s1-32B en la Tabla B.11 (fila s1K) y en la Fig. 4.4 (DECISIONS D-S1-10); aquí la referencia es la Tabla 3.1. Las curvas con budget forcing están en la Fig. 4.4.
- # ex. de o1-preview, o1-mini, o1, Qwen2.5-32B-Instruct y QwQ-32B: «N.A.» en la memoria (L2008–L2016). El pie dice que también se evalúa Gemini, pero la tabla no tiene esa fila.
- Benchmarks evaluados en esta ejecución: AIME 2024, GPQA Diamond; el resto figura como «no medido».
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 19.0
- date: 2026-11-27 07:30 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="tab3_2-smoke"></a>

### Tabla 3.2: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición

Fuente: Tabla 3.2 (L2386), §3.5.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Tabla 3.2, escala 200B (medido: sbp-200b, smoke)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 5.74 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| OpenWebText2 ↓: Δ SBP | no medido | -0.53 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| OpenWebText2 ↓: Δ oráculo | no medido | -1.02 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: línea base | no medido | 6.87 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: Δ SBP | no medido | -0.85 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| LAMBADA ↓: Δ oráculo | no medido | -1.86 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: línea base | no medido | 3.83 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.36 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.51 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 35.32% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 1.28pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 2.82pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: línea base | no medido | 68.94% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 2.65pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 4.29pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: línea base | no medido | 90.5% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: Δ SBP | no medido | 1pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 2.4pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: línea base | no medido | 60.14% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 1.9pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 5.53pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: línea base | no medido | 22.51% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 3.36pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 7.37pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: línea base | no medido | 8.56% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: Δ SBP | no medido | 3.74pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 10.83pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: línea base | no medido | 47.66% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: Δ SBP | no medido | 2.32pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Average QA accuracy ↑: Δ oráculo | no medido | 5.54pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 200B-scale |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 42% | §3.5.1 text: 'SBP captures 2.32/5.54 =42%' (L2412) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Tabla 3.2, escala 1T (3B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 4.51 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| OpenWebText2 ↓: Δ SBP | no medido | -0.02 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| OpenWebText2 ↓: Δ oráculo | no medido | -0.12 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: línea base | no medido | 4.33 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: Δ SBP | no medido | -0.03 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| LAMBADA ↓: Δ oráculo | no medido | -0.22 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: línea base | no medido | 3.17 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.05 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 42.66% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 1.62pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 3.84pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: línea base | no medido | 75.63% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 0.42pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 2.11pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: línea base | no medido | 93.2% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: Δ SBP | no medido | 0.8pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 0.5pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: línea base | no medido | 65.19% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 1.42pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 2.92pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: línea base | no medido | 36.07% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 0.25pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 0.59pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: línea base | no medido | 19.34% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: Δ SBP | no medido | 0.54pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 0.44pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: línea base | no medido | 55.35% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: Δ SBP | no medido | 0.84pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Average QA accuracy ↑: Δ oráculo | no medido | 1.73pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (3B) |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 48% | §3.5.1 text: '0.84/1.73 =48%' (L2452) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Tabla 3.2, escala 1T (6B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓: línea base | no medido | 4.25 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| OpenWebText2 ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| OpenWebText2 ↓: Δ oráculo | no medido | -0.21 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: línea base | no medido | 3.63 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: Δ SBP | no medido | -0.06 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| LAMBADA ↓: Δ oráculo | no medido | -0.25 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: línea base | no medido | 3.08 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: Δ SBP | no medido | -0.08 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Five-shot MMLU ↓: Δ oráculo | no medido | -0.13 | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: línea base | no medido | 47.44% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: Δ SBP | no medido | 0.77pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Challenge (0-shot) ↑: Δ oráculo | no medido | 0.17pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: línea base | no medido | 78.7% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: Δ SBP | no medido | 0.51pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| ARC-Easy (0-shot) ↑: Δ oráculo | no medido | 0.85pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: línea base | no medido | 92.9% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: Δ SBP | no medido | 1.9pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| SciQ (0-shot) ↑: Δ oráculo | no medido | 1.8pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: línea base | no medido | 70.17% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: Δ SBP | no medido | 0.47pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Winogrande (0-shot) ↑: Δ oráculo | no medido | 2.36pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: línea base | no medido | 40.64% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: Δ SBP | no medido | 0.49pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| TriviaQA (1-shot) ↑: Δ oráculo | no medido | 3.19pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: línea base | no medido | 19.88% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: Δ SBP | no medido | 3.79pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| WebQS (1-shot) ↑: Δ oráculo | no medido | 5.22pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: línea base | no medido | 58.29% | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: Δ SBP | no medido | 1.32pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Average QA accuracy ↑: Δ oráculo | no medido | 2.26pp | Table 3.2 (L2386-2406; rendered PDF p.42, idx 58), 1T-scale (6B) |
| Media QA: % del Δ del oráculo que capta SBP | no medido | 58% | §3.5.1 text: '1.32/2.26 = 58%' (L2454) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Sustitutos medidos en sbp-200b (smoke); sin referencia

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| heldout del pool (perplejidad por token) ↓: línea base | 68.18 | — | — |
| heldout del pool (perplejidad por token) ↓: Δ SBP | -2.169 | — | — |
| heldout del pool (perplejidad por token) ↓: Δ oráculo | -1.137 | — | — |
| heldout del pool (perplejidad por token) ↓: % del Δ del oráculo que capta SBP | 190.8% | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: línea base | 4537 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: Δ SBP | 5350 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: Δ oráculo | 5418 | — | — |
| MMLU sintético 5-shot (perplejidad) ↓: % del Δ del oráculo que capta SBP | 98.75% | — | — |
| opción múltiple sintética (exactitud, %) ↑: línea base | 25% | — | — |
| opción múltiple sintética (exactitud, %) ↑: Δ SBP | 6.25pp | — | — |
| opción múltiple sintética (exactitud, %) ↑: Δ oráculo | 6.25pp | — | — |
| opción múltiple sintética (exactitud, %) ↑: % del Δ del oráculo que capta SBP | 100% | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Notas

- La normalización de las perplejidades de la memoria es desconocida (DECISIONS D-SBP-7): compara los Δ y el % captado, no los valores absolutos.
- El % captado de la memoria es el del texto (2,32/5,54 = 42 %, L2412; 0,84/1,73 = 48 %, L2452; 1,32/2,26 = 58 %, L2454); el pie de la tabla dice «roughly 43 %» (D-SBP-11).
- Sin ejecución en este plan para: escala 1T (3B), escala 1T (6B); se muestran solo los valores de la memoria.
- Fuera de `paper` no hay OpenWebText2, LAMBADA ni MMLU locales y la QA es sintética (smoke) o lm-eval sobre un modelo pequeño (dev); la memoria advierte que SBP «cannot be scaled down» (§3.7.1).

#### Ejecución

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

<a id="tab3_3-smoke"></a>

### Tabla 3.3: Calidad de los documentos sintetizados a escala 200B y 1T

Fuente: Tabla 3.3 (L2564), §3.5.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Tabla 3.3: calidad de los documentos sintetizados (todas las métricas, menor es mejor)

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

#### Notas

- Repetition, Pair-irrelevance y Pair-copying usan prompts de juez diseñados (la memoria no los publica, D-SBP-3); Non-factual usa el prompt literal de B.2.2. Intervalos: bootstrap al 95 % sobre los ítems.
- Duplicate@1M = fracción de documentos con un casi-duplicado de Jaccard ≥ 0,6 por MinHash (D-SBP-6); la memoria lo define como «fraction of unique documents» pero lo trata como menor-es-mejor.
- Datos reales: muestra de D_pretrain de sbp-200b; Pair-irrelevance y Pair-copying son «n.a.» para datos reales en la memoria.
- Smoke: jueces MockLLM (reglas sobre solapamiento de palabras); los valores no miden calidad.

#### Ejecución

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

<a id="fig4_3-smoke"></a>

### Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5

Fuente: Fig. 4.3 (L3062), §4.3.1–4.3.2 (L3068–3093).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5](smoke/fig4_3.png)

#### Best-of-N por ideador (Fig. 4.3)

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

##### toy (sin equivalente en la memoria): autoejecución, best-of-N

Medido:

| Serie | ideador | exactitud (toy) |
|---|---|---|
| media (medido) | 0 | 0.3896 |
| mejor (medido) | 0 | 0.455 |

##### (a) Autoejecución (GRPO): solo memoria

Referencia (memoria):

| Serie | ideador | exactitud (MATH) | Fuente |
|---|---|---|---|
| media | 0 | 0.44 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| media | 1 | 0.453 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| media | 2 | 0.432 | Fig. 4.3 (p.57; vector-extracted), accuracy (aproximado) |
| mejor | 0 | 0.514 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |
| mejor | 1 | 0.604 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |
| mejor | 2 | 0.486 | Fig. 4.3 (p.57; vector-extracted), accuracy (2 de 3 aproximados) |

##### (b) Autoejecución (nanoGPT): solo memoria

Referencia (memoria):

| Serie | ideador | pérdida de validación | Fuente |
|---|---|---|---|
| media | 0 | 3.528 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| media | 1 | 3.323 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| media | 2 | 3.354 | Fig. 4.3 (p.57; vector-extracted), val loss (aproximado) |
| mejor | 0 | 3.237 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |
| mejor | 1 | 3.25 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |
| mejor | 2 | 3.24 | Fig. 4.3 (p.57; vector-extracted), val loss (2 de 3 aproximados) |

##### (c) Ejecución con GPT-5 (GRPO): solo memoria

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

##### (d) Ejecución con GPT-5 (nanoGPT): solo memoria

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

#### Notas

- La memoria muestrea y ejecuta N = 50 ideas por modelo (§4.3.1, L3071); la media y el mejor se toman sobre las ideas ejecutadas con éxito y la tasa de finalización cuenta las ideas con resultado válido (L3072–3076, D-RES-12). En nanoGPT se representa la pérdida (menor es mejor), como en la figura.
- Valores de la memoria: leídos de la geometría vectorial de la Fig. 4.3 (aproximados). El texto da además 60,4 % (Sonnet, GRPO) y 3,237 (Opus, nanoGPT) (L3078–3080), las tasas de Sonnet 84 % frente a 42 % con GPT-5 en GRPO y 90 % frente a 78 % en nanoGPT (L3084–3087), y 50,2 % y 3,238 de Qwen3-235B (L3090–3091), que coinciden con los leídos. Líneas base del pie: 0,480 y 3,255 (L3063–3064).
- El entorno `toy` no tiene equivalente en la memoria: sus barras no se comparan con las de GRPO o nanoGPT, que aparecen en paneles propios marcados «solo memoria».

#### Ejecución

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

<a id="fig4_4-smoke"></a>

### Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing

Fuente: Fig. 4.4 (L3124), §4.4.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing](smoke/fig4_4.png)

##### Resolución de problemas matemáticos (MATH500)

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 499 | 64 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 983 | 80 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1814 | 85.6 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2868 | 90.6 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3199 | 93.2 | Fig. 4.4 (L3124, p. 59), panel MATH 500; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

##### Matemáticas de competición (AIME24)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 404 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 500 | 0 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1000 | 13.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2000 | 30 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3933 | 43.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 5299 | 50 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 6657 | 53.3 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 7319 | 56.7 | Fig. 4.4 (L3124, p. 59), panel AIME 2024; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

##### Ciencia de nivel doctoral (GPQA Diamond)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 4 | 0 |
| s1 + budget forcing | 100 | 0 |
| s1 + budget forcing | 403 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 500 | 37.9 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 985 | 49.5 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 1742 | 51 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3231 | 57.6 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 4649 | 59.6 | Fig. 4.4 (L3124, p. 59), panel GPQA Diamond; leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

#### Notas

- MATH 500: no evaluado en esta ejecución (eval.benchmarks).
- AIME 2024, puntos medidos: wait-2 («Wait» ×2) → 404 tok, 0,0 %.
- GPQA Diamond, puntos medidos: max-16 (tope de 16 tok) → 4 tok, 0,0 %; no-forcing (sin forzar) → 100 tok, 0,0 %; wait-2 («Wait» ×2) → 403 tok, 0,0 %.
- Cada punto medido es un ajuste de budget forcing del modelo s1K (topes máximos de pensamiento, sin forzar y supresiones del fin del pensamiento con «Wait»); barras: IC 95 % por bootstrap.
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 7.9
- date: 2026-11-27 07:30 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig4_5-smoke"></a>

### Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)

Fuente: Fig. 4.5 (L3172), §4.4.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)](smoke/fig4_5.png)

##### (a) Escalado secuencial con budget forcing (AIME24)

Medido:

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 404 | 0 |

Referencia (memoria):

| Serie | Tiempo de pensamiento medio (tokens) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B | 1000 | 13.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 2000 | 30 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 3933 | 43.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 5300 | 50 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 6656 | 53.3 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 7320 | 56.7 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B | 8458 | 56.7 | Fig. 4.5a (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

##### (b) Escalado paralelo con voto mayoritario (GPQA Diamond)

Medido:

| Serie | Tokens de salida (suma sobre todas las preguntas) | Exactitud (%) |
|---|---|---|
| s1 + budget forcing | 16 | 0 |
| s1 + budget forcing | 400 | 0 |
| s1 + budget forcing | 1612 | 0 |
| modelo base + voto mayoritario | 256 | 0 |
| modelo base + voto mayoritario | 512 | 0 |

Referencia (memoria):

| Serie | Tokens de salida (suma sobre todas las preguntas) | Exactitud (%) | Fuente |
|---|---|---|---|
| s1-32B + budget forcing | 3.45e+05 | 51 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B + budget forcing | 6.4e+05 | 57.6 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| s1-32B + budget forcing | 9.21e+05 | 59.6 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 1.27e+05 | 45.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 5.1e+05 | 48.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 1.02e+06 | 50.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 2.04e+06 | 50 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 4.08e+06 | 51.5 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |
| Qwen2.5-32B-Instruct, voto | 8.15e+06 | 51 | Fig. 4.5b (L3172, p. 60); leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada |

#### Notas

- AIME 2024, puntos medidos: wait-2 («Wait» ×2) → 404 tok, 0,0 %.
- GPQA Diamond, voto mayoritario medido: k = 2 → 256 tok, 0,0 %; k = 4 → 512 tok, 0,0 %.
- GPQA Diamond, puntos medidos: max-16 (tope de 16 tok) → 16 tok en total, 0,0 %; no-forcing (sin forzar) → 400 tok en total, 0,0 %; wait-2 («Wait» ×2) → 1.612 tok en total, 0,0 %.
- (a) Los tres puntos más a la derecha de la memoria suprimen el fin del pensamiento 2, 4 y 6 veces añadiendo «Wait» (L3173–L3174); aquí son los ajustes wait-N. El texto dice que budget forcing lleva AIME24 del 50 % al 57 % (L3196–L3197) y que se aplana a las seis supresiones (L3186–L3187).
- (b) x de budget forcing = tokens de pensamiento medios × nº de preguntas, como en la memoria (sus tres puntos son los de la Fig. 4.4 × 198); x del voto mayoritario = tokens de salida de las k muestras sumados sobre las preguntas. El voto se hace con el modelo base a temperatura 1 (DECISIONS D-S1-8).
- (b) Según el pie (L3175–L3176) los seis puntos de voto de la memoria son k = 2, 4, …, 64, aunque su espaciado en x es 1:4:8:16:32:64 (docs/verification/s1.md).
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- steps_seconds: 14.0
- date: 2026-11-27 07:31 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="fig4_6-smoke"></a>

### Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución

Fuente: Fig. 4.6 (L3242), §4.5.1–4.5.2 (L3297–3357) y Algoritmo 1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución](smoke/fig4_6.png)

#### Mejor idea de toda la búsqueda (§4.5.2)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · MockLLM: mejor exactitud (toy) (época 3) | 0.986 | — | — |
| GRPO · Claude-4.5-Sonnet: mejor exactitud | no medido | 69.4% | §4.5.2: Sonnet reaches 69.4% at epoch 2 (L3350-3351) |
| nanoGPT · Claude-4.5-Opus: mínima pérdida de validación | no medido | 3.141 | §4.5.2: Opus reaches 3.1407 at epoch 9 (L3352-3353) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### máxima exactitud por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | exactitud (toy) |
|---|---|---|
| MockLLM | 0 | 0.446 |
| MockLLM | 1 | 0.515 |
| MockLLM | 2 | 0.779 |
| MockLLM | 3 | 0.986 |

##### máxima recompensa (1/pérdida) por época (nanoGPT): solo memoria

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

##### máxima exactitud por época (GRPO): solo memoria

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

#### Notas

- MockLLM (toy (sin equivalente en la memoria), 24 ideas en 4 épocas): mejor acumulado por época = 0,446; 0,515; 0,779; 0,986; tasa de finalización por época = 83,33; 83,33; 100; 83,33 %.
- La Fig. 4.6 representa el máximo dentro de cada época, que no es monótono (D-RES-12); el mejor acumulado va en estas notas. En nanoGPT, value = 1/pérdida (L2959–2962, D-RES-2).
- Curvas de la memoria leídas de la geometría vectorial de la figura (aproximadas; ±0,002 en exactitud). El texto da 69,4 % de Claude-4.5-Sonnet en la época 2 (GRPO, L3349–3351) y 3,1407 de Claude-4.5-Opus en la época 9 (nanoGPT, L3352–3353).
- El entorno `toy` no tiene equivalente en la memoria: su curva va en un panel propio; los paneles «solo memoria» muestran las búsquedas de la memoria en nanoGPT y GRPO.

#### Ejecución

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

<a id="fig4_7-smoke"></a>

### Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo

Fuente: Fig. 4.7 (L3398), §4.5.3 (L3373–3407).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo](smoke/fig4_7.png)

#### Mejor value con el mismo presupuesto de ideas (Fig. 4.7)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · N = 6 (época 0): best-of-N | 0.411 | — | — |
| toy (sin equivalente en la memoria) · N = 6 (época 0): búsqueda, mejor acumulado | 0.446 | — | — |
| toy (sin equivalente en la memoria) · N = 12 (época 1): best-of-N | 0.456 | — | — |
| toy (sin equivalente en la memoria) · N = 12 (época 1): búsqueda, mejor acumulado | 0.515 | — | — |
| toy (sin equivalente en la memoria) · N = 18 (época 2): best-of-N | 0.467 | — | — |
| toy (sin equivalente en la memoria) · N = 18 (época 2): búsqueda, mejor acumulado | 0.779 | — | — |
| nanoGPT · GPT-5 · N = 80 (época 0): best-of-N | no medido | 0.3089 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 80 (época 0): búsqueda | no medido | 0.3087 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 160 (época 1): best-of-N | no medido | 0.3089 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 160 (época 1): búsqueda | no medido | 0.3117 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 240 (época 2): best-of-N | no medido | 0.3091 | Fig. 4.7 (p.64; vector-extracted) |
| nanoGPT · GPT-5 · N = 240 (época 2): búsqueda | no medido | 0.3128 | Fig. 4.7 (p.64; vector-extracted) |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Best-of-N frente a búsqueda (toy (sin equivalente en la memoria))

Medido:

| Serie | época t (presupuesto N = 6·(t + 1)) | exactitud (toy) |
|---|---|---|
| best-of-N (MockLLM) | 0 | 0.411 |
| best-of-N (MockLLM) | 1 | 0.456 |
| best-of-N (MockLLM) | 2 | 0.467 |
| búsqueda: mejor acumulado (MockLLM) | 0 | 0.446 |
| búsqueda: mejor acumulado (MockLLM) | 1 | 0.515 |
| búsqueda: mejor acumulado (MockLLM) | 2 | 0.779 |
| búsqueda: máximo de la época (MockLLM) | 0 | 0.446 |
| búsqueda: máximo de la época (MockLLM) | 1 | 0.515 |
| búsqueda: máximo de la época (MockLLM) | 2 | 0.779 |

##### Best-of-N frente a búsqueda (nanoGPT): solo memoria

Referencia (memoria):

| Serie | época t (N = 80·(t + 1)) | recompensa (1/pérdida) | Fuente |
|---|---|---|---|
| Best-of-N, GPT-5 | 0 | 0.3089 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Best-of-N, GPT-5 | 1 | 0.3089 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Best-of-N, GPT-5 | 2 | 0.3091 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 0 | 0.3087 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 1 | 0.3117 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |
| Búsqueda, GPT-5 | 2 | 0.3128 | Fig. 4.7 (p.64; vector-extracted) (aproximado) |

#### Notas

- Mismo presupuesto de muestreo (§4.5.3, L3375–3381): la época t de la búsqueda ha muestreado 6·(t + 1) ideas, y best-of-N usa las primeras N de un único pool (DECISIONS D-RES-18).
- La memoria compara las 3 primeras épocas de la búsqueda con GPT-5 (lote 80) con best-of-N para N ∈ {80, 160, 240}. Sus valores de «búsqueda» coinciden con el máximo por época de la Fig. 4.6, que en esas épocas es también el mejor acumulado; aquí se dibujan las dos curvas medidas.
- Valores de la memoria leídos de la geometría vectorial de la Fig. 4.7 (aproximados).
- Aquí las dos curvas medidas de la búsqueda coinciden: cada época mejora a las anteriores.
- El entorno `toy` no tiene equivalente en la memoria; la curva de la memoria (nanoGPT, GPT-5) va en un panel aparte.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher best-of-n -c configs/researcher/toy_smoke.yaml --set best_of_n.budgets=[6,12,18]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="tab4_1-smoke"></a>

### Tabla 4.1: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano

Fuente: Tabla 4.1 (L2886), §4.1 (L2873–2877) y §4.5.2 (L3343–3372).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Resultados principales (Tabla 4.1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria): línea base β (`researcher baseline`) | 0.351 | — | — |
| toy (sin equivalente en la memoria): búsqueda guiada por ejecución, mejor exactitud | 0.986 | — | — |
| GRPO: línea base, exactitud en MATH (`researcher baseline`) | no medido | 48% | Table 4.1 (L2886-2896, p.54) |
| GRPO: búsqueda guiada por ejecución, mejor exactitud | no medido | 69.4% | Table 4.1 (L2886-2896, p.54) |
| GRPO: mejor experto humano (CS336) | no medido | 68.8% | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: línea base, minutos hasta 3,28 en 8×H100 | no medido | 35.9min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: búsqueda guiada por ejecución, minutos hasta 3,28 en 8×H100 | no medido | 19.7min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: mejor experto humano (modded-nanogpt, dic. 2025) | no medido | 2.1min | Table 4.1 (L2886-2896, p.54) |
| nanoGPT: búsqueda, mínima pérdida de validación con 25 min (la métrica que optimiza la búsqueda) | no medido | 3.141 | §4.5.2: Opus reaches 3.1407 at epoch 9 (L3352-3353) |
| nanoGPT: línea base, pérdida de validación con 25 min (`researcher baseline`) | no medido | 3.255 | Fig. 4.3 caption (L3063-3064), 25-min budget |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

#### Notas

- Mejor idea en toy (sin equivalente en la memoria): MockLLM, época 3, value = 0,986.
- Lo que mide nuestra métrica de nanoGPT: value = 1/pérdida de validación tras 25 minutos fijos de entrenamiento (L2959–2964, D-RES-2), calculada por el evaluador protegido token a token con hiperparámetros congelados (L2970–2978, D-RES-8 y D-RES-24). La Tabla 4.1 da otra cosa: los minutos de entrenamiento hasta llegar a 3,28 en 8×H100, medidos solo para la mejor solución (L2967–2969, L3354–3357). Por eso la fila «mínima pérdida con 25 min» se compara con el 3,1407 del texto, no con los 19,7 min.
- Los minutos se miden aparte, en 8×H100, con `csia researcher time-to-target --of best|baseline`, que ejecuta `envs/nanogpt/protected/time_to_target.sh` en dos sandboxes (N-7, D-RES-26) y escribe `time_to_target_{search,baseline}.json` en el directorio de la búsqueda de nanoGPT.
- [REVISAR] β = 3,255 se midió en un hardware que la memoria no indica; en 8×H100 el calendario de 24.576 pasos necesita ~35,9 min, así que el tope de 25 min lo trunca y la pérdida de la línea base a 25 min será peor (N-9). El evaluador ejecuta el código del candidato; el riesgo residual está en N-5.
- [REVISAR] GRPO: el value es el máximo, sobre ≤ 5 checkpoints, de la exactitud en MATH test (G-1, D-RES-7), muestreada con T = 1,0 (G-4), con presupuesto de 2 h (D-RES-6, G-9) y dos opciones de `run_job.sh` que la memoria no muestra (G-7). La línea base 0,480 es la de la memoria: la búsqueda la usa como β; `csia researcher baseline` la vuelve a medir en tu hardware.
- El entorno `toy` no tiene equivalente en la memoria: sus filas no se comparan con ninguna referencia; las filas de GRPO y nanoGPT quedan «no medido» a esta escala.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher baseline --env toy -c configs/researcher/toy_smoke.yaml`
- date: 2026-11-27 07:39 UTC
- git_commit: 119edcf6c7db+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="tab4_2-smoke"></a>

### Tabla 4.2: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda

Fuente: Tabla 4.2 (L3322), §4.5.4 (L3409–3418).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Ideas de hiperparámetros frente a algorítmicas en toda la búsqueda (Tabla 4.2)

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

#### Notas

- MockLLM (toy (sin equivalente en la memoria)): 24 ideas de la búsqueda; 19 de hiperparámetros, 5 algorítmicas, 0 sin clasificar. Media y mejor sobre las ejecutadas con éxito, en exactitud (toy).
- La memoria clasifica todas las ideas de la búsqueda (N = 500 en GRPO y 800 en nanoGPT, L3324) con un juez LLM que no identifica (L3412–3415); el prompt `classify_v1` y el modelo juez son nuestros (D-RES-21, D-RES-13). Solo cuentan las ideas de `search`; las de best-of-N que `analyze` también clasifica se excluyen.
- En la escala smoke el juez es `MockLLM`, que llama «hiperparámetro» a toda idea que solo cambia opciones del lanzador (`researcher/mock.py`): la proporción mide el catálogo del mock, no a un modelo.

#### Ejecución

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

<a id="figA_1-smoke"></a>

### Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph

Fuente: Fig. A.1 (L3969), Ap. A.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph](smoke/figA_1.png)

#### Resumen de los corpus Raw y EntiGraph

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| artículos | 6 | 265 | §2.3 (L1316), Fig. A.1 (L3969) |
| tokens por artículo (media) | 228.2 tokens | 5000 tokens | §2.3 (L1317) |
| tokens del corpus Raw | 0.001369M tokens | 1.3M tokens | §2.4 (L1343) |
| tokens del corpus EntiGraph | 0.01901M tokens | 455M tokens | §2.4 (L1343) |
| entidades por artículo (media) | 6 | — | — |
| artículos sin síntesis (fallos) | 0 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### (a) Tokens del artículo

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 0.2282 | 0.216 | 0.24 |

##### (b) Entidades extraídas

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 6 | 6 | 6 |

##### (c) Tokens de EntiGraph por libro

| Serie | n | media | mín. | máx. |
|---|---|---|---|---|
| artículos | 6 | 3.167 | 3.029 | 3.285 |

#### Notas

- Tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), no del tokenizador de Llama; la memoria no da los valores de los histogramas.
- Plan smoke: 6 artículos de prueba con `max_entities: 6`: los histogramas son triviales.

#### Ejecución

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

<a id="figA_2-smoke"></a>

### Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT

Fuente: Fig. A.2 (L4060), Ap. A.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT](smoke/figA_2.png)

#### Mayor punto de cada rejilla

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| EntiGraph CPT (0,012 M tokens) | 0% [0, 0] (n=12) | 56.22% | Fig. 2.2, §2.4.2 (L1409) |
| Rephrase CPT (0,002 M tokens) | 0% [0, 0] (n=12) | — | — |
| QA SFT (0,0015 M tokens) | 0% [0, 0] (n=12) | — | — |

- La referencia de EntiGraph CPT es la de 455M tokens (L1409).

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### EntiGraph CPT, Rephrase CPT y QA SFT

Medido:

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) |
|---|---|---|
| EntiGraph CPT | 0.001 | 0 |
| EntiGraph CPT | 0.002 | 0 |
| EntiGraph CPT | 0.003 | 0 |
| EntiGraph CPT | 0.0045 | 0 |
| EntiGraph CPT | 0.006 | 0 |
| EntiGraph CPT | 0.009 | 0 |
| EntiGraph CPT | 0.012 | 0 |
| Rephrase CPT | 0.0005 | 0 |
| Rephrase CPT | 0.001 | 0 |
| Rephrase CPT | 0.002 | 0 |
| QA SFT | 0.0005 | 0 |
| QA SFT | 0.001 | 0 |
| QA SFT | 0.0015 | 0 |

Referencia (memoria):

| Serie | Tokens sintéticos (millones) | Precisión en QuALITY QA (%) | Fuente |
|---|---|---|---|
| EntiGraph CPT, 455M (56,22 %) | 455 | 56.22 | Fig. 2.2, §2.4.2 (L1409) |

#### Notas

- EntiGraph CPT: tasa de muestras sin respuesta válida 1 (7 modelos).
- Rephrase CPT: tasa de muestras sin respuesta válida 1 (3 modelos).
- QA SFT: tasa de muestras sin respuesta válida 1 (3 modelos).
- Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), en millones.
- La memoria no da cifras de las curvas de Rephrase CPT y QA SFT; generar los 28M tokens de QA SFT costó más de $5K (L4070–4073).

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph scale -c configs/entigraph/qa_sft_smoke.yaml --set scale.grid_tokens=[500,1000,1500] --set eval.models=[cpt]`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="figA_3-smoke"></a>

### Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)

Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)](smoke/figA_3.png)

#### Meseta de Acc(M_t)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| meseta, BFS sobre M0 (último paso: 2,000) | 0.3281 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre M0 | 0.8556 | — | — |
| meseta, BFS sobre current (último paso: 2,000) | 0.2157 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre current | 0.8556 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Acc(M_t), V = 100, p = 0,03

Medido:

| Serie | t (pasos) | Acc(M_t) |
|---|---|---|
| simulado, BFS sobre M0 | 2 | 0.02949 |
| simulado, BFS sobre M0 | 6 | 0.03066 |
| simulado, BFS sobre M0 | 14 | 0.03275 |
| simulado, BFS sobre M0 | 30 | 0.03688 |
| simulado, BFS sobre M0 | 62 | 0.04551 |
| simulado, BFS sobre M0 | 125 | 0.06053 |
| simulado, BFS sobre M0 | 250 | 0.08785 |
| simulado, BFS sobre M0 | 501 | 0.1377 |
| simulado, BFS sobre M0 | 1001 | 0.2155 |
| simulado, BFS sobre M0 | 2000 | 0.3281 |
| simulado, BFS sobre current | 2 | 0.02949 |
| simulado, BFS sobre current | 6 | 0.03062 |
| simulado, BFS sobre current | 14 | 0.03258 |
| simulado, BFS sobre current | 30 | 0.03632 |
| simulado, BFS sobre current | 62 | 0.04354 |
| simulado, BFS sobre current | 125 | 0.05461 |
| simulado, BFS sobre current | 250 | 0.07222 |
| simulado, BFS sobre current | 501 | 0.1009 |
| simulado, BFS sobre current | 1001 | 0.145 |
| simulado, BFS sobre current | 2000 | 0.2157 |

Referencia (memoria):

| Serie | t (pasos) | Acc(M_t) | Fuente |
|---|---|---|---|
| Fig. A.3 | 100 | 0.05 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 500 | 0.105 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1000 | 0.152 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2000 | 0.224 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |

#### Notas

- La meseta depende del grafo M₀ sorteado (semilla 0); la figura publicada no da su semilla.
- Puntos de referencia: Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada); no son texto de la memoria.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph theory toy --steps 2000 --bfs-graph M0 --out artifacts/reproduce/smoke/figA_3/toy_M0.json`
  - `csia entigraph theory toy --steps 2000 --bfs-graph current --out artifacts/reproduce/smoke/figA_3/toy_current.json`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="figB_2-smoke"></a>

### Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo

Fuente: Fig. B.2 (L4964), Ap. B.1.1.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo](smoke/figB_2.png)

##### (a) Histograma de similitud de los candidatos top-k

Medido:

| Serie | Similitud (intervalos de 0,05) | Fracción de pares |
|---|---|---|
| candidatos top-k | 0.025 | 0 |
| candidatos top-k | 0.075 | 0.001852 |
| candidatos top-k | 0.125 | 0.02099 |
| candidatos top-k | 0.175 | 0.1654 |
| candidatos top-k | 0.225 | 0.2858 |
| candidatos top-k | 0.275 | 0.1198 |
| candidatos top-k | 0.325 | 0.02346 |
| candidatos top-k | 0.375 | 0.002469 |
| candidatos top-k | 0.425 | 0 |
| candidatos top-k | 0.475 | 0 |
| candidatos top-k | 0.525 | 0.002469 |
| candidatos top-k | 0.575 | 0.007407 |
| candidatos top-k | 0.625 | 0.03086 |
| candidatos top-k | 0.675 | 0.08889 |
| candidatos top-k | 0.725 | 0.116 |
| candidatos top-k | 0.775 | 0.09753 |
| candidatos top-k | 0.825 | 0.03333 |
| candidatos top-k | 0.875 | 0.003704 |
| candidatos top-k | 0.925 | 0 |
| candidatos top-k | 0.975 | 0 |

Referencia (memoria):

| Serie | Similitud (intervalos de 0,05) | Fracción de pares | Fuente |
|---|---|---|---|
| 100K pares submuestreados | 0.325 | 0.0006 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.375 | 0.0041 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.425 | 0.0181 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.475 | 0.0559 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.525 | 0.1264 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.575 | 0.201 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.625 | 0.231 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.675 | 0.189 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.725 | 0.1107 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.775 | 0.046 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.825 | 0.014 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.875 | 0.0027 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.925 | 0.0004 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| 100K pares submuestreados | 0.975 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

##### (b) Pair-copying por intervalo de similitud

Medido:

| Serie | Similitud | Pair-copying (fracción) |
|---|---|---|
| juez Pair-copying | 0.325 | 0 |
| juez Pair-copying | 0.375 | 0 |
| juez Pair-copying | 0.525 | 0 |
| juez Pair-copying | 0.575 | 0 |
| juez Pair-copying | 0.625 | 0 |
| juez Pair-copying | 0.675 | 0 |
| juez Pair-copying | 0.725 | 0 |
| juez Pair-copying | 0.775 | 0 |
| juez Pair-copying | 0.825 | 0 |
| juez Pair-copying | 0.875 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.775 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.825 | 0 |
| eliminados por shingles de 13 tokens (solo pares > α) | 0.875 | 0 |

Referencia (memoria):

| Serie | Similitud | Pair-copying (fracción) | Fuente |
|---|---|---|---|
| Pair-copying | 0.3 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.35 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.4 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.45 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.5 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.55 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.6 | 0 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.65 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.7 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.75 | 0.006 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.8 | 0.02 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.85 | 0.04 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.9 | 0.045 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.91 | 0.069 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.92 | 0.08 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.93 | 0.133 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.94 | 0.243 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.95 | 0.452 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.96 | 0.551 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.97 | 0.699 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.98 | 0.856 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 0.99 | 0.792 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-copying | 1 | 0.933 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

##### (c) Pair-irrelevance por intervalo de similitud

Medido:

| Serie | Similitud | Pair-irrelevance (fracción) |
|---|---|---|
| juez Pair-irrelevance | 0.325 | 0 |
| juez Pair-irrelevance | 0.375 | 0 |
| juez Pair-irrelevance | 0.525 | 0 |
| juez Pair-irrelevance | 0.575 | 0 |
| juez Pair-irrelevance | 0.625 | 0 |
| juez Pair-irrelevance | 0.675 | 0 |
| juez Pair-irrelevance | 0.725 | 0 |
| juez Pair-irrelevance | 0.775 | 0 |
| juez Pair-irrelevance | 0.825 | 0 |
| juez Pair-irrelevance | 0.875 | 0 |

Referencia (memoria):

| Serie | Similitud | Pair-irrelevance (fracción) | Fuente |
|---|---|---|---|
| Pair-irrelevance | 0.3 | 0.784 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.35 | 0.76 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.4 | 0.697 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.45 | 0.607 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.5 | 0.48 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.55 | 0.43 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.6 | 0.38 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.65 | 0.29 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.7 | 0.221 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.75 | 0.177 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.8 | 0.138 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.85 | 0.142 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.9 | 0.026 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 0.95 | 0.119 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |
| Pair-irrelevance | 1 | 0.001 | Fig. B.2 (L4964), geometría vectorial del PDF (aproximada) |

#### Notas

- Emparejado (Ap. B.1.1): 1.620 candidatos top-20 → 218 con similitud > α = 0,75 → 0 casi-duplicados eliminados → 218 pares en D_ST (embedder hash-bow:d256:s0).
- (a) La memoria dibuja un histograma de 100K pares submuestreados (las barras suman ≈118K); aquí se usan los recuentos exactos de todos los candidatos (D-SBP-17), ambos como fracción por intervalo de 0,05.
- (b, c) La memoria rotula los ejes con «(%)», pero los valores son fracciones; el pie de (c) dice «relevance rate» y el eje Pair-irrelevance, que es lo que se dibuja (verification/sbp.md).
- Juez: mock/mock-judge; 48 pares muestreados, hasta 5 por intervalo (la memoria usa 1K); n por intervalo: 0,30: 5, 0,35: 4, 0,50: 4, 0,55: 5, 0,60: 5, 0,65: 5, 0,70: 5, 0,75: 5, 0,80: 5, 0,85: 5.
- Smoke: HashEmbedder y jueces MockLLM (reglas sobre solapamiento de palabras); valida la cadena.

#### Ejecución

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

<a id="figB_3-smoke"></a>

### Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B

Fuente: Fig. B.3 (L5061), Ap. B.1.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B](smoke/figB_3.png)

#### Fig. B.3: valores por cantidad de tokens sintéticos (escala 200B)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓, 0B (0 %) | no medido | 5.74 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| OpenWebText2 ↓, 25B (12,5 %) | no medido | 5.42 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| OpenWebText2 ↓, 50B (25 %) | no medido | 5.3 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| OpenWebText2 ↓, 75B (37,5 %) | no medido | 5.21 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| OpenWebText2 ↓, 100B (50 %) | no medido | 5.14 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| OpenWebText2 ↓, oráculo | no medido | 4.72 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| LAMBADA ↓, 0B (0 %) | no medido | 6.87 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| LAMBADA ↓, 25B (12,5 %) | no medido | 6.53 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| LAMBADA ↓, 50B (25 %) | no medido | 6.16 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| LAMBADA ↓, 75B (37,5 %) | no medido | 6.02 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| LAMBADA ↓, 100B (50 %) | no medido | 5.95 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| LAMBADA ↓, oráculo | no medido | 5.01 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Five-shot MMLU ↓, 0B (0 %) | no medido | 3.83 | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| Five-shot MMLU ↓, 25B (12,5 %) | no medido | 3.62 | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| Five-shot MMLU ↓, 50B (25 %) | no medido | 3.57 | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| Five-shot MMLU ↓, 75B (37,5 %) | no medido | 3.47 | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| Five-shot MMLU ↓, 100B (50 %) | no medido | 3.47 | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| Five-shot MMLU ↓, oráculo | no medido | 3.32 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Challenge (0-shot) ↑, 0B (0 %) | no medido | 35.32% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| ARC-Challenge (0-shot) ↑, 25B (12,5 %) | no medido | 34.7% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| ARC-Challenge (0-shot) ↑, 50B (25 %) | no medido | 36.3% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| ARC-Challenge (0-shot) ↑, 75B (37,5 %) | no medido | 36.6% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| ARC-Challenge (0-shot) ↑, 100B (50 %) | no medido | 35% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| ARC-Challenge (0-shot) ↑, oráculo | no medido | 38.14% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Easy (0-shot) ↑, 0B (0 %) | no medido | 68.94% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| ARC-Easy (0-shot) ↑, 25B (12,5 %) | no medido | 70.2% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| ARC-Easy (0-shot) ↑, 50B (25 %) | no medido | 70.3% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| ARC-Easy (0-shot) ↑, 75B (37,5 %) | no medido | 71.59% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| ARC-Easy (0-shot) ↑, 100B (50 %) | no medido | 71.4% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| ARC-Easy (0-shot) ↑, oráculo | no medido | 73.23% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| SciQ (0-shot) ↑, 0B (0 %) | no medido | 90.5% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| SciQ (0-shot) ↑, 25B (12,5 %) | no medido | 89.8% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| SciQ (0-shot) ↑, 50B (25 %) | no medido | 91.8% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| SciQ (0-shot) ↑, 75B (37,5 %) | no medido | 91.5% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| SciQ (0-shot) ↑, 100B (50 %) | no medido | 90.8% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| SciQ (0-shot) ↑, oráculo | no medido | 92.9% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Winogrande (0-shot) ↑, 0B (0 %) | no medido | 60.14% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| Winogrande (0-shot) ↑, 25B (12,5 %) | no medido | 60.9% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| Winogrande (0-shot) ↑, 50B (25 %) | no medido | 61.9% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| Winogrande (0-shot) ↑, 75B (37,5 %) | no medido | 62.04% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| Winogrande (0-shot) ↑, 100B (50 %) | no medido | 61% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| Winogrande (0-shot) ↑, oráculo | no medido | 65.67% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| TriviaQA (1-shot) ↑, 0B (0 %) | no medido | 22.51% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| TriviaQA (1-shot) ↑, 25B (12,5 %) | no medido | 24% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| TriviaQA (1-shot) ↑, 50B (25 %) | no medido | 24.5% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| TriviaQA (1-shot) ↑, 75B (37,5 %) | no medido | 25.87% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| TriviaQA (1-shot) ↑, 100B (50 %) | no medido | 26.1% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| TriviaQA (1-shot) ↑, oráculo | no medido | 29.88% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| WebQS (1-shot) ↑, 0B (0 %) | no medido | 8.56% | Fig. B.3 (L5061; PDF p.102), synthetic 0b |
| WebQS (1-shot) ↑, 25B (12,5 %) | no medido | 11.5% | Fig. B.3 (L5061; PDF p.102), synthetic 25b |
| WebQS (1-shot) ↑, 50B (25 %) | no medido | 8.5% | Fig. B.3 (L5061; PDF p.102), synthetic 50b |
| WebQS (1-shot) ↑, 75B (37,5 %) | no medido | 12.3% | Fig. B.3 (L5061; PDF p.102), synthetic 75b |
| WebQS (1-shot) ↑, 100B (50 %) | no medido | 17.5% | Fig. B.3 (L5061; PDF p.102), synthetic 100b |
| WebQS (1-shot) ↑, oráculo | no medido | 19.39% | Tabla 3.2 (L2386): línea base + Δ oráculo |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### heldout del pool (perplejidad por token) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 68.18 |
| SBP | 12.5 | 63.41 |
| SBP | 25 | 61.54 |
| SBP | 37.5 | 66.01 |
| oráculo | 0 | 67.04 |
| oráculo | 37.5 | 67.04 |

##### MMLU sintético 5-shot (perplejidad) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 4537 |
| SBP | 12.5 | 6825 |
| SBP | 25 | 1.064e+04 |
| SBP | 37.5 | 9888 |
| oráculo | 0 | 9955 |
| oráculo | 37.5 | 9955 |

##### opción múltiple sintética (exactitud, %) ↑

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Exactitud (%) |
|---|---|---|
| SBP | 0 | 25 |
| SBP | 12.5 | 31.25 |
| SBP | 25 | 25 |
| SBP | 37.5 | 31.25 |
| oráculo | 0 | 31.25 |
| oráculo | 37.5 | 31.25 |

#### Notas

- Medido: brazos baseline (0 %), sbp-15360 (12,5 %), sbp-30720 (25 %), sbp (37,5 %) de sbp-200b-mixture; oráculo de sbp-200b. El eje x va en % del presupuesto (memoria: 0, 25, 50, 75, 100B de 200B) para comparar escalas.
- Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).
- Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.
- Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="figB_4-smoke"></a>

### Fig. B.4: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B)

Fuente: Fig. B.4 (L5115), Ap. B.1.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.4: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B)](smoke/figB_4.png)

#### Fig. B.4: valores por cantidad de tokens sintéticos (escala 1T (3B))

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓, 0B (0 %) | no medido | 4.51 | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| OpenWebText2 ↓, 125B (12,5 %) | no medido | 4.49 | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| OpenWebText2 ↓, 250B (25 %) | no medido | 4.495 | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| OpenWebText2 ↓, oráculo | no medido | 4.39 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| LAMBADA ↓, 0B (0 %) | no medido | 4.33 | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| LAMBADA ↓, 125B (12,5 %) | no medido | 4.3 | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| LAMBADA ↓, 250B (25 %) | no medido | 4.29 | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| LAMBADA ↓, oráculo | no medido | 4.11 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Five-shot MMLU ↓, 0B (0 %) | no medido | 3.17 | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| Five-shot MMLU ↓, 125B (12,5 %) | no medido | 3.11 | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| Five-shot MMLU ↓, 250B (25 %) | no medido | 3.155 | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| Five-shot MMLU ↓, oráculo | no medido | 3.12 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Challenge (0-shot) ↑, 0B (0 %) | no medido | 42.66% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| ARC-Challenge (0-shot) ↑, 125B (12,5 %) | no medido | 44.28% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| ARC-Challenge (0-shot) ↑, 250B (25 %) | no medido | 43.2% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| ARC-Challenge (0-shot) ↑, oráculo | no medido | 46.5% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Easy (0-shot) ↑, 0B (0 %) | no medido | 75.63% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| ARC-Easy (0-shot) ↑, 125B (12,5 %) | no medido | 76.05% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| ARC-Easy (0-shot) ↑, 250B (25 %) | no medido | 75.7% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| ARC-Easy (0-shot) ↑, oráculo | no medido | 77.74% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| SciQ (0-shot) ↑, 0B (0 %) | no medido | 93.2% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| SciQ (0-shot) ↑, 125B (12,5 %) | no medido | 94% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| SciQ (0-shot) ↑, 250B (25 %) | no medido | 93.4% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| SciQ (0-shot) ↑, oráculo | no medido | 93.7% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Winogrande (0-shot) ↑, 0B (0 %) | no medido | 65.19% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| Winogrande (0-shot) ↑, 125B (12,5 %) | no medido | 66.61% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| Winogrande (0-shot) ↑, 250B (25 %) | no medido | 66.45% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| Winogrande (0-shot) ↑, oráculo | no medido | 68.11% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| TriviaQA (1-shot) ↑, 0B (0 %) | no medido | 36.07% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| TriviaQA (1-shot) ↑, 125B (12,5 %) | no medido | 36.32% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| TriviaQA (1-shot) ↑, 250B (25 %) | no medido | 33.8% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| TriviaQA (1-shot) ↑, oráculo | no medido | 36.66% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| WebQS (1-shot) ↑, 0B (0 %) | no medido | 19.34% | Fig. B.4 (L5115; PDF p.103), synthetic 0b |
| WebQS (1-shot) ↑, 125B (12,5 %) | no medido | 19.88% | Fig. B.4 (L5115; PDF p.103), synthetic 125b |
| WebQS (1-shot) ↑, 250B (25 %) | no medido | 19.88% | Fig. B.4 (L5115; PDF p.103), synthetic 250b |
| WebQS (1-shot) ↑, oráculo | no medido | 19.78% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Fracción sintética con la mejor exactitud QA media | no medido | 12.5% | App. B.1.2 discussion (L5007-5008): 'approximately 12.5% for 3B' |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### heldout del pool (perplejidad por token) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 68.18 |
| SBP | 12.5 | 63.41 |
| SBP | 25 | 61.54 |
| oráculo | 0 | 67.04 |
| oráculo | 25 | 67.04 |

##### MMLU sintético 5-shot (perplejidad) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 4537 |
| SBP | 12.5 | 6825 |
| SBP | 25 | 1.064e+04 |
| oráculo | 0 | 9955 |
| oráculo | 25 | 9955 |

##### opción múltiple sintética (exactitud, %) ↑

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Exactitud (%) |
|---|---|---|
| SBP | 0 | 25 |
| SBP | 12.5 | 31.25 |
| SBP | 25 | 25 |
| oráculo | 0 | 31.25 |
| oráculo | 25 | 31.25 |

#### Notas

- Medido: brazos baseline (0 %), sbp-15360 (12,5 %), sbp-30720 (25 %) de sbp-200b-mixture; oráculo de sbp-200b. El eje x va en % del presupuesto (memoria: 0, 125, 250B de 1000B) para comparar escalas.
- Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).
- Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.
- Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla.
- No hay escala 1T en smoke: se reutilizan las ejecuciones de la Fig. B.3 con las mismas fracciones (hasta el 25 %), sin distinción de tamaño de modelo.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="figB_5-smoke"></a>

### Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)

Fuente: Fig. B.5 (L5173), Ap. B.1.2.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)](smoke/figB_5.png)

#### Fig. B.5: valores por cantidad de tokens sintéticos (escala 1T (6B))

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| OpenWebText2 ↓, 0B (0 %) | no medido | 4.25 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| OpenWebText2 ↓, 125B (12,5 %) | no medido | 4.21 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| OpenWebText2 ↓, 250B (25 %) | no medido | 4.19 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| OpenWebText2 ↓, oráculo | no medido | 4.04 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| LAMBADA ↓, 0B (0 %) | no medido | 3.63 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| LAMBADA ↓, 125B (12,5 %) | no medido | 3.65 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| LAMBADA ↓, 250B (25 %) | no medido | 3.57 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| LAMBADA ↓, oráculo | no medido | 3.38 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Five-shot MMLU ↓, 0B (0 %) | no medido | 3.08 | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| Five-shot MMLU ↓, 125B (12,5 %) | no medido | 3.03 | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| Five-shot MMLU ↓, 250B (25 %) | no medido | 3 | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| Five-shot MMLU ↓, oráculo | no medido | 2.95 | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Challenge (0-shot) ↑, 0B (0 %) | no medido | 47.44% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| ARC-Challenge (0-shot) ↑, 125B (12,5 %) | no medido | 47.95% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| ARC-Challenge (0-shot) ↑, 250B (25 %) | no medido | 48.21% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| ARC-Challenge (0-shot) ↑, oráculo | no medido | 47.61% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| ARC-Easy (0-shot) ↑, 0B (0 %) | no medido | 78.7% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| ARC-Easy (0-shot) ↑, 125B (12,5 %) | no medido | 79.04% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| ARC-Easy (0-shot) ↑, 250B (25 %) | no medido | 79.21% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| ARC-Easy (0-shot) ↑, oráculo | no medido | 79.55% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| SciQ (0-shot) ↑, 0B (0 %) | no medido | 92.9% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| SciQ (0-shot) ↑, 125B (12,5 %) | no medido | 95% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| SciQ (0-shot) ↑, 250B (25 %) | no medido | 94.8% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| SciQ (0-shot) ↑, oráculo | no medido | 94.7% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Winogrande (0-shot) ↑, 0B (0 %) | no medido | 70.17% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| Winogrande (0-shot) ↑, 125B (12,5 %) | no medido | 72.4% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| Winogrande (0-shot) ↑, 250B (25 %) | no medido | 70.64% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| Winogrande (0-shot) ↑, oráculo | no medido | 72.53% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| TriviaQA (1-shot) ↑, 0B (0 %) | no medido | 40.64% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| TriviaQA (1-shot) ↑, 125B (12,5 %) | no medido | 41.28% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| TriviaQA (1-shot) ↑, 250B (25 %) | no medido | 41.13% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| TriviaQA (1-shot) ↑, oráculo | no medido | 43.83% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| WebQS (1-shot) ↑, 0B (0 %) | no medido | 19.88% | Fig. B.5 (L5173; PDF p.104), synthetic 0b |
| WebQS (1-shot) ↑, 125B (12,5 %) | no medido | 23.4% | Fig. B.5 (L5173; PDF p.104), synthetic 125b |
| WebQS (1-shot) ↑, 250B (25 %) | no medido | 23.67% | Fig. B.5 (L5173; PDF p.104), synthetic 250b |
| WebQS (1-shot) ↑, oráculo | no medido | 25.1% | Tabla 3.2 (L2386): línea base + Δ oráculo |
| Fracción sintética con la mejor exactitud QA media | no medido | 25% | App. B.1.2 discussion (L5007-5008): 'approximately 25% for 6B' |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### heldout del pool (perplejidad por token) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 68.18 |
| SBP | 12.5 | 63.41 |
| SBP | 25 | 61.54 |
| oráculo | 0 | 67.04 |
| oráculo | 25 | 67.04 |

##### MMLU sintético 5-shot (perplejidad) ↓

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Perplejidad |
|---|---|---|
| SBP | 0 | 4537 |
| SBP | 12.5 | 6825 |
| SBP | 25 | 1.064e+04 |
| oráculo | 0 | 9955 |
| oráculo | 25 | 9955 |

##### opción múltiple sintética (exactitud, %) ↑

Medido:

| Serie | Tokens sintéticos (% del presupuesto) | Exactitud (%) |
|---|---|---|
| SBP | 0 | 25 |
| SBP | 12.5 | 31.25 |
| SBP | 25 | 25 |
| oráculo | 0 | 31.25 |
| oráculo | 25 | 31.25 |

#### Notas

- Medido: brazos baseline (0 %), sbp-15360 (12,5 %), sbp-30720 (25 %) de sbp-200b-mixture; oráculo de sbp-200b. El eje x va en % del presupuesto (memoria: 0, 125, 250B de 1000B) para comparar escalas.
- Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).
- Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.
- Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla.
- No hay escala 1T en smoke: se reutilizan las ejecuciones de la Fig. B.3 con las mismas fracciones (hasta el 25 %), sin distinción de tamaño de modelo.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5

<a id="tabB_1-smoke"></a>

### Tabla B.1: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio)

Fuente: Tabla B.1 (L5191), Ap. B.1.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Tabla B.1: similitud coseno media entre d1 y el documento objetivo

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

#### Notas

- Embedder: hash-bow:d256:s0 (memoria: Qwen3-Embedding-0.6B); las similitudes solo son comparables con el mismo embedder.
- Sintetizador de pares aleatorios: 218 pares (los d1 de D_ST con un d2 al azar), 28 pasos desde la línea base con la receta del sintetizador de SBP; la memoria no dice cómo sorteó los pares (App. B.1.3).
- Smoke: HashEmbedder (bolsa de palabras con hash) y sintetizadores diminutos (28 pasos de synthesizer-tuning); valida la cadena, no el efecto de la memoria.

#### Ejecución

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

<a id="tabB_11-smoke"></a>

### Tabla B.11: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K

Fuente: Tabla B.11 (L5745), Ap. B.4.3.

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

#### Tabla B.11: AIME 2024 (exactitud, %; IC 95 % pareado de la diferencia con s1K)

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

#### Tabla B.11: MATH 500 (exactitud, %; IC 95 % pareado de la diferencia con s1K)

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

#### Tabla B.11: GPQA Diamond (exactitud, %; IC 95 % pareado de la diferencia con s1K)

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

#### Notas

- Exactitud en el ajuste no-forcing (sin forzar). Los IC son de la diferencia con s1K sobre las mismas preguntas: bootstrap pareado al 95 % con 10.000 remuestreos, como en el pie de la tabla (L5745–L5746).
- Diferencias medidas (estimación puntual): 1K-random − s1K en AIME 2024: +0,0 pp; 1K-diverse − s1K en AIME 2024: +0,0 pp; 1K-longest − s1K en AIME 2024: +0,0 pp; 59K-full − s1K en AIME 2024: +0,0 pp; 1K-random − s1K en GPQA Diamond: +0,0 pp; 1K-diverse − s1K en GPQA Diamond: +0,0 pp; 1K-longest − s1K en GPQA Diamond: +0,0 pp; 59K-full − s1K en GPQA Diamond: +0,0 pp.
- Tamaño de cada selección en esta ejecución: s1K 40, 1K-random 40, 1K-diverse 40, 1K-longest 40, 59K-full 191. En la memoria, 1.000 ejemplos por selección y 59K-full entrena con todo el pool (L5779–L5781); aquí, con el pool filtrado por calidad.
- En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena.

#### Ejecución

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

<a id="figC_1-smoke"></a>

### Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época

Fuente: Fig. C.1 (L7108), App. C.2 (L7067–7175).

Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a punta; sus valores **no son comparables** con los de la memoria.

![Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época](smoke/figC_1.png)

#### Recompensa del RL por época (Fig. C.1)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| toy (sin equivalente en la memoria) · MockLLM: recompensa media, primera época (0) | 0.3176 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa máxima, primera época (0) | 0.475 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa media, última época (2) | 0.3299 | — | — |
| toy (sin equivalente en la memoria) · MockLLM: recompensa máxima, última época (2) | 0.475 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### recompensa media por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | recompensa |
|---|---|---|
| MockLLM | 0 | 0.3176 |
| MockLLM | 1 | 0.378 |
| MockLLM | 2 | 0.3299 |

##### recompensa media por época (GRPO): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.277 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| Fig. C.1 | 40 | 0.36 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| texto de C.2.2 | 0 | 0.253 | App. C.2.2 text (L7157-7158); App. C.2.2 text (L7157-7158), after 40 epochs |
| texto de C.2.2 | 40 | 0.343 | App. C.2.2 text (L7157-7158); App. C.2.2 text (L7157-7158), after 40 epochs |

##### recompensa media por época (nanoGPT): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.296 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| Fig. C.1 | 68 | 0.303 | Fig. C.1 (p.139; vector-extracted) (aproximado) |
| texto de C.2.2 | 0 | 0.194 | App. C.2.2 text (L7159-7161); App. C.2.2 text (L7159-7161), after 68 epochs |
| texto de C.2.2 | 68 | 0.246 | App. C.2.2 text (L7159-7161); App. C.2.2 text (L7159-7161), after 68 epochs |

##### recompensa máxima por época (toy (sin equivalente en la memoria))

Medido:

| Serie | época | recompensa |
|---|---|---|
| MockLLM | 0 | 0.475 |
| MockLLM | 1 | 0.477 |
| MockLLM | 2 | 0.475 |

##### recompensa máxima por época (GRPO): solo memoria

Referencia (memoria):

| Serie | época | recompensa | Fuente |
|---|---|---|---|
| Fig. C.1 | 0 | 0.532 | Fig. C.1 (p.139; vector-extracted) (aproximado) |

#### Notas

- Recompensa = exactitud (GRPO) o 1/pérdida (nanoGPT), y 0 si la ejecución falla o el rollout no trae una idea analizable (App. C.2.1, L7142–7150; D-RES-19). Media y máximo sobre los rollouts de cada época.
- La Fig. C.1 y el texto de C.2.2 no coinciden (D-RES-14): el texto da 0,253 → 0,343 (GRPO) y 0,194 → 0,246 (nanoGPT) (L7157–7161); la figura, ~0,277 → 0,360 (GRPO) y, en nanoGPT, un eje de 0,2875 a 0,3057. Se dibujan las dos. La máxima de GRPO fluctúa entre 0,500 y 0,542 sin tendencia; para la máxima de nanoGPT no hay valores transcritos.
- «Después de 40 / 68 épocas» se dibuja en x = 40 / 68; con `rl.epochs` = 40 / 68 la última época medida es la 39 / 67.
- El entorno `toy` no tiene equivalente en la memoria, y su política es la simulada (`rl.backend = mock`, una categórica sobre el catálogo del mock): sus curvas solo prueban la cadena. Los paneles «solo memoria» muestran GRPO y nanoGPT.

#### Ejecución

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

## Escala paper

<a id="figA_3-paper"></a>

### Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)

Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.

Escala **paper**: los modelos, datos y presupuestos de la memoria.

![Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)](paper/figA_3.png)

#### Meseta de Acc(M_t)

| Métrica | Medido | Referencia (memoria) | Fuente |
|---|---|---|---|
| meseta, BFS sobre M0 (último paso: 100,000) | 0.8555 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre M0 | 0.8556 | — | — |
| meseta, BFS sobre current (último paso: 100,000) | 0.8555 | — | — |
| límite de la meseta (cierre transitivo de M₀), BFS sobre current | 0.8556 | — | — |

_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de esta ejecución._

##### Acc(M_t), V = 100, p = 0,03

Medido:

| Serie | t (pasos) | Acc(M_t) |
|---|---|---|
| simulado, BFS sobre M0 | 1 | 0.02922 |
| simulado, BFS sobre M0 | 7 | 0.03098 |
| simulado, BFS sobre M0 | 22 | 0.0347 |
| simulado, BFS sobre M0 | 64 | 0.04557 |
| simulado, BFS sobre M0 | 186 | 0.07438 |
| simulado, BFS sobre M0 | 532 | 0.1426 |
| simulado, BFS sobre M0 | 1518 | 0.2791 |
| simulado, BFS sobre M0 | 4327 | 0.4926 |
| simulado, BFS sobre M0 | 1.233e+04 | 0.7217 |
| simulado, BFS sobre M0 | 3.511e+04 | 0.8438 |
| simulado, BFS sobre M0 | 1e+05 | 0.8555 |
| simulado, BFS sobre current | 1 | 0.02922 |
| simulado, BFS sobre current | 7 | 0.03098 |
| simulado, BFS sobre current | 22 | 0.03443 |
| simulado, BFS sobre current | 64 | 0.04356 |
| simulado, BFS sobre current | 186 | 0.06369 |
| simulado, BFS sobre current | 532 | 0.1035 |
| simulado, BFS sobre current | 1518 | 0.1827 |
| simulado, BFS sobre current | 4327 | 0.349 |
| simulado, BFS sobre current | 1.233e+04 | 0.6292 |
| simulado, BFS sobre current | 3.511e+04 | 0.8333 |
| simulado, BFS sobre current | 1e+05 | 0.8555 |

Referencia (memoria):

| Serie | t (pasos) | Acc(M_t) | Fuente |
|---|---|---|---|
| Fig. A.3 | 100 | 0.05 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 500 | 0.105 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1000 | 0.152 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2000 | 0.224 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 4000 | 0.347 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 8000 | 0.53 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1.2e+04 | 0.659 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 2e+04 | 0.799 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 3.5e+04 | 0.88 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 5e+04 | 0.898 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |
| Fig. A.3 | 1e+05 | 0.903 | Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada) |

#### Notas

- La meseta depende del grafo M₀ sorteado (semilla 0); la figura publicada no da su semilla.
- Puntos de referencia: Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada); no son texto de la memoria.

#### Ejecución

_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._

- commands:
  - `csia entigraph theory toy --steps 100000 --bfs-graph M0 --out artifacts/reproduce/paper/figA_3/toy_M0.json`
  - `csia entigraph theory toy --steps 100000 --bfs-graph current --out artifacts/reproduce/paper/figA_3/toy_current.json`
- steps_seconds: 5.7
- date: 2026-11-27 04:28 UTC
- git_commit: 7e85b7031ad7+dirty
- platform: Windows-10-10.0.26200-SP0
- python: 3.11.16
- cpu: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (12 logical cores)
- gpu: none
- packages: torch 2.14.0, transformers 5.22.2, numpy 2.3.5
