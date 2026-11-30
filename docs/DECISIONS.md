# Registro de decisiones

Cada entrada tiene un identificador estable (`D-<área>-<n>`) para poder citarla desde el código (`# ver DECISIONS D-SBP-3`).

Las entradas marcadas **[REVISAR]** necesitan visto bueno del usuario.

Fuente de verdad: la memoria (`docs/memoria.pdf`). Si la especificación inicial del proyecto y la memoria discrepan, manda la memoria y la discrepancia se anota aquí.

---

## 1. Entorno y suposiciones

**D-ENV-1. Parámetros del entorno sin rellenar.**
Los parámetros del entorno no se fijaron en la especificación inicial. Por eso se usan estos valores por defecto:
- `target_scale = smoke`;
- `dev_machine` sin GPU;
- `MockLLM` en todos los tests;
- `storage.backend = local` con `root = ./artifacts`;
- `tracking.wandb = off`;
- `scheduler = local`.

Cuando el usuario rellene la sección, estos valores pasan a `configs/core/env.yaml`.

**D-ENV-2. huggingface.co es inaccesible desde la máquina de desarrollo.** [REVISAR]
El 2026-11-25, toda conexión a `huggingface.co` falla en el *handshake* TLS, tanto con Python/OpenSSL como con curl/schannel y desde el agente de *fetch*. PyPI y GitHub sí responden. Consecuencias:
- `smoke` y los tests no descargan nada: modelos aleatorios construidos desde config, tokenizadores entrenados al vuelo o incluidos como *fixture*, y datos sintéticos en `tests/fixtures/`. Es lo que pide el prompt de todos modos, pero aquí es además obligatorio.
- QuALITY y SQuALITY se descargan desde **GitHub** (`nyu-mll/quality`, `nyu-mll/SQuALITY`), que sí es accesible.
- Los IDs de Hugging Face de la §4 **no se han podido verificar en el Hub**. Proceden del código de los repositorios oficiales (Apache-2.0), lo que es buena evidencia pero no confirma que sigan existiendo. Hay que verificarlos desde una red con acceso antes de cualquier ejecución `dev`; el comando `csia data verify-ids`, en la Fase 1, lo automatiza.
- Para `dev`/`paper` hará falta acceso a HF: otra red, `HF_ENDPOINT` apuntando a un espejo, o la variable `HF_HUB_OFFLINE=1` con una caché precargada.

**D-ENV-3. Máquina de desarrollo Windows, sin GPU, WSL ni Docker.**
Windows 11, Intel i5-1335U (12 hilos), 16 GB de RAM, Python 3.11.16 (gestionado por uv), Git Bash con GNU `patch` 2.7.6 y `bash`. Consecuencias:
- El código es portable. Lo exclusivo de POSIX (`resource`/rlimits, `unshare`, `scann`, `vllm`, `apptainer`) se detecta en tiempo de ejecución, y los tests correspondientes llevan el marcador `posix_only`.
- La CI (GitHub Actions) corre en `ubuntu-latest`: allí se ejecutan además los tests `posix_only` y los de `DockerSandbox`. En local (Windows) se ejecuta todo lo demás.
- El `SubprocessSandbox` de `smoke`:
  - en POSIX usa `resource.setrlimit`;
  - en Windows usa Job Objects vía `ctypes` (límites de memoria, tiempo de CPU y número de procesos) más un *watchdog* de tiempo real;
  - el bloqueo de red es "blando": proxies inválidos y un `sitecustomize` que deshabilita `socket` en el intérprete del candidato.

  No es aislamiento fuerte; queda documentado en `SECURITY.md` (Fase 5).
- La escala `smoke` debe caber en 16 GB de RAM y en menos de 10 min por módulo en este portátil.

**D-ENV-4. `uv`.** *(Resuelto en la Fase 1.)*
Se instaló `uv` 0.13.6 a nivel de usuario con `py -3.15 -m pip install --user uv`. El ejecutable queda en `%APPDATA%\Python\Python315\Scripts\uv.exe`, que no está en el PATH. El entorno `.venv` usa el Python 3.11.16 gestionado por uv.

Versiones resueltas en `uv.lock`, que difieren mucho de lo que recordaban las versiones previas de la documentación:

| Paquete | Versión |
|---|---|
| torch | 2.14 |
| transformers | 5.22 |
| accelerate | 1.16 |
| datasets | 5.2 |
| anthropic | 2.14 |
| openai | 3.59 |
| datasketch | 2.0 |
| numpy | 2.3 |

El código se ha verificado contra estas APIs: `rope_parameters` en transformers 5, la jerarquía de errores del SDK de Anthropic y `MinHashLSH` en datasketch 2.

**D-ENV-5. Control de versiones.**
El directorio no era un repositorio git. Se inicializa en la Fase 0, en la rama `main`. Se versiona `docs/memoria.pdf` (CC BY 3.0, 3,6 MB). Si se prefiere no versionar el PDF, se mueve a `.gitignore` y se documenta cómo obtenerlo.

**D-DOC-1. Idiomas.**
- La documentación de `docs/` va en español.
- El código, los identificadores, los *docstrings* y los mensajes de log van en inglés, por convención del ecosistema y para no mezclar idiomas con los prompts literales de la memoria, que están en inglés.
- Las citas a la memoria en el código usan el formato `# Ap. A.2` / `# §3.4.2 Tabla B.9`.

---

## 2. Repositorios de referencia: existencia y licencia

Consultados vía API de GitHub el 2026-11-25.

| Repositorio | Existe | Licencia | Qué se puede tomar | Uso previsto |
|---|---|---|---|---|
| `ZitongYang/Synthetic_Continued_Pretraining` | sí | **Apache-2.0** | código y prompts, con atribución (NOTICE) | Consulta de detalles: prompts de RAG (`utils/prompts/quality_retrieval_icl.txt`), tokenización de RedPajama/UltraChat, nombres de *checkpoint* con hiperparámetros. Nuestro código es propio; si se adapta algún fragmento se cita en cabecera y en `NOTICE`. |
| `simplescaling/s1` | sí | **Apache-2.0** | código, listas, prompts, con atribución | Cargadores de las 16 fuentes (`data/collect_data.py`), lista MSC (`data/msc.json`), prompt de calificación (`data/grading.txt`), utilidades de descontaminación. |
| `NoviScl/Automated-AI-Researcher` | sí | **sin licencia declarada** | **nada** (todos los derechos reservados por defecto) | Solo consulta de diseño. **No se copian código ni prompts.** Contiene los prompts del ideador (`agent_call_idea_simple`, `agent_call_idea_evolutionary_exploit/explore`) y los entornos `env/grpo` y `env/nanogpt`. Ver D-RES-1. |
| `KellerJordan/modded-nanogpt` | sí | **MIT** | código, conservando el aviso MIT | Base del entorno `nanogpt` (Fase 5). |
| `stanford-cs336/assignment5-alignment-leaderboard` | sí | sin licencia declarada | nada | Solo contiene un README e imágenes. El entorno `grpo` se escribe desde cero. |
| `nyu-mll/quality` | sí | el repo no declara licencia; cada artículo trae un campo `license` | datos: descarga en tiempo de ejecución, sin redistribuir | Fuente oficial de QuALITY v1.0.1 (`data/v1.0.1/QuALITY.v1.0.1.zip`). |
| `nyu-mll/SQuALITY` | sí | relatos con licencia Project Gutenberg; resúmenes CC BY (según el README) | datos: descarga en tiempo de ejecución | Evaluación de resúmenes. |

**D-RES-1. Prompts del investigador automático.** [REVISAR]
La especificación inicial pide usar los prompts publicados si existen. Existen, pero en un repositorio sin licencia, así que no se pueden copiar legalmente. Decisión:
- se escriben prompts propios que siguen la misma estructura funcional descrita en la memoria (§4.5.1, Ap. C.1), sin copiar su redacción;
- se ofrece un cargador opcional `prompts.source: official_repo` que, solo si el usuario lo activa, lee los prompts desde un *checkout* local del repositorio oficial que el usuario haya clonado él mismo. No se versiona nada de ese repositorio.

Alternativa: pedir a los autores que añadan una licencia.

**Detalles de implementación observados en el código oficial del researcher**
Sirven solo como referencia, porque no son la memoria; se contrastan con ella en la §3.4:
- calendario de explotación: `min(0.5 + 0.1·⌊t/2⌋, 0.8)`, redondeado a múltiplos de 10 ideas;
- `ExploitVariants` usa las `top_k = 100` mejores; `ExploreNovel` muestrea `sample_k = 100` ideas previas;
- las ideas se generan en lotes de 10 por llamada, con temperatura 1,0 y presupuesto de pensamiento de 1.500–3.000 tokens;
- `max_trials = 10` diffs por idea;
- `timeout` de 1 h (GRPO, 1×B200) y de 2 h (nanoGPT, 8×GPU) por ejecución;
- la siguiente época empieza cuando han vuelto más del 30 % de los resultados.

---

## 3. Verificación de hiperparámetros contra la memoria

### 3.0 Método

- La memoria se extrajo con `pdftotext -layout`.
- Cuatro lecturas independientes, una por módulo, compararon cada afirmación de la especificación inicial con el texto. Las tablas, algoritmos y fórmulas se comprobaron además sobre las páginas renderizadas del PDF.
- Las afirmaciones clave de cada informe las he verificado yo de nuevo sobre el texto o la página: *schedule* de SBP, oráculo 1T, ausencia de prompts *mideval*, embudo de s1K, `value = 1/pérdida`, Algoritmo 1.
- Los informes completos (tabla afirmación por afirmación con nº de línea, transcripciones literales y valores de referencia) están en [`docs/verification/`](verification/). Los números de línea `L1234` se refieren a la extracción `pdftotext -layout` de `docs/memoria.pdf`.

Leyenda:
- **Discrepancia**: la especificación inicial dice algo distinto de la memoria; manda la memoria.
- **Ambigüedad**: la memoria es imprecisa o se contradice; se decide y se hace configurable.
- **Añadido**: la especificación inicial pide algo que la memoria no menciona; se mantiene como decisión propia configurable.

### 3.1 EntiGraph (Cap. 2, Ap. A)

**Confirmado.**
- QuALITY: 265 artículos, ~5.000 tokens de media, 1,3M en total, 4.609 preguntas, 10–20 por artículo.
- Coursera: 15 transcripciones, 124K tokens.
- *Replay*: 1B tokens de RedPajama.
- UltraChat: 250M tokens con la plantilla de Llama 3.1 8B Instruct.
- Corpus EntiGraph: 455M tokens con `gpt-4-turbo`; 334M con Llama 3.1 8B Instruct.
- Raw CPT: 4 épocas, *replay* 0,1.
- Rephrase: 38M tokens (22M en Coursera). QA SFT: 28M.
- CPT: contexto 2048, batch 16, warmup 5 % + coseno, lr 5e-6, 2 épocas, moneda de *replay* por lote.
- *Instruct*: 1 época, batch 512, coseno a 0.
- Rendimiento: 6.090 tok/s, ~41,5 h.
- QA: 64 muestras, una válida al azar (no voto), regla de los dos últimos caracteres.
- Todas las exactitudes de referencia, todos los parámetros del RAG, Recall@8, *oracle RAG*, diversidad léxica, muestra de factualidad y modelo de juguete.
- `mixture_exp_fit`: con x en **millones de tokens**, la curva de la memoria pasa a < 0,26 puntos (RMS) de los 36 puntos leídos de la Fig. 2.2.

**D-EG-1. Paréntesis del Teorema 1.** (Discrepancia; comprobado sobre la página renderizada.) El factor (1 ± ε) multiplica **todo** el paréntesis, incluida `p`:

`(p + C_λ(1 − C_LB^t))·(1 − ε) ≤ Acc(M_t) ≤ (p + C_λ(1 − C_UB^t))·(1 + ε)`, cuando V → ∞, con probabilidad → 1, para todo t ≥ 1 y ε > 0.

Fórmulas confirmadas (Definición 2):
- `C_λ = (1 − ρ(λ))²`, con ρ la menor solución en [0,1] de `ρ = exp(λ(ρ − 1))`;
- `C_LB = 1 − 1/(V(V−1))`;
- `C_UB = 1 − (1+ε)·log V / (V(V−1)·log λ)`.

Valores de control para los tests con V = 100, p = 0,03 (λ = 3), según la lectura de la memoria; en la Fase 2 se recalculan, no se copian:
- ρ ≈ 0,059520;
- C_λ ≈ 0,884502;
- p + C_λ ≈ 0,9145 (la meseta de la Fig. A.3).

**D-EG-2. El resumen no forma parte del corpus.** (Discrepancia) La memoria construye `D_EntiGraph` solo con los textos del paso 2: "we collect all sampled synthetic texts from Step 2" (L1296). Por tanto `entigraph.include_summary: false` por defecto. El resumen se guarda aparte y se puede incluir explícitamente.

**D-EG-3. Plantilla de las preguntas.** (Ambigüedad) §2.3 da "In the context of article {article_name} by {author_name}, …" (L1322), mientras que los ejemplos *few-shot* usan otra forma. El código oficial (Apache-2.0, `tasks/quality.py`) resuelve la duda; se usa esta plantilla:

`In the context of "{title}", written by {author} in {year}, {pregunta con la inicial en minúscula} There is only one correct choice.`

El autor se normaliza como en `format_name` del código oficial (se revisa en la Fase 2).

**D-EG-4. Tipografía de los prompts literales.**
- **Las palabras** salen de la memoria (con sus erratas: "a article", "include", "Reprhase").
- **La tipografía** se toma del código oficial (`utils/prompt_utils.py`, Apache-2.0), que es el texto que generó los datos; el recuadro de la memoria es una maqueta. Esto implica:
  - los saltos de línea dentro de un párrafo son ajuste de línea y se unen, incluida la cabecera "Interaction between … in context of <title>", que es una sola línea;
  - los apóstrofos son ASCII `'` (la memoria los muestra como `’` por la fuente);
  - se mantiene el doble espacio de `"summary":  "<A concise…` (está en ambos);
  - el doble espacio de "should be  structured" solo aparece en la memoria y se normaliza.
- Un test compara nuestras cadenas palabra por palabra con la memoria.

**[REVISAR]** si se prefiere la maqueta de la memoria carácter a carácter.

**D-EG-5. Pregunta tras `## Example 6`.** El bloque literal ya termina en `## Example 6`, así que no se duplica. Tras él se añaden `### Question`, la pregunta contextualizada, `### Choices`, las opciones `A. …`–`D. …` y `### Thought Process and Answer`, siguiendo `tasks/quality.py`. El prompt (§5.2) remite por error al "§5.8"; se refiere al Anexo A.6.

**D-EG-6. Prompts de resumen** (Tabla A.1). Se usan las plantillas textuales "Summarize the article {article title} by {author name} for me." y "Write an extremely long and detailed article regarding the book {article title} by {author name}.". El título va entre comillas tipográficas, como en los ejemplos instanciados. El ejemplo bajo la plantilla corta ("Give a short summary of …") no coincide con ella; se ofrece como variante configurable.

**D-EG-7. Split de validación.** La memoria no da su tamaño ni dice si es disjunto de las 4.609 preguntas (L3991, L4147). Decisión:
- validación = 10 % de las preguntas (semilla fija), usada **solo** para ajustar Raw CPT y RAG;
- se informa la exactitud sobre las 4.609 (comparable con la memoria) **y** sobre el 90 % restante (limpia), ambas etiquetadas.

**D-EG-8. Erratas menores.**
- "Four rephrase styles" (L4620), pero se listan tres: se implementan tres (L1366).
- Rephrase llega a ~33M en la Fig. 2.2 frente a 38M en el texto: el objetivo configurable es 38M.

**D-EG-9. No especificado en la memoria.** Valores por defecto propios o tomados del código oficial, todos configurables:

| Parámetro | Valor por defecto | Procedencia |
|---|---|---|
| Temperatura de la QA de libro cerrado | **0,1** | código oficial (`evaluation.py`, `eval_temperature=0.1`); corregido en la Fase 2 |
| `max_tokens` de la QA | **300** | código oficial (`max_length=300`) |
| Parada de la QA | cadenas `Answer: X.` + salto de línea; la muestra es válida si y solo si se detuvo en una | código oficial (`generate_all_answer_strings`) |
| Generación EntiGraph | temperatura 1,0 | propio |
| Selección de tripletas | muestreo uniforme sin reemplazo hasta el presupuesto | prompt |
| *Weight decay* del CPT | 0,01 | nombre de *checkpoint* del código oficial (`wd0.01`) |
| lr mínima | 0 | propio |
| Versión de RedPajama | `RedPajama-Data-1T-Sample` | código oficial |
| Prompt *few-shot* del RAG | `utils/prompts/quality_retrieval_icl.txt` | código oficial (Apache-2.0), con atribución |
| Prompts del juez de resúmenes | diseño propio | la memoria no los publica |

El nombre de *checkpoint* `instruct-…-epochs2-bs128` del README oficial contradice "1 época, batch 512" de la memoria; manda la memoria.

**D-EG-10. QuALITY = train + dev.** Que 4.609 preguntas y 265 artículos correspondan a la unión de los splits train y dev de v1.0.1, deduplicada, es una hipótesis sin confirmar. Se comprobará al descargar los datos en la Fase 2, y el test de conteo fallará si no cuadra.

### 3.2 s1 y budget forcing (§3.1, §4.4, Ap. B.4, C.3)

**Confirmado sin discrepancias numéricas.**
- Los 16 recuentos por fuente de la Tabla B.13 suman 59.029.
- Embudo 54.116 → 51.581 → 24.496.
- SFT: 5 épocas, batch 16, 315 pasos, lr 1e-5, warmup 16 pasos (5 %) y coseno a 0 en los 299 restantes, AdamW (0,9; 0,95), wd 1e-4, bf16; 59K-full con batch 120.
- Delimitadores `<|im_start|>think` / `<|im_start|>answer`.
- El prompt de calificación del Anexo A.8 es idéntico palabra por palabra.
- Algoritmo 2 transcrito en `verification/s1.md` §b.

**D-S1-1. Modelos fijados en la memoria.** La memoria no usa "un LLM" genérico, sino estos:

| Papel | Modelo | Ubicación |
|---|---|---|
| Maestro | `gemini-2.0-flash-thinking-exp-1219` | bibliografía, L8059 |
| Juez de dificultad | Claude 3.5 Sonnet | L5711 |
| Re-calificación del 1K final | Claude 3.7 Sonnet | L5869 |
| Clasificación MSC | Claude 3.5 Sonnet | L5723 |

Las configs `paper` los registran como "modelo original". El código no los fija, y como estos modelos pueden estar retirados, el informe anota el modelo realmente usado. El maestro de s1K-1.1 no aparece en la memoria (L5735).

**D-S1-2. 384 preseleccionadas: ¿de qué pool salen?** (Ambigüedad)
- El texto de B.4.2 dice que salen del pool de **51.581** (L5706–5708).
- El Algoritmo 2 recibe como entrada las **24.496** (L5914).

Decisión: `select.preselect_pool ∈ {quality_filtered, difficulty_filtered}`, con valor por defecto `quality_filtered`, porque es lo único coherente con la cifra de 384. El informe registra cuántas preseleccionadas se obtienen.

**D-S1-3. Erratas literales del Algoritmo 2.** (Ambigüedad)
Leído al pie de la letra, el algoritmo tiene tres problemas:
- la línea 18 reconstruye `Q_d` en cada iteración, lo que deshace la eliminación de la línea 28;
- los elementos ya seleccionados siguen en los pools;
- `S` puede pasar de 1.000.

Se implementa la semántica pretendida:
- los pools por dominio persisten y excluyen lo ya seleccionado;
- `q` se retira de su pool;
- los rangos (0 = traza más larga) se recalculan sobre lo que queda en el pool;
- se termina en **exactamente N**;
- si la preselección ya supera N, se lanza un error explícito.

Hay un test que lo comprueba.

**D-S1-4. 50 o 51 dominios.** El texto dice 50 (L5730) y la Tabla B.12 dice 51, pero sus filas suman 50. La etiqueta de dominio sale del clasificador. Como conjunto de etiquetas se usa la lista MSC publicada en `simplescaling/s1/data/msc.json` (Apache-2.0), con atribución.

**D-S1-5. Pool de las ablaciones.** 1K-random usa "high-quality reasoning chains" (L5772), es decir, el pool filtrado por calidad. 1K-diverse y 1K-longest no lo especifican; se usa el mismo pool por defecto, configurable.

**D-S1-6. Saltos de línea del prompt de calificación.** Los tres cortes a mitad de frase del A.8 ("correct⏎answer", "judge⏎the attempt", "(without⏎quotes)") son el ajuste de línea del recuadro de la memoria. Se unen. El resto del texto, incluidas las líneas en blanco, se copia tal cual.

**D-S1-7. Budget forcing.**
- El delimitador de fin de pensamiento es `<|im_start|>answer` (B.4.5); §4.4 no lo nombra.
- "Wait" es opcional según el texto (L3151). Por defecto se añade.
- `num_ignore ∈ {0,2,4,6}`: la memoria da 2/4/6 (L3173), y 0 equivale a no forzar.
- Las cadenas de continuación rotatorias son un **añadido** (la memoria solo probó "Wait" y lo sugiere como trabajo futuro, L3206). Valor por defecto `["Wait"]`.
- Los topes de los puntos de bajo presupuesto de la Fig. 4.5a no se especifican. Se configuran y el tope usado se registra.
- Recuento de tokens de pensamiento: tokens generados entre los delimitadores `think` y `answer`, contados con el tokenizador del modelo.

**D-S1-8. Línea base paralela (Fig. 4.5b).** Se ejecuta sobre **Qwen2.5-32B-Instruct base** (no s1), en **GPQA Diamond**, con 64 muestras a temperatura 1 y voto sobre {2, 4, 8, 16, 32, 64}. El prompt no lo especificaba; la config `paper` lo fija así.

**D-S1-9. Determinismo (C.3).** La memoria dice "full precision" (L7189); se implementa como `eval.dtype=float32` en la evaluación final `paper`. Fijar en la config el *batch size*, las continuaciones y el paralelismo tensorial es un **añadido** coherente con C.3.

**D-S1-10. Números de referencia inconsistentes entre sí.**

| Fuente | AIME24 | MATH500 | GPQA |
|---|---|---|---|
| Tabla 3.1 | 50,0 | 92,6 | 59,6 |
| Tabla B.11 (fila s1K) | 50,0 | 93,0 | 57,6 |
| Mejores puntos de la Fig. 4.4 | 56,7 | 93,2 | 59,6 |

El texto dice que budget forcing lleva AIME24 de 50 % a 57 % (L3196). `references.yaml` guarda cada valor con su ubicación exacta, sin elegir uno.

**D-S1-11. GPQA 348 "sin Diamond"** se deduce de la descontaminación (L5693, L5901). El cargador usa `gpqa_extended` menos `gpqa_diamond`, como el código oficial.

**D-S1-12. AIME.** "Estas 90 preguntas" (L5827) = AIME 2022–2023 (60) + AIME24 (30). El cargador de AIME filtra a 1983–2021.

**D-S1-13. Descontaminación.** "Más de 8-gramas de solapamiento" (L5901) se implementa como: excluir la pregunta si comparte algún 8-grama normalizado con alguna pregunta de MATH500, GPQA Diamond o AIME24 (`n` configurable). La memoria no da el método de deduplicación: se hace exacta sobre texto normalizado más MinHash opcional.

### 3.3 SBP (§3.2–3.7, Ap. B.1–B.3)

**Confirmado.**
- *Batch* 2.048 × 4.096 = 8M tokens/paso; coseno con 5 % de warmup; **lr pico 1e-2 con decaimiento a 5e-5** (L2363–2366, literal); mismos hiperparámetros para línea base, oráculo y SBP.
- Datos: `Zyphra/dclm-dedup` (769B) → 582M documentos / 482B tokens.
- `D_pretrain`: 10B tokens (12M documentos) o 50B tokens (60M documentos).
- Tabla B.9 completa (transcrita en `verification/sbp.md` §b).
- Fig. B.1: 1.024 fragmentos de claves, 32 de valores, √N hojas, *salting*, top-200.
- α > 0,75; *shingles* de 13 tokens.
- *Synthesizer-tuning* con lr constante 5e-6 y 16M tokens/paso; síntesis con T = 1,0 y top-p 0,9.
- 75B sintéticos a escala 200B.

**D-SBP-1. Optimizador no especificado.** La memoria no da optimizador, betas, *weight decay*, *clipping* ni inicialización. Valores por defecto propios (estándar Llama), todos configurables:

| Parámetro | Valor |
|---|---|
| Optimizador | AdamW |
| β | (0,9; 0,95) |
| eps | 1e-8 |
| *weight decay* | 0,1 |
| *clip* | 1,0 |
| init | normal(0; 0,02) |
| `head_dim` | d/heads = 128 (se deduce de la tabla) |
| RMSNorm eps | 1e-5 |
| Embeddings | **no** atados (por defecto en Llama 3) |

**D-SBP-2. Oráculo a escala 1T.** (Ambigüedad) §3.4.2 dice "all 482B unique tokens" (L2356); B.3.1 dice "482B tokens repeated twice" (L5484), es decir 964B, que no llega a 1T. `CorpusMixture` resuelve el caso general: rellena el presupuesto de 1T con el pool de 482B, lo que da ≈ 2,07 repeticiones. El factor real se informa.

**D-SBP-3. Prompts y umbrales de *mideval* ausentes.** B.2.3 remite al "code repository" sin dar la URL (L5418). Tampoco están los prompts de Repetition, Pair-irrelevance ni Pair-copying, aunque §3.5.2 dice que están en B.2.3 (L2507), ni los de clasificación de conceptos y relaciones (Tablas B.2–B.4).
- Se diseñan prompts propios, versionados en `src/csia/sbp/analysis/prompts/`.
- Umbrales por defecto propios y configurables, calibrados contra los pares reales en la propia ejecución:

  | Métrica | Umbral |
  |---|---|
  | Pair-relevance | ≥ 0,5 |
  | Pair-novelty | ≥ 0,5 |
  | Non-repetition | ≥ 0,9 |

  **[REVISAR]**
- Tamaño de muestra por defecto: 200 en `paper` y 8 en `smoke`.
- Los dos prompts que **sí** están en la memoria se copian literalmente: el resumen y análisis de conceptos de B.2.1 (L5220–5272) y la detección de factualidad de B.2.2 (L5382–5410).

**D-SBP-4. Concepto latente.** La especificación inicial dice que se infiere de documentos reales. La memoria usa **ambos documentos**, doc1 (real) y doc2 (sintético), en el mismo prompt (L5220). Se sigue la memoria.

**D-SBP-5. Pair-novelty.** "Definido en §3.5.2", pero allí solo se define Pair-copying. Se implementa como `1 − Pair-copying`.

**D-SBP-6. Duplicate@1M.** La memoria lo llama "fraction of unique documents (Jaccard 0.6)" (L2491) pero lo trata como métrica en la que menos es mejor. Se implementa como la **fracción de documentos con al menos un casi-duplicado** (MinHash-LSH, Jaccard ≥ 0,6) entre hasta 1M documentos, e informa también la fracción de únicos. Usar MinHash es un **añadido**: la memoria dice "rule-based filtering".

**D-SBP-7. Normalización de la perplejidad.** No se especifica, y hay una inconsistencia: OpenWebText2 da 5,74 en la Tabla 3.2, pero la pérdida de ~2,45 de la Fig. 3.3 implica exp(2,45) ≈ 11,6.
- Por defecto: perplejidad por token con el tokenizador propio.
- Opción: bits por byte.
- El informe indica siempre la normalización. Los valores absolutos de referencia solo se comparan en términos de Δ.

**D-SBP-8. Alcance de "sin destilación".** El *embedder* externo (Qwen3-Embedding-0.6B) forma parte del bucle de datos, y la memoria lo reconoce como salvedad (L2756–2767). El validador rechaza **generadores** externos, pero admite el *embedder* y los jueces de `analysis.*`.

**D-SBP-9. Mezclas a escala 1T.** 125B sintéticos (3B) y 250B (6B). El prompt los omitía; van a las configs `paper`. El barrido es {0, 125, 250}B.

**D-SBP-10. Añadidos del prompt** que no están en la memoria y se mantienen como decisión propia configurable:
- `ftfy` (la memoria dice "fixing malformed Unicode");
- tokenizador entrenado sobre `D_pretrain`;
- separador `<sep>`;
- `lm-evaluation-harness` para SBP;
- FAISS como ANN por defecto;
- RMSNorm y SwiGLU, implícitos en "arquitectura Llama 3".

El número de pasos de *synthesizer-tuning* no se especifica: por defecto, 1 época sobre `D_ST`, con varios *checkpoints* y Pair-novelty medida en cada uno.

**D-SBP-11. Porcentajes globales inconsistentes.** Se cita "≈43 %" (Tabla 3.2), "42 %" (200B), "48 %" (1T-3B) y "hasta 60 %" (introducción). En referencias se guarda cada uno con su ubicación. El coste de "155M CPU hours" (L4902) parece una errata y no afecta a la implementación.

### 3.4 Investigador automático (§4.1–4.3, §4.5–4.6, Ap. C.1–C.2)

**Confirmado.**
- El formato de idea `[Experiment]` / `[Code Changes]` es exacto.
- Diffs unificados multi-fichero.
- 10 diffs en paralelo por idea, ≤ 2 auto-revisiones, primer diff que aplica.
- N = 50 (GRPO) y N = 80 (nanoGPT); a₁ = 50 % en la época 1.
- Línea base GRPO 0,480; nanoGPT con 25 min fijos y objetivo 3,28; 35,9 → 19,7 min.
- RL: Qwen3-30B-A3B vía Tinker, *batch* de prompts 1, grupo 256/128, salida máxima 8.192, recompensa 0 si falla.
- La memoria **no** incluye prompts del ideador, del ejecutor ni del clasificador: hay que diseñarlos.

**D-RES-2. `value` de nanoGPT = 1/pérdida.** (Discrepancia) La memoria dice "we define value(idea) = 1/(validation loss) for the search and RL experiments" (L2959–2962); la especificación inicial dice "value = pérdida de validación". Se sigue la memoria: todo método de búsqueda **maximiza** `value`. Los informes muestran además la pérdida. La pérdida de la línea base de nanoGPT es **3,255** (pie de la Fig. 4.3, L3063), así que β = 1/3,255. El prompt omitía este dato.

**D-RES-3. Algoritmo 1 literal.** (Discrepancia menor)
- `D⁺ = {(i, r) : r > β}`, estricto y en un solo sentido, gracias a D-RES-2.
- `N_exp = ⌊(a/100)·N⌋` (el suelo faltaba en la especificación inicial).
- Si `D⁺ = ∅`, toda la época es exploración (decisión propia; la memoria no lo dice).
- Transcripción en `verification/researcher.md` §b.

**D-RES-4. Número de épocas.** (Ambigüedad) "Ten search epochs" (L2874), pero la Fig. 4.6 recorre las épocas 0–9 y la Tabla 4.2 suma 500/800 ideas, es decir, 10 lotes **incluido** `D₀`. La config usa `search.num_batches = 10` (lotes totales, incluido el inicial), lo que equivale a T = 9 en la indexación del Algoritmo 1. Con el T = 10 del prompt saldrían 11 lotes.

**D-RES-5. Calendario de recocido.** (Ambigüedad) La memoria solo dice que empieza en 50 % en la época 1 y que la explotación crece "gradualmente" (L3306). El tope del 90 % y la forma lineal/coseno del prompt son añadidos.
- Por defecto, el calendario escalonado `a(t) = min(50 + 10·⌊t/2⌋, 80)`, observado en el código oficial (la fórmula no está en la memoria; ver §2).
- Alternativas configurables: `linear`, `cosine`, `constant`, con tope configurable.

**D-RES-6. Presupuesto de tiempo de GRPO.** La memoria dice "fixed training wall-clock time budget" (L2984) sin dar el valor; el único indicio es `timeout 2h` en el `run_job.sh` listado (L7030). Por defecto, `env.grpo.time_budget = 2h` como tope duro. **[REVISAR]**

**D-RES-7. "Validación" de GRPO.** El código listado evalúa sobre `../MATH/test.jsonl` (L6994). Se sigue así; el fichero de evaluación es configurable.

**D-RES-8. Qué se protege en nanoGPT.** (Importante para la seguridad del ejecutor)
- En la memoria, el lanzador (`run_job.sh`, con hiperparámetros) es **editable**. También lo es la llamada a validación dentro del *script* de entrenamiento: la mejor idea de nanoGPT cambia a pesos EMA antes de validar y los restaura después (L6265–6270).
- Lo que se protege son los **hiperparámetros de evaluación** y la **función de inferencia token a token**.
- Diseño:
  1. El candidato entrena y exporta sus pesos finales (los que elija, p. ej. EMA).
  2. Un **evaluador protegido**, montado en solo lectura fuera del árbol y con hash verificado, calcula la métrica en un proceso aparte con hiperparámetros congelados y la inferencia token a token.
  3. El `run.sh` editable lo lanza un *harness* protegido que impone el *timeout* y los límites.

  `eval.sh` y los datos de validación siguen protegidos.
- Riesgo residual: el evaluador importa la clase del modelo del candidato y, por tanto, ejecuta su código. Se documentará en `SECURITY.md` (Fase 5), junto con una mitigación por detección de valores atípicos.

**D-RES-9. Renderizado del código base con números de línea.** Las ideas citan líneas exactas ("line 91", "lines 408–414"; L6040, L6215), lo que sugiere que el modelo veía números de línea. Por defecto `render_codebase(line_numbers=True)`, configurable.

**D-RES-10. "Primer diff que aplica".** El orden no se especifica. Se usa el **índice de muestra**, que es determinista y reproducible, no el orden de llegada.

**D-RES-11. Sin *feedback* de errores de ejecución.** Solo los fallos de `patch` vuelven al LLM ejecutor (L3019). El entorno de ejecución **no permite instalar paquetes** (L6012), así que el *sandbox* no tiene red y las dependencias están fijadas en la imagen.

**D-RES-12. Métricas.**
- Tasa de finalización = fracción de ideas con resultado válido y no nulo (L3072).
- La Fig. 4.6 representa el **máximo por época**; se registra también el mejor acumulado.

**D-RES-13. No especificado en la memoria** (valores por defecto propios, configurables):

| Parámetro | Valor por defecto | Nota |
|---|---|---|
| Temperatura del ideador | 1,0 | como el código oficial |
| Ideas por llamada | 10 | |
| Presupuesto de pensamiento | — | lo fija el *backend* |
| Contexto máximo de `SubsampleToContext` | 100k tokens | |
| ¿Mostrar puntuaciones en los prompts? | sí en `ExploitVariants`, no en `ExploreNovel` | |
| Modelo juez | — | |
| Ejecutor durante RL | — | |
| lr / KL / LoRA de RL | — | |
| GPU de las ejecuciones de búsqueda | — | |

**D-RES-14. Inconsistencias de C.2.** La Fig. C.1 y el texto de C.2.2 no coinciden: el texto dice 0,253→0,343 (GRPO) y 0,194→0,246 (nanoGPT); la figura muestra ~0,277→0,360 y un eje 0,2875–0,3057. Además, C.2.2 promete un análisis que no aparece. En referencias se guardan ambas versiones.

**D-RES-15. Modelos evaluados en la memoria:** Claude-4.5-Opus, Claude-4.5-Sonnet, GPT-5 y "Gemini 3" (solo en la Fig. 4.3, sin variante). La búsqueda es **autoejecución** (ideador = ejecutor); la comparación con best-of-N usa GPT-5 en nanoGPT. Nada de esto se fija en el código.

---

## 4. Identificadores de datos y modelos

Estado "código oficial" = el ID aparece en el código de un repositorio oficial; no está verificado en el Hub (D-ENV-2).

### 4.1 EntiGraph
| Recurso | ID / URL | Procedencia | Estado |
|---|---|---|---|
| QuALITY v1.0.1 | `github.com/nyu-mll/quality` → `data/v1.0.1/QuALITY.v1.0.1.zip` (y `.htmlstripped.*`) | README oficial; SCP usa `QuALITY.v1.0.1.htmlstripped.{train,dev}` | **verificado** (GitHub) |
| sQuALITY | `github.com/nyu-mll/SQuALITY` | README oficial | **verificado** (GitHub) |
| Corpus EntiGraph publicado | `zitongyang/entigraph-quality-corpus` (dataset) | README de SCP | código oficial |
| Pesos EntiGraph CPT | `zitongyang/llama-3-8b-entigraph-quality` | README de SCP | código oficial |
| RedPajama (replay) | `togethercomputer/RedPajama-Data-1T-Sample` | `data/tokenize_redpj.py` de SCP | código oficial |
| UltraChat | `HuggingFaceH4/ultrachat_200k` | `data/tokenize_instruct.py` de SCP | código oficial |
| Llama 3 8B Base | `meta-llama/Meta-Llama-3-8B` (acceso restringido) | SCP | código oficial |
| Plantilla de chat | `meta-llama/Meta-Llama-3.1-8B-Instruct` (ahora `meta-llama/Llama-3.1-8B-Instruct`) | SCP | código oficial |
| Coursera (L-Eval) | `github.com/OpenLMLab/LEval` → `LEval-data/Closed-ended-tasks/coursera.jsonl` | memoria (An et al., 2023) + árbol del repo | **verificado** (GitHub). El repo es **GPL-3.0**: solo se descargan los datos en tiempo de ejecución, no se toma código. |
| Embeddings del RAG | OpenAI `text-embedding-3-large` | L4101 | API |
| *Reranker* del RAG | Cohere `rerank-english-v3.0` | L4124 | API |
| Maestro EntiGraph | `gpt-4-turbo` (generación del 19-08-2024) | Cap. 2 | API |

### 4.2 s1 (fuentes de la colección de 59K, según `simplescaling/s1/data/collect_data.py`)
| Fuente (Tabla B.13) | ID de HF |
|---|---|
| NuminaMATH | `AI-MO/NuminaMath-CoT` |
| MATH | `simplescaling/openaimath` |
| OlympicArena | `GAIR/OlympicArena` (varias configs) |
| OmniMath | `KbsdJames/Omni-MATH` |
| AGIEval | `baber/agieval` (varias configs; `math_agieval` filtrado a `level == 5`) |
| crucigramas | `0xharib/xword1` |
| OlympiadBench | `Hothan/OlympiadBench` |
| AIME 1983–2021 | `qq8933/AIME_1983_2024` (filtrado por año; `data/add_aime.py`) |
| TheoremQA | `TIGER-Lab/TheoremQA` |
| USACO | `codegenning/usacobench_formatted` |
| JEEBench | `daman1209arora/jeebench` |
| GPQA (sin Diamond) | `Idavidrein/gpqa` config `gpqa_extended`, menos `gpqa_diamond` (acceso restringido) |
| SciEval | `OpenDFM/SciEval` |
| LiveCodeBench | `livecodebench/code_generation_lite` (`version_tag`) |
| s1-prob | `simplescaling/s1-prob` (o fichero local del usuario) |
| s1-teasers | `simplescaling/s1-teasers` (o fichero local del usuario) |
| Publicados | `simplescaling/s1K`, `simplescaling/s1K-1.1`, `simplescaling/data_ablation_full59K` (por confirmar), `simplescaling/s50K` (resultado de `push_to_hub`) |
| Evaluación | **Confirmado en las tareas oficiales del arnés de evaluación (Fase 3):** AIME24 `simplescaling/aime24_nofigures` (y `_figures`); MATH500 `simplescaling/openaimath` (split test); GPQA Diamond `Idavidrein/gpqa:gpqa_diamond`, opciones barajadas con semilla 0. `AI-MO/aimo-validation-aime` es el conjunto de desarrollo (AIME 2022–2024, 90 problemas) |

### 4.3 SBP
| Recurso | ID | Procedencia | Estado |
|---|---|---|---|
| Pool de documentos | `Zyphra/dclm-dedup` | bibliografía de la memoria (URL explícita) | memoria |
| *Embedder* | `Qwen/Qwen3-Embedding-0.6B` (la memoria lo llama "Qwen3-Embedding-0.6B" y "Qwen3-0.6B-Embedding") | memoria, sin ID de HF | memoria |
| OpenWebText2 | `github.com/EleutherAI/openwebtext2` (MIT); la memoria cita GPT-2 sin ID | GitHub | **verificado** (GitHub). Se lee de un fichero local (`eval.owt2_path`, D-SBP-19) |
| LAMBADA, ARC-C/E, SciQ, Winogrande, TriviaQA, WebQS | tareas de `lm-eval`: `lambada_openai`, `arc_challenge`, `arc_easy`, `sciq`, `winogrande`, `triviaqa`, `webqs` | decisión propia (D-SBP-10) | implementado (`eval/qa_harness.py`); sin ejecutar (lm-eval no instalado, sin HF) |
| MMLU (perplejidad 5-shot) | `cais/mmlu` | decisión propia | implementado (`eval/mmlu_ppl.py`, fichero local o Hub); sin ejecutar (D-ENV-2) |
| Corpus `smoke`/`dev` | `smoke`: corpus temático generado (D-SBP-20). `dev`: muestra de `Zyphra/dclm-dedup` (`max_pool_docs`) | la especificación inicial (TinyStories/FineWeb-Edu como ejemplo) | `smoke` verificado; `dev` sin ejecutar (D-ENV-2) |

Hardware usado en la memoria: TPU v5p para el preentrenamiento (11K / 59K / 265K horas v5p), NVIDIA B200 para la síntesis y CPU para la búsqueda ANN.

### 4.4 Researcher
| Recurso | ID | Procedencia |
|---|---|---|
| Modelo del entorno GRPO | `Qwen/Qwen2.5-Math-1.5B` | código listado en la memoria (L6494) |
| Datos del entorno GRPO | MATH (Hendrycks et al.) como `MATH/{train,test}.jsonl` | código listado en la memoria |
| Datos del entorno nanoGPT | FineWeb (`HuggingFaceFW/fineweb`, tokenizado GPT-2) | memoria + modded-nanogpt |
| Base de RL | `Qwen/Qwen3-30B-A3B` (vía Tinker) | Ap. C.2 |
| Trayectorias publicadas | `codasci/search_es_{pre,post}_{claude_4_5_opus,claude_4_5_sonnet,gpt5}` | README del repo oficial (sin licencia, solo consulta) |
| Modelos de la memoria | Claude-4.5-Opus, Claude-4.5-Sonnet, GPT-5, Gemini 3, Qwen3-235B-A22B, Kimi-K2-Thinking | Cap. 4 (configurables, no fijados) |

---

## 5. Decisiones de implementación de `csia.core` (Fase 1)

**D-LLM-1. Sin parámetros de muestreo en el backend de Anthropic.**
El SDK `anthropic` ≥ 2.0 envía la versión de API `2026-10-21`, que rechaza `temperature`, `top_p` y `top_k` con un 400 en todos los modelos, incluso con su valor por defecto. En consecuencia:
- `AnthropicBackend` nunca los envía. Si la config pide un valor distinto del por defecto, se avisa una vez en el log. Las peticiones muestrean con los valores por defecto de la API (temperatura 1,0), que coincide con lo que usa la memoria para la generación sintética (§2.4.1, Ap. A.3).
- Cuando la memoria pide otra temperatura (por ejemplo, la malla de temperaturas del RAG, Ap. A.4, o la decodificación *greedy* de s1), esa temperatura solo se puede reproducir con los *backends* `openai`/`openai_compatible` (vLLM local) o con modelos locales vía `core.infer`.
- `seed` tampoco existe en la API de Anthropic. Se conserva en la clave de caché para distinguir muestras.

**D-LLM-2. *Fallbacks* de rechazo en Anthropic.**
Para los modelos que lo admiten (`claude-opus-5-5`, `claude-opus-5`, `claude-sonnet-5-5`, `claude-fable-5-x`) se activan por defecto los *fallbacks* del servidor (`fallbacks: "default"`), siguiendo la recomendación del SDK. El modelo que realmente sirve cada respuesta se registra en `Completion.model` y entra en la contabilidad de costes.

Para experimentos donde la identidad del juez o del generador importa, se puede fijar `llm.fallbacks: false`.

**D-LLM-3. Caché, reintentos y presupuesto.**
- La clave de caché es el sha256 del JSON canónico de (backend, modelo, sistema, mensajes, `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `sample_index`). `sample_index` permite tener 64 muestras distintas del mismo prompt.
- Los reintentos los gestiona `LLMClient` con tenacity (*backoff* exponencial con *jitter*), y se desactivan los del SDK para no duplicarlos.
- El presupuesto reserva `entrada estimada + max_tokens` antes de cada llamada y consolida el uso real después.
- Al agotarse, no se despachan peticiones nuevas; las que están en vuelo terminan y se cachean, y `batch()` devuelve resultados parciales.
- Un presupuesto en USD rechaza modelos sin precio en `configs/core/pricing.yaml` (precios de Anthropic a 2026-11-03).

**D-CORE-1. Flotantes en YAML.**
PyYAML (YAML 1.1) lee `1e-5` como cadena. Toda la carga de configuración usa `yaml_load`, que acepta la notación científica de YAML 1.2, porque los hiperparámetros de la memoria se escriben así (`5e-6`, `1e-2`, `5e-5`).

**D-CORE-2. Entrenador.**
- **Plan de mezcla precalculado.** La secuencia de fuentes por paso (moneda por lote o por ejemplo) se calcula entera al inicio con una semilla derivada. Así se conoce el número exacto de pasos que necesita el *schedule*, y para reanudar basta con el número de paso.
- **Presupuesto `epochs`.** Se detiene en el lote que completa la última época de la fuente principal (p. ej. 2 épocas de EntiGraph). Las fuentes de *replay* se consumen según la moneda.
- **Acumulación de gradiente explícita.** Se usa `no_sync` en los micro-lotes intermedios, y cada micro-lote se pondera por su fracción de tokens supervisados. Así el gradiente equivale a la media por token del lote completo de cada proceso.
- **Scheduler fuera de `accelerate.prepare`.** `accelerate` avanzaría el *scheduler* una vez por proceso; aquí se avanza una vez por paso de optimizador y se guarda con `register_for_checkpointing`.
- **Optimizador.** AdamW, sin *weight decay* en sesgos ni normas (configurable).
- **Reanudación exacta.** Lo verifica un test: interrumpir en el paso 5 y reanudar da las mismas pérdidas que la ejecución continua.
- **Tokens vistos.** Se cuentan los tokens de entrada que no son de relleno (máscara de atención), por fuente.

**D-CORE-3. Inferencia y vLLM.**
- `HFGenerator` implementa las cadenas de parada por secuencia, los procesadores de logits (p. ej. `ForbidTokensProcessor`) y la semilla.
- `VLLMGenerator` está escrito pero **no se ha probado** en esta máquina, que no tiene GPU. Los motores recientes de vLLM no admiten procesadores de logits por petición, así que con vLLM el *budget forcing* usará la estrategia `stop_and_trim` (Fase 3).

**D-CORE-4. Directorio de ejecución.**
El `run_id` por defecto es `<nombre>-<hash de la config>`. Así, repetir la misma config cae en el mismo directorio y `--resume` continúa donde se quedó. Junto a cada ejecución se guardan `config.resolved.yaml`, `manifest.json` (git, versiones, hardware y semilla) y `metrics.jsonl`.

**D-CORE-5. Piezas aplazadas a la Fase 2.**
`core.jobs` (lanzador local/Slurm/K8s) y `core.pipeline` (etapas con marcadores `_SUCCESS`, `--resume` y `--dry-run` por etapa) se implementan en la Fase 2, que es la primera que los necesita: malla de escalado y pipeline de EntiGraph. No se han dejado *stubs*.

**D-CORE-6. Tests sin red.**
`tests/conftest.py` hace estas cuatro cosas:
- bloquea `socket.connect` y la resolución DNS hacia hosts no locales;
- fija `CSIA_FORBID_REAL_LLM=1`, de modo que construir un *backend* real es un error;
- pone las librerías de HF en modo *offline*;
- salta los tests `gpu` sin CUDA y los `posix_only` en Windows.

**D-CORE-7. Planificador propio e instantáneas en el `Trainer` (Fase 4).**
- `Trainer(plan=…)` acepta cualquier objeto que cumpla el protocolo `StepPlanner` (`names`, `total_steps`, `step(i)`, `epochs_seen(i)`). `MixturePlan` sigue siendo el valor por defecto. SBP lo usa para su flujo de cómputo igualado (D-SBP-13).
- `train.snapshot_every` exporta un modelo cargable en `snapshots/step-XXXXXXX/` (con `snapshot.json` y los tokens vistos). Sirve para medir Pair-novelty por *checkpoint* del sintetizador (Ap. B.1.1) y para las curvas de pérdida frente a cómputo (Fig. 3.3). Los *checkpoints* de reanudación (`checkpoint_every`) no cambian.

**D-CORE-8. Una etapa que se vuelve a ejecutar empieza con su directorio vacío (Fase 4).**
Hasta la Fase 3, `core.pipeline` reutilizaba el directorio de la etapa. Tras un cambio de config (o con `--no-resume`), el `Trainer` habría reanudado desde *checkpoints* de otra configuración, y los escritores de datos fallaban al encontrar un conjunto ya terminado.
- **Regla.** Si la etapa se ejecuta por cualquier motivo distinto de "not run yet" (config cambiada, etapa anterior re-ejecutada o `--no-resume`), su directorio se borra antes.
- **Excepción.** Una etapa interrumpida ("not run yet": nunca llegó a escribir `_SUCCESS`) conserva sus ficheros, para que el `Trainer` y los *ledgers* reanuden.
- **Caché de LLM.** Está en `./cache`, fuera del directorio de ejecución, así que no se vuelve a pagar por llamadas ya hechas.

---

## 6. Decisiones de implementación de EntiGraph (Fase 2)

**D-EG-11. Coursera Exam QA.**
El fichero de L-Eval (`coursera.jsonl`, GitHub; el repositorio es GPL-3.0, así que solo se descargan los datos) trae 15 transcripciones y 172 preguntas, con las opciones dentro del enunciado y respuestas como `BD`. No trae título, autor ni año. Decisiones:
- título = primera línea de la transcripción; autor = "Coursera"; año vacío;
- contextualización propia: `In the context of the lecture "<título>" from Coursera, <pregunta> There may be more than one correct choice.`;
- se reutiliza el prompt 5-shot de QuALITY (la memoria no describe el de Coursera);
- cadenas de parada con todos los subconjuntos ordenados de letras (`generate_all_answer_strings` del código oficial), y la muestra es correcta solo si el **conjunto** de letras coincide;
- en las 172 preguntas reales hay siempre 4 opciones, aunque la memoria dice que el número varía (L1632).

**D-EG-12. El modelo de juguete y la Fig. A.3.**
- El texto (L1763) y la demostración del Teorema 1 (L4166–4170, q_ij independiente de t) hacen el BFS sobre **M₀**.
- Al digitalizar la Fig. A.3, su forma no cuadra con ese procedimiento: en t = 1000, BFS sobre M₀ da 0,20–0,24 frente a ≈ 0,15 en la figura. Sí cuadra (RMS ≈ 0,004) con BFS sobre el grafo **actual M_{t−1}**.
- Por defecto se sigue el texto (`bfs_graph="M0"`); `bfs_graph="current"` reproduce la figura. Un test fija ambos comportamientos.
- Fuente: el agente de teoría, con la figura vectorial; verificado por mí sobre el texto de la memoria.

**D-EG-13. Meseta del modelo de juguete.**
Con V finito, la meseta es |R|/(V(V−1)), donde R son los pares alcanzables en M₀, y no `p + C_λ`. Como D_source ⊂ R, `p + C_λ` cuenta dos veces los pares fuente; la constante general C de la memoria (L4364) hace lo mismo. `exact_accuracy` usa C = |R∖D_source|/(V(V−1)). En 200 grafos, la media de |R|/(V(V−1)) es 0,8849 (≈ C_λ). Valores de control recalculados (V = 100, p = 0,03): ρ = 0,0595202, C_λ = 0,8845022, C_UB(ε = 0,1) = 0,9995342.

**D-EG-14. El corpus publicado incluye el resumen.**
El código oficial (`data/entigraph.py`) añade el resumen del paso 1 al fichero de cada documento; la memoria dice que el corpus son solo las salidas del paso 2 (L1296). Manda la memoria (`include_summary: false`, D-EG-2). Con `--use-released-corpus` (`synth.method=released`) se carga lo publicado tal cual, y el informe lo indica.

**D-EG-15. Malla de escalado por tokens.**
El código oficial submuestrea por **proporción** (`subsample_ratio`); aquí se submuestrea por **número de tokens** sintéticos (`synth.subsample_tokens`), sin reemplazo y con semilla, que es la unidad del eje x de la Fig. 2.2. El recuento usa la estimación de 4 caracteres por token; el informe da también los tokens empaquetados con el tokenizador real. El ajuste de mezcla de exponenciales (Ap. A.5.1) solo se hace con ≥ 7 puntos completados.

**D-EG-16. Optimizador del CPT `paper`.**
La memoria da lr 5e-6, warmup del 5 %, coseno, batch 16 y contexto 2048 (Ap. A.2), pero no el optimizador. Se toman del código oficial, que usa el `Trainer` de HF:
- AdamW con β = (0,9; 0,999) y eps = 1e-8;
- *weight decay* 0,01 (el `wd0.01` del nombre del *checkpoint*);
- coseno hasta 0, bf16 y FSDP;
- 1 secuencia por GPU, con acumulación de gradiente `bs/8`.

**D-EG-17. Modelo base en `smoke`.**
No hay un "Llama 3 8B Base" en CPU. El modelo diminuto aleatorio se preentrena unos pasos sobre el texto de *replay* (`base_pretrain`) antes del CPT, para que la comparación base/CPT tenga la misma estructura que en la memoria. En `dev`/`paper`, `model.pretrained` apunta al modelo real y esa etapa no hace nada.

**D-EG-18. Prompt de QA y parseo.**
- El bloque de la pregunta termina en `### Thought Process and Answer\nThought process:`, como `QuALITYQuestion.prompt` del código oficial.
- Una muestra es válida si y solo si se detuvo en `Answer: X.` + salto de línea; equivale a la regla de la memoria ("termina en `X.`").
- Las preguntas sin ninguna muestra válida cuentan como fallo, y el informe da la tasa de muestras inválidas y la de preguntas sin muestra válida.
- En `paper` se evalúa sobre las 4.609 preguntas (`split: all`), para ser comparable con la memoria. En `smoke`/`dev`, sobre el 90 % de test (D-EG-7); el JSONL por pregunta permite recalcular cualquier subconjunto.

**D-LLM-4. Tabla de precios en el paquete.**
`configs/core/pricing.yaml` se mueve a `src/csia/core/llm/pricing.yaml` y es la tabla por defecto (`cost.pricing_file: null`). Así la estimación de coste funciona desde cualquier directorio de trabajo; antes, fuera de la raíz del repo, el coste salía "desconocido" y se exigía `--yes`. El *backend* `mock` tiene siempre precio 0.

No se incluye el precio de `gpt-4-turbo` (el generador de la memoria) porque no lo he podido verificar. Con la config `quality_paper.yaml` y un presupuesto en USD, la ejecución se niega con un mensaje claro hasta que se añada su precio a la tabla.

**D-EG-19. Normalización de la métrica de resúmenes (Fig. 2.3).**
La memoria dice "normalize by the corresponding count from the human summary … report the average of these normalized metrics" (L4751–4752). Se implementa así:
- media por artículo de `n_falsas(modelo) / n_falsas(humano)` y de `n_salientes(modelo) / n_salientes(humano)`, por separado para los prompts corto y largo;
- también se calcula siempre el cociente de totales (`aggregation` elige cuál es el titular);
- IC por *bootstrap* sobre la media de cocientes (la figura tiene barras de error, pero no dice cómo se calcularon).

La memoria no dice qué hacer cuando el resumen humano tiene **0 afirmaciones falsas**, que será frecuente. La política es configurable (`zero_human_count`):
- `skip` (por defecto): el artículo se excluye de esa métrica, y el informe da cuántos artículos entran;
- `floor_one`: divide por max(n, 1);
- `add_one`: usa (m + 1)/(h + 1).

**[REVISAR]** El valor por defecto `skip` hace que la métrica de falsas se calcule sobre un subconjunto.

**D-EG-20. Resúmenes humanos de sQuALITY.**
- Versión v1.3; pregunta del argumento ("What is the plot of the story?"); primera respuesta.
- Evidencia: el "Human summary" de *Cosmic Yo-Yo* de la memoria (L4773) coincide palabra por palabra con esa respuesta en `train.jsonl` de sQuALITY v1.3. Lo comprobó el agente con los datos descargados; aquí no se versiona nada.
- sQuALITY no trae títulos. Se empareja una historia con un artículo cuando una de sus 40 primeras líneas no vacías coincide con el título normalizado; las colisiones se desambiguan por el apellido del autor.
- Sobre los datos reales casan **75 de 127 historias**, las mismas cuyo `passage_id` es un `article_id` de QuALITY, sin falsos positivos. **Solo 75 de los 265 artículos** son evaluables; la memoria no dice qué subconjunto usó.

**D-EG-21. Prompts del juez de resúmenes.**
- El repositorio oficial no publica prompts de juez ni código de resúmenes (revisado el árbol completo).
- Diseño propio, versionado en `src/csia/entigraph/prompts/summary_{claims,truth,salience}_v1.txt`:
  - afirmaciones atómicas al estilo FActScore;
  - veredicto de verdad con el artículo y la lista numerada de afirmaciones en una sola petición (L4747–4748);
  - saliencia en una petición aparte, solo sobre las afirmaciones verdaderas, con las definiciones de la memoria (L4749–4750);
  - salida JSON con una frase de justificación.
- Un cambio de redacción implica un fichero `_v2`, nunca editar el existente.

**D-EG-22. Muestreo de los resúmenes.**
No especificado en la memoria. Los valores por defecto salen de `interactive.py` del código oficial:
- temperatura 0,1;
- `max_tokens` 2000;
- plantilla de chat del modelo;
- sin *system prompt* por defecto (configurable).

**D-EG-23. Protocolo de RAG.**
- El código oficial evalúa el RAG sobre `QuALITY('all')` sin split de validación. Aquí la malla (`chunk_size` × top-k × orden × temperatura) se ajusta en validación (D-EG-7) y se informa en test; las 4.609 preguntas se recomponen como validación con el mejor ajuste más test, sin volver a muestrear.
- Los empates en la malla los gana el primer punto en orden.
- La temperatura del Oracle RAG también se ajusta en validación.
- Recall@8 se calcula en test con el `chunk_size` elegido, y además por `chunk_size` sobre todas las preguntas.
- La caché de *rerank* va por texto de consulta, como en el código oficial, y se invalida con una huella de la lista de fragmentos.

**D-EG-24. Troceado de texto.**
`recursive_split` reimplementa el algoritmo de `RecursiveCharacterTextSplitter` de `langchain-text-splitters` 0.2.0, la versión fijada por el código oficial:
- separadores: doble salto de línea, salto de línea, espacio y cadena vacía;
- separador conservado al inicio de cada trozo;
- extremos recortados;
- comparación estricta `< chunk_size`.

No se añade LangChain como dependencia. Los casos de test se derivaron a mano del código fuente de LangChain (MIT; ver NOTICE).

---

## 7. Decisiones de implementación de s1 (Fase 3)

**D-S1-14. Trazas del maestro.**
La memoria usó `gemini-2.0-flash-thinking-exp-1219`, cuya API devolvía el razonamiento en bruto. Los modelos alojados actuales (Claude, GPT, Gemini) devuelven el razonamiento resumido o no lo devuelven, así que no sirven para generar trazas. Consecuencias:
- `paper` parte del pool **publicado de 59K** (`simplescaling/data_ablation_full59K`, con sus trazas originales) y aplica encima los filtros, el Algoritmo 2, el SFT y la evaluación. Es más fiel a la memoria que regenerar las trazas con otro maestro.
- Para generar trazas nuevas hace falta un modelo de pesos abiertos servido localmente (vLLM, `openai_compatible`) que escriba su razonamiento entre delimitadores (`<think>…</think>` por defecto, configurable).
- `smoke` usa un maestro simulado.

**D-S1-15. Extracción de respuestas.**
Las órdenes de evaluación oficiales (`eval/commands.sh`) usan `PROCESSOR=gpt-4o-mini`: un LLM extrae la respuesta final antes de comparar. La memoria no lo menciona. Se ofrecen dos modos:
- `rules` (por defecto en `smoke`/`dev`): `\boxed{}`, "Answer:", último entero o letra;
- `llm` (por defecto en `paper`, con `gpt-4o-mini`).

Los tests nunca llaman a la API real.

**D-S1-16. Formato de entrenamiento.**
Se sigue `data/tokenization.py` del código oficial con la plantilla de Qwen2.5:
- *system* por defecto de Qwen ("You are Qwen, created by Alibaba Cloud…");
- usuario = la pregunta;
- asistente = `<|im_start|>think\n` + traza + `\n<|im_start|>answer\n` + `Answer: ` + intento + `<|im_end|>`.

La pérdida cubre solo el contenido del asistente (`DataCollatorForCompletionOnlyLM` oficial), con `block_size` 32.768. El formato ChatML se construye explícitamente, sin `apply_chat_template`, para que sea idéntico con el tokenizador de Qwen y con el BPE local de `smoke`.

**D-S1-17. Detalles de *budget forcing*.**
Se sigue el README oficial:
- la fase de pensamiento se detiene en `<|im_start|>` o `<|im_end|>`;
- cada supresión añade "Wait" justo tras el texto, con al menos 1 token nuevo en la continuación (`min_tokens=1` oficial);
- el presupuesto máximo descuenta todo lo generado y los "Wait";
- sin tope máximo, la fase de pensamiento está limitada a 32.000 tokens (`MAX_TOKENS_THINKING` oficial);
- en una salida forzada se añade `\n<|im_start|>answer\n` y "Final Answer:" (la memoria dice "optionally").

La estrategia `logits_processor` (solo HF) prohíbe el delimitador hasta alcanzar el mínimo de tokens, sin insertar "Wait".

Las órdenes oficiales usan topes de 500, 1.000, 2.000, 4.000, 8.000 y 16.000 tokens y `thinking_n_ignore` 2/4/6; son la malla de `s1k_paper.yaml`.

**D-S1-18. Modelo del juez y del clasificador en `paper`.**
`claude-3-5-sonnet-20241022` (D-S1-1) puede estar retirado de la API. La config lo nombra porque es el de la memoria; si la API lo rechaza, hay que sustituirlo explícitamente, y el informe registra el modelo realmente usado (`Completion.model`).

**D-S1-19. Comprobación de solapamiento tras la selección.**
Etapa `overlap_check`: la memoria afirma que "None of the selected samples overlap with our final evaluation" (App. B.4.4). El pipeline lo verifica, y falla si no se cumple.

**D-S1-20. Fuentes y evaluación según el código oficial.**
Los cargadores replican los de `data/collect_data.py`: IDs de HF, campos y filtros (NuminaMath `aops_forum` + `numinamath_500`; OlympicArena solo en inglés y sin imágenes; AGIEval `math_agieval` de nivel 5; GPQA `extended` menos `diamond`; LiveCodeBench difíciles de `release_v1`–`v3`; muestreos de 1.000 crucigramas y 250 de SciEval). Las diferencias:
- **AIME.** Entrenamiento hasta 2021, según la Tabla B.13 (D-S1-12). El `add_aime.py` oficial llega a 2022; `max_year` es configurable. Las "90 preguntas" del pie de la Tabla B.13 son `AI-MO/aimo-validation-aime` (AIME 2022–2024).
- **Descontaminación.** La memoria la hace contra MATH500, GPQA Diamond y AIME24. El código oficial descontamina también contra LiveCodeBench `release_v4` y entre fuentes. Se sigue la memoria; la lista de benchmarks es configurable.
- **No reproducido:** la lista fija `TMP_QUESTIONS_TO_KEEP` del código oficial, unas decenas de preguntas.
- **Barajado de GPQA en entrenamiento.** El oficial usa un flujo aleatorio global que no es reproducible; aquí se usa una semilla por pregunta (42 + texto).
- **LiveCodeBench** usa un *script* de carga que `datasets` ≥ 4 ya no admite. Hay que darlo como fichero local (`data.local_files`).
- **Calificación.** Se toma el **último** "Answer:" (el oficial toma el primero). En AIME se recurre al último entero si no hay otra cosa. En GPQA se acepta también una letra final aislada. El oficial cuenta una respuesta GPQA no extraíble como "A"; aquí es opcional (`gpqa_fallback_letter`). Con `rule_first=True` el extractor LLM no se llama cuando las reglas ya dan acierto.

**D-S1-21. El cuaderno oficial de selección no es el Algoritmo 2.**
`data/filter.ipynb` del código oficial selecciona de otra forma: 700 elecciones uniformes, luego dominios ponderados por benchmark, y regex de calidad propias (`[asy]` salvo en AIME, `![Image]`, `p{i}.`). La memoria describe el Algoritmo 2. Se implementa el Algoritmo 2 (manda la memoria), y la diferencia queda anotada.

**D-S1-22. Reutilizar notas publicadas.**
El pool de 59K publicado trae ya las notas de Qwen2.5-7B/32B (`isqwen7bcorrect`, `isqwen32bcorrect`), la del maestro (`isgeminicorrect`), la longitud de la traza y el dominio (título MSC, que se mapea a su código). Las etapas de dificultad y dominios **solo** califican lo que falte. En `s1k_paper.yaml` los resolvedores se llaman igual que esas columnas (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-32B-Instruct`), así que no se vuelve a pagar por notas que ya existen.

---

## 8. Decisiones de implementación de SBP (Fase 4)

**D-SBP-12. Arquitectura: `Qwen3ForCausalLM` de `transformers`.**
La memoria pide "Llama 3 + QK-norm" (§3.4.1). El modelo `Qwen3` de `transformers` es exactamente eso: RMSNorm *pre-norm*, SwiGLU, GQA, RoPE y RMSNorm por cabeza sobre consultas y claves antes de RoPE (comprobado por introspección en transformers 5.22). Se instancia con las dimensiones de la Tabla B.9 en lugar de mantener una implementación paralela:
- los *checkpoints* son directorios `PreTrainedModel` estándar, que vLLM sirve;
- la atención usa SDPA;
- `head_dim` = 128 en 3B y 6B;
- sin *sliding window* ni sesgos;
- embeddings no atados (D-SBP-1);
- recuento analítico de parámetros (sin instanciar): 3B ≈ 2,89 × 10⁹ y 6B ≈ 6,88 × 10⁹ con embeddings no atados, coherente con `verification/sbp.md` §b.

Presets propios:

| Preset | Capas | d | Cabezas / KV | FFN | Parámetros (vocab 49.152) |
|---|---|---|---|---|---|
| `tiny` (`smoke`) | 2 | 128 | 4 / 2 | 352 | depende del vocabulario del *smoke* |
| `small` (`dev`) | 12 | 1.024 | 16 / 4 | 2.816 | ≈ 236M |

**D-SBP-13. Flujo de cómputo igualado (`CorpusMixture`).**
La memoria fija el cómputo por tokens vistos y prohíbe repetir documentos sintéticos (§3.4.2), pero no dice cómo se intercalan sintéticos y reales. Decisiones:
- **Pasos.** `⌊budget / tokens_por_paso⌋`, idénticos para las tres ramas. A escala 200B, 200 × 10⁹ / 8.388.608 da 23.841 pasos (199,99B tokens).
- **Bloques.** Las unidades son bloques de `seq_len` del flujo empaquetado (documentos concatenados con EOS), como en el preentrenamiento estándar. Cada bloque sintético se usa **como mucho una vez**, y si el *pool* sintético no alcanza, la ejecución falla.
- **Reales.** Se consumen por épocas, con una permutación con semilla distinta en cada época, así que ningún bloque real se repite más de una vez por encima de otro.
- **Intercalado.** El paso `s` lleva `⌊(s+1)·n_sint/pasos⌋ − ⌊s·n_sint/pasos⌋` ejemplos sintéticos, en posiciones con semilla. El reparto es uniforme a lo largo del entrenamiento, el plan es O(1) por paso y se reanuda con solo el número de paso.
- **Oráculo a 1T.** El mismo mecanismo rellena el presupuesto con el *pool* único; el factor de repetición resultante se informa (D-SBP-2).

**D-SBP-14. Orden de las etapas de datos.**
- **Orden.** El límite de 4.096 tokens se mide con el BPE propio, y ese BPE se entrena sobre el *pool* limpio. Por eso el orden es: limpiar el *pool* → entrenar el BPE con una muestra → filtrar por longitud y muestrear.
- **Muestreo uniforme sin reemplazo.** Cada documento recibe una clave aleatoria con semilla. D_pretrain es el prefijo, en orden de claves, que alcanza su objetivo de tokens.
- **Oráculo.** Es un prefijo más largo del mismo orden, de modo que **D_pretrain ⊂ oráculo**. La memoria no lo especifica.
- **Conjunto de validación.** Sale de los documentos siguientes, disjuntos de ambos, y sustituye a OpenWebText2 en `smoke`.
- **Formato.** Los subconjuntos se escriben en el orden del *pool* con IDs densos `0..N-1` (`{"id", "text", "pool_id"}`). El documento `i` del `.bin` empaquetado es el de ID `i`, y en eso se apoya el *synthesizer-tuning*.

**D-SBP-15. Detalles de *synthesizer-tuning* y síntesis.**
- **Secuencias.** `d1 <|sep|> d2 <eos>`, con pérdida en `d2` y en su EOS; `d1` y el separador llevan `-100`. Contexto de 8.192: si `d1` y `d2` suman más, se recortan los últimos tokens de `d2` (como mucho 2, porque cada documento tiene ≤ 4.096).
- **Lote.** Las secuencias se rellenan, no se empaquetan, así que los "16M tokens por paso" son el nominal `batch × contexto` = 2.048 × 8.192.
- **Duración.** 1 época sobre D_ST, con instantáneas para Pair-novelty (D-SBP-10).
- **Semillas `d1`.** Permutaciones sucesivas de D_pretrain: uniforme en el marginal y con menos repeticiones que un muestreo i.i.d. La memoria solo dice "uniformly at random".
- **Decodificación.** T = 1,0 y top-p = 0,9 (Ap. B.1.1). `max_new_tokens` = 4.096, como el límite de los documentos reales. Un documento cortado por longitud se conserva (la memoria no habla de truncados).
- **Filtro de repeticiones.** Sobre los IDs de tokens del propio sintetizador, k = 13; opcionalmente, sobre palabras normalizadas. Si nada pasa el filtro, la síntesis se detiene tras `max_attempts_factor` × los documentos esperados, para no entrar en un bucle infinito en *smoke*.

**D-SBP-16. Restricción de no destilación: dos comprobaciones.**
- **Estática.** `synth_tune.init_from` debe ser `baseline` y `generate.model` debe ser `synthesizer`; cualquier otro valor es un error antes de empezar. Los jueces LLM (`analysis.*`) y el *embedder* están permitidos (D-SBP-8).
- **En ejecución.** Cada modelo que entrena el pipeline lleva `sbp_provenance.json` con su papel (`baseline`, `oracle`, `sbp`, `synthesizer`) y el *hash* de D_pretrain. El *synthesizer-tuning* rechaza un modelo inicial que no sea la línea base de ese D_pretrain, y la síntesis rechaza un generador que no sea un sintetizador de ese D_pretrain.


**D-SBP-17. Emparejado: decisiones abiertas (Ap. B.1.1, Fig. B.1).**
- **Embeddings.** *Pooling* del último token: se añade EOS y se toma su estado de la última capa, según el artículo de Qwen3-Embedding (arXiv:2506.05176 §2) y el README de `QwenLM/Qwen3-Embedding`. Relleno a la izquierda, normalización L2 y documentos sin instrucción. `max_length` = 8.192 (el ejemplo del README). En `paper` se usa vLLM (§3.7.1); `transformers` es la alternativa en CPU.
- **"ScaNN con cuantización de 8 bits".** En FAISS, por defecto, es `IVF{⌈√N⌉},SQ8`: el árbol con √N hojas por fragmento de valores e int8. ScaNN (`.tree` + `score_brute_force(quantize=True)`) es opcional, solo en Linux, y está sin probar.
- **Búsqueda.** Hojas visitadas: ⌈√nlist⌉. Muestra de entrenamiento del árbol: 100K vectores. Fragmentos contiguos, con su número acotado por N.
- **Salting.** Cada trabajo (fragmento de claves × fragmento de valores) carga su propia copia del buscador serializado (`python -m csia.sbp.pairing.sharded`, lanzable con `core.jobs`). La versión en proceso comparte una copia de solo lectura, con el mismo resultado.
- **Agregación.** Top-200 por clave, fusionado de forma incremental; los empates se rompen por el ID menor. Se excluye la propia coincidencia del documento; la memoria no lo dice.
- **Umbral.** α estricto (`>` 0,75). Desactivados por defecto: el tope de pares por `d1` (que se aplicaría tras la deduplicación) y la eliminación de pares simétricos. (a, b) y (b, a) son ejemplos distintos de p(d2|d1).
- **SentencePiece.** La memoria no nombra el modelo. Se entrena un *unigram* sin red, de ≤ 32K piezas, sobre 100K documentos normalizados de D_pretrain; también se acepta un `.model`. La normalización añade NFKC.
- **Fig. B.2.** El histograma usa recuentos exactos, no la submuestra de 100K de la memoria. Muestreo de 1K pares por intervalo entre 0,3 y 1,0.

**D-SBP-18. Jueces, *mideval* y métricas de calidad: decisiones abiertas (§3.5.2, Ap. B.2).**
- **Prompts literales.** Los dos de la memoria (B.2.1 y B.2.2) se extrajeron con PyMuPDF del recuadro monoespaciado y coinciden palabra por palabra con `verification/sbp.md` (d). Detalles tipográficos:
  - se conservan las erratas ("LESS OR EQUAL TO", "seeks for advice", "express disapproval");
  - cada párrafo es una línea: los saltos del PDF son el ajuste del recuadro a 94 columnas;
  - el apóstrofo es ASCII.
- **Prompts diseñados** (`*_v1.txt`, D-SBP-3). Todos terminan en una línea de veredicto analizable; si no se puede analizar, se vuelve a muestrear con otro `sample_index`.
- **Medidas.** Pair-novelty tiene su propio prompt, con la redacción "differs substantively" de B.2.3, y se calcula como 1 − tasa de casi-duplicados. `novelty_prompt: pair_copying_v1.txt` da exactamente 1 − Pair-copying (D-SBP-5). Repetition y Non-repetition comparten prompt: una es el complemento de la otra.
- **Calibración del umbral de *mideval*** contra pares reales: `min(umbral, valor_real − margen)`, desactivada por defecto. Se añade `min_judged_fraction` = 0,5: la puerta falla si se pudo analizar menos de la mitad de los veredictos.
- **Non-factual.** Fracción de "False" sobre **todos** los documentos juzgados, incluidos los indefinidos, porque los valores de la Tabla B.5 (1,81 / 15,09 / 8,65) coinciden con los de la Tabla 3.3 (1,8 / 15,1 / 8,7). Las respuestas no analizables quedan fuera del denominador.
- **Duplicate@1M.** Se informa la cifra de D-SBP-6 y también `dedup_removed_fraction` (1 − *clusters*/N), la otra lectura de "fraction of unique documents". MinHash con 128 permutaciones sobre *shingles* de 5 palabras.
- **Conceptos** (B.2.1–B.2.4):
  - 1.000 pares por defecto (la memoria no da el número);
  - los clasificadores reciben el concepto y los dos resúmenes;
  - cada taxonomía son las 5 primeras categorías de la memoria, más los ejemplos del texto (Science; Theory, Symbol) y "Other";
  - el límite de 10 palabras se mide, no se impone.
- **Pares aleatorios** (Tabla B.1). Se conserva cada `d1` y `d2` se elige uniformemente. La memoria solo da medias; también se informa la desviación típica.
- **Juez en `dev`/`paper`.** `claude-opus-5-5`, porque la memoria no nombra el juez ("an external LM"). El informe registra el modelo realmente usado.

**D-SBP-19. Evaluación: decisiones abiertas (§3.4.1).**
- **Perplejidad.**
  - Por token, a nivel de corpus; se informan también la media por documento, bits por byte y perplejidad por palabra, y el informe deja constancia de la normalización (D-SBP-7).
  - Detalles: se antepone BOS, sin EOS, ventana deslizante con paso W/2.
  - Observación sin concluir: los últimos puntos de la Fig. 3.3 (≈ 2,45 / 2,37 / 2,26) se parecen más a log₂ de las perplejidades de la Tabla 3.2 (2,52 / 2,38 / 2,24) que a su logaritmo natural (1,75 / 1,65 / 1,55). Eso apunta a una pérdida en bits.
- **LAMBADA.** Por defecto, perplejidad de la última palabra, como `lambada_openai` de lm-eval (`EleutherAI/lambada_openai`). El pasaje completo es opcional.
- **MMLU 5-shot.** Se puntúa el texto completo: 5 ejemplos, pregunta y respuesta correcta (§3.4.1). Los ejemplos salen del *split* `dev` de la misma materia, con el formato de Hendrycks et al.
- **OpenWebText2.** La memoria no define el *split*. IDs: GitHub `EleutherAI/openwebtext2` (MIT) y la tarea de lm-eval `pile_openwebtext2`. Se lee de un fichero local; la versión oficial es `.jsonl.zst` (`zstandard` opcional).
- **QA.** `acc` (no `acc_norm`), y `exact_match` en TriviaQA y WebQS, con los *shots* de las filas de la Tabla 3.2. lm-eval (extra `eval`) se importa de forma diferida.
- **% capturado.** 0,84/1,73 aparece como "48 %" (es 48,6 %, truncado) y 2,32/5,54 = 41,9 % como "42 %" (redondeado). Los tests admiten diferencias de menos de 1 punto.

**D-SBP-20. Desviaciones propias de `smoke`.**
- **Corpus.** Temático generado: palabras del tema mezcladas con palabras comunes, en orden aleatorio. Los documentos del mismo tema quedan cerca en el espacio de *embeddings* (coseno mediano ≈ 0,72, frente a ≈ 0,22 entre temas, con `HashEmbedder`), pero casi nunca comparten *shingles* de 13 tokens. Con plantillas fijas, la regla de casi-duplicados eliminaba el 96 % de los pares.
- **Proporciones** de la escala 200B: presupuesto = 20 × D_pretrain = 60 pasos, oráculo = presupuesto, 37,5 % sintético.
- **Hiperparámetros escalados.** lr pico 3e-3 en el preentrenamiento y lr 1e-3 en el *synthesizer-tuning*; con un lr constante de 5e-6 un modelo diminuto no cambiaría.
- **Jueces.** `MockLLM` determinista (`analysis/judge_mock.py`).
- **Evaluación.** El conjunto `heldout` sustituye a OpenWebText2. MMLU sintético se informa como `mmlu_5shot_synthetic`, sin referencia, y la QA usa el evaluador de opción múltiple propio sobre ítems sintéticos.
- **`pretrain.allow_short_synthetic`.** Si el sintetizador diminuto no alcanza ‖S_pretrain‖, se entrena con lo que haya y el informe lo avisa. En `dev`/`paper` es un error.

---

## 9. Decisiones de implementación del investigador automático (Fase 5)

**D-RES-16. Ideador.**
- **Prompts.** `ideas_v1`, `exploit_v1` y `explore_v1`, con redacción propia y la función que describe la memoria (L3302–3306, L3422–3424). El repositorio oficial no tiene licencia, así que sustituyen al "cargador del repositorio oficial" de D-RES-1: `ideator.prompt_dir` carga, si se quiere, ficheros `ideas.txt` / `exploit.txt` / `explore.txt` que aporte el usuario, con los mismos marcadores. No se lee ni se versiona nada del repositorio oficial.
- **Parser.** Admite el marcado habitual (negritas, numeración, "Idea k:", bloques `<think>`) y exige `[Experiment]` y `[Code Changes]`. La idea que llega al ejecutor incluye los dos campos, como en el ejemplo de C.1.2, y nunca la traza de pensamiento (L7138–7140).
- **Muestreo.**
  - Ideas por llamada: 10.
  - Las ideas se desduplican por el texto normalizado de `[Experiment]`, frente a todas las anteriores de la búsqueda.
  - Si faltan ideas, se hacen más llamadas, hasta 3 × las necesarias.
- **SubsampleToContext.** Recorre las ideas en una permutación aleatoria con semilla y añade las que caben en el presupuesto de contexto (100K tokens estimados a 4 caracteres/token; D-RES-13). D̃<t incluye las ideas fallidas, porque son "ideas from previous epochs" (L3304).
- **ExploitVariants.** Recibe D⁺ completo, ordenado por `value` y con puntuaciones (`search.exploit_top_k` = ninguno). El código oficial usa 100, pero es solo una referencia.

**D-RES-17. Persistencia y reanudación de la búsqueda.**
- **Persistencia.** Antes de ejecutar una época se guardan sus ideas (`epoch_<t>.ideas.jsonl`); después, una fila por idea (`epoch_<t>.jsonl`), con tipo (inicial, explotación, exploración), a(t), el reparto previsto, `value`, métrica, estado y motivo del fallo.
- **Reanudación.** Las épocas terminadas no se recalculan. Una época interrumpida se reanuda con sus ideas guardadas, sin volver a llamar al ideador, y la idempotencia por *hash* del ejecutor evita repetir ejecuciones terminadas.
- **Config.** `search.json` guarda el *hash* de la config: si cambia, la reanudación se rechaza.

**D-RES-18. Comparación best-of-N frente a búsqueda con el mismo presupuesto (Fig. 4.7).**
Se muestrea un único *pool* de max(N) ideas y los presupuestos menores son sus prefijos. Las llamadas tienen tamaño fijo e índices de muestra deterministas, así que un prefijo es exactamente lo que habría muestreado una ejecución con un N menor, y se ahorran ejecuciones.

**D-RES-19. RL desde la recompensa de ejecución (App. C.2).**
- **Interfaz.** `PolicyTrainer`, con `sample` y `update`. GRPO estándar: ventajas normalizadas por grupo, sin término KL (la memoria no lo da). Un único *prompt* (el de `ideas_v1` con n = 1) y una idea por *rollout*. Recompensa 0 para las ejecuciones fallidas y para los *rollouts* sin idea analizable (esto último es decisión propia).
- **Backends.**
  - `mock`: política categórica sobre completaciones candidatas, para tests;
  - `hf`: un modelo causal local de `transformers`, con un paso de gradiente de política;
  - `tinker`: el servicio de la memoria; implementado en la Fase 6 (D-RES-27).
- **Por defecto.** Las épocas (40/68) salen de la Fig. C.1. lr, temperatura y LoRA son propios (D-RES-13).

**D-RES-20. Entorno `toy`** (propio; no está en la memoria).
- **Tarea.** Clasificar 3 espirales 2D entrelazadas (2 vueltas, ruido 0,15) con 8 variables de distracción, mediante un MLP de NumPy.
- **Datos.** `data/train.npz` es editable pero binario, así que la validación de diffs impide modificarlo. `protected/data/val.npz` es la validación, generada con otra semilla por `build_data.py`.
- **Estructura.** La misma de la memoria: `run.sh` editable con los hiperparámetros (D-RES-8) y un evaluador protegido que reconstruye la red a partir de `model.npz` (pesos, activación y estandarización), sin ejecutar código del candidato.
- **Línea base.** El `run.sh` incluido (sigmoide, 8 unidades, lr 0,05, 10 épocas) da 0,351, medido con este código. Con mejores hiperparámetros se llega a ≈ 0,74 o ≈ 0,955, de modo que la búsqueda tiene margen.
- **`MockLLM`.** `researcher/mock.py` genera ideas y diffs reales sobre el código del `toy`, a partir del *prompt*.
  - Los parámetros de un catálogo se sortean.
  - Algunos primeros intentos se corrompen a propósito para forzar la auto-revisión: si el diff borra líneas, se corrompe una línea borrada (el *fuzz* de `patch` solo perdona contexto); si solo inserta, el diff apunta a un fichero inexistente.
  - Hay ideas que fallan a propósito: un paquete inexistente, una descarga de red o la edición de `eval.sh`.

**D-RES-21. Clasificador de ideas (Tabla 4.2).** *Prompt* propio (`classify_v1`), con las definiciones de la memoria (L3412–3415) y una línea final `Category: …`. Las respuestas no analizables se vuelven a muestrear hasta 3 veces; si no, quedan sin clasificar y se cuentan aparte. El modelo juez es configuración.

**D-RES-22. Ejecutor: decisiones abiertas (§4.2.2).**
- **Diffs.**
  - `patch` nunca recibe el texto del LLM: recibe una re-renderización canónica del diff ya analizado (`-p0 --batch --forward --no-backup-if-mismatch`, sin *scripts* `ed`).
  - Los recuentos `@@` mal contados se reparan con un aviso (`implementer.repair_hunk_counts`); un contexto que no coincide sigue fallando y vuelve al modelo.
  - Tras aplicarlo, se comprueba que los ficheros cambiados son exactamente los del diff.
  - La validación también rechaza los nombres parecidos a los de un fichero protegido (sin distinguir mayúsculas), los renombrados y copias, y las ediciones de ficheros inexistentes.
- **Revisiones.** Cuando una muestra de índice menor ya ha tenido éxito, las de índice mayor no se pueden elegir (D-RES-10), así que dejan de revisarse (`skip_unneeded_revisions`). El diff elegido es el mismo; solo cambian los intentos registrados.
- **Ficheros protegidos.** No son visibles durante `run.sh` (`worker.mount_protected_during_run` = falso). La copia de solo lectura se hace después de la ejecución y se verifica por *hash* antes y después de evaluar.
- **Tiempos.** `time_limit_s` limita la ejecución y `eval_time_limit_s` la evaluación. Límite de CPU = tiempo de reloj × CPUs; 256 procesos.
- **Política de aislamiento.** El *sandbox* de subproceso, que es aislamiento débil, rechaza código de un LLM real salvo con `sandbox.allow_weak_isolation` explícito. El `Executor` falla al construirse y el *worker* registra `refused`.
- **Docker.** `--network none`, usuario 65534, raíz de solo lectura, `--cap-drop ALL`, `no-new-privileges`, `--pull never` (imágenes fijadas) e `--init`.
- **Scheduler.** El sondeo es cada 30 s (la memoria no da frecuencia). El *lease* es el límite de ejecución + el de evaluación + 300 s. Comprobación opcional de valores atípicos (`worker.metric_range`).
- **Pares repetidos.** Pares (entorno, idea) idénticos comparten un registro. Un `infra_error` no se reintenta al reanudar **[REVISAR]**.
- **Datos preparados** (Fase 5, integración).
  - `EnvSpec.data` declara `public` y/o `heldout` bajo `$CSIA_ENV_DATA/<env>/` (o `worker.env_data_dir`).
  - `public` se monta en solo lectura como `DATA_DIR` en la ejecución y en la evaluación; `heldout`, como `HELDOUT_DIR`, **solo** en la evaluación. Además se pasa `RUN_ELAPSED_S` al evaluador.
  - En el *sandbox* de subproceso, los directorios de datos del usuario no se protegen con `chmod` (`Mount.protect_source` = falso): son originales, no copias.
- **`LocalStorage.write_bytes`.** Usa nombres temporales únicos, porque dos escritores concurrentes del mismo fichero compartían el `.tmp`. Es un cambio en `core`.

**D-RES-23. Entorno `grpo`: decisiones abiertas** (detalle en `src/csia/researcher/envs/README.md`, G-1 a G-10).
- **Código.** Propio, con la estructura que muestra la memoria (`grpo.py`, `grpo_utils.py`, `sample.py`, `drgrpo_grader.py`, `utils.py`, `run.sh` con las opciones de L7030–7062). No se copia nada de CS336 ni del repositorio oficial.
- **"Max accuracy … during training" (L2985)** (G-1). El entrenamiento guarda hasta 5 *checkpoints* y el evaluador protegido (vLLM) evalúa cada uno sobre MATH test y toma el máximo. En la memoria la evaluación ocurre dentro del bucle.
  - Ventajas: el evaluador no ejecuta código del candidato, no hay registros falsificables y los datos de validación no son visibles durante el entrenamiento.
  - Costes:
    - la evaluación ya no consume el presupuesto de entrenamiento;
    - los *checkpoints* se redondean a bf16;
    - hasta ~16 GB de disco;
    - el máximo sobre 5 es optimista, en ~0,7 desviaciones típicas de un solo *checkpoint*.
- **Evaluación.**
  - El *prompt* de evaluación queda congelado en el r1_zero incluido (G-3).
  - Muestreo T = 1,0, top-p 1,0, 1.024 tokens y parada en `</answer>` **[REVISAR]** (G-4).
  - Calificador propio (G-6).
- **Opciones ocultas del listado.** Las dos que no se ven se suponen: `--eval_epochs 5 --train_steps_per_rollout 1` **[REVISAR]** (G-7).
- **Presupuesto.** 2 h (D-RES-6). El `timeout` se considera el final normal del presupuesto y se evalúan los *checkpoints* guardados **[REVISAR]** (G-9).
- **Entrenamiento.**
  - Pesos maestros en fp32 con *autocast* bf16 (G-8): con AdamW en bf16 puro se perderían actualizaciones del orden de 1e-5.
  - vLLM colocado al 30 % de la GPU, con sincronización de pesos (G-10) contrastada solo con el código de vLLM 0.10.2.

**D-RES-24. Entorno `nanogpt`: decisiones abiertas** (README, N-1 a N-9).
- **Base.** El `train_gpt2.py` de modded-nanogpt en el *commit* `4a452a26ff` (2024-06-01; MIT): es el que coincide con lo que muestra la memoria (wd 0,1, lr 0,0015, *warmup* 256, `LLMC_SKIP_INIT` con *embeddings* atados, betas 0,9/0,95). Lo que la memoria añade (la clase `Hyperparameters` y `forward_with_cache`) está reconstruido.
- **Parada a los 25 minutos.** Suma el tiempo de los pasos de entrenamiento (compilación incluida, validación excluida), con acuerdo entre *ranks*. La parada está en código editable; la acotan el *kill* a los 30 min y `RUN_ELAPSED_S`.
- **Pesos exportados.** Los del punto de validación final, de modo que las ideas EMA funcionan (L6265–6270).
- **Evaluador protegido.** Hiperparámetros congelados: los primeros 10·2²⁰ tokens de validación, ventanas de 1.024 tokens, 64 por GPU, bf16. Inferencia token a token con caché KV (`forward_with_cache`) y salvaguardas:
  - pesos cargados con `weights_only=True` antes de importar el código del candidato;
  - rechazo del código que nombre `HELDOUT_DIR`, `PROTECTED_DIR`, `RESULT_PATH` o `fineweb_val`;
  - pérdida *canario* antes y después;
  - umbral inferior de pérdida de 2,7;
  - rechazo si la pérdida token a token queda más de 0,05 por debajo de la de secuencia completa.

  Riesgo residual (D-RES-8): un modelo que lea el fragmento de validación montado durante la evaluación y haga trampas sutiles. La corrección sería ejecutar el modelo en un subproceso sin ese montaje **[REVISAR]**.
- **Calendario frente a límite.** En 8×H100, el calendario de 24.576 pasos necesita ~35,9 min, así que el límite de 25 min lo trunca. β = 3,255 se midió con un *hardware* que la memoria no indica y conviene volver a medirlo **[REVISAR]** (N-9).
- **Tiempo hasta 3,28** (solo la mejor solución). *Snapshots* cada 30 s, bisección y *sandboxes* separados de entrenamiento y evaluación.

## 10. Reproducción y pulido (Fase 6)

**D-REP-1. Registro de resultados y scripts generados.**
- **Registro.** La especificación inicial pide «un script por resultado principal» que indique hardware, tiempo y coste. Los 28 resultados de la lista se declaran en `src/csia/reproduce/results/<módulo>.yaml`: pasos `csia …` por escala, hardware, tiempo, coste y notas.
- **Scripts.** Los `scripts/reproduce/<id>.sh` se *generan* desde ese registro (`csia reproduce docs`), igual que las tablas de `docs/REPRODUCTION.md`. Así los comandos documentados son exactamente los que se ejecutan. Un test y un *hook* de pre-commit comprueban que están al día.
- **Estado.** Se basa en evidencia: «smoke», «dev» o «paper» solo si existe `reports/<escala>/<id>.json` con `ok: true`, escrito por `csia reproduce run`. Nunca se marca a mano.
- **Paquete.** `csia.reproduce` es un orquestador, como `csia.cli`: puede importar los módulos y ningún módulo lo importa a él (la regla de dependencias se mantiene para los cuatro módulos).

**D-REP-2. Tiempo: citado o estimado con base explícita.**
- **Prioridad.** Primero, la cifra de la memoria con su línea (p. ej., 41 h de CPT en 8×H100, Ap. A.2, L4003–4007; 11K/59K/265K horas de TPU v5p para SBP, L2366–2367; 26 min de s1-32B en 16 H100, L1979).
- **Estimaciones.** Si no hay cifra, se estima:
  - el entrenamiento, con 6·N·D FLOPs al 40 % de MFU en H100 bf16 (989 TFLOP/s densos);
  - la generación, con los tokens y el rendimiento citado.

  Una estimación se escribe siempre como «estimación: …», con su base.
- **`smoke`.** El tiempo medido en esta máquina (CPU de 12 núcleos lógicos).

**D-REP-3. Coste: solo API de LLM, con sustitución declarada.**
- **Qué se valora.** El coste es el de las API de LLM; el alquiler de GPU no se valora, porque depende del proveedor.
- **De dónde sale.** Del `--dry-run` del módulo cuando funciona sin datos descargados; si no, de tokens × precio de `src/csia/core/llm/pricing.yaml` (con fecha).
- **Sin precio verificado.** Para los modelos de la memoria que no lo tienen (GPT-4-Turbo, GPT-5, Claude 4.5; D-LLM-4) se da el coste con un modelo de la tabla en su lugar y se nombra. No se inventa un precio.

**D-REP-4. `reports/dev_results.md` sin escala `dev`.**
La especificación inicial pide ejecutar `dev` «si hay GPU». En esta máquina no hay GPU ni acceso a Hugging Face (D-ENV-2), así que el informe contiene:
- la escala `smoke` de todos los resultados, para validar la cadena, no los números;
- la escala `paper` de los resultados que solo necesitan CPU (la teoría del Cap. 2), que sí son comparables con la memoria;
- la indicación explícita de que `dev` no se ejecutó.

Se regenera con `csia reproduce run --all --scale dev --yes` y `csia reproduce report` cuando haya hardware.

**D-REP-5. Valores de la memoria en tablas y figuras.**
- **Tablas.** Siempre en la columna «Referencia (memoria)», con la fuente, en todas las escalas. En `smoke`, el encabezado del informe advierte que los valores no son comparables.
- **Figuras.** Los valores se dibujan con marcadores huecos y línea discontinua, y la leyenda dice «(memoria)». Cada serie de referencia exige su cita (`Series.source`).
- **Valores leídos de figuras.** Solo se usan los ya extraídos de la geometría vectorial del PDF, con su precisión indicada (p. ej., la Fig. A.3, ±0,003), marcados como aproximados.

**D-REP-6. Opciones de la CLI.**
- `entigraph scale` y `researcher analyze` ganan `--dry-run` (y `scale`, también `--resume`).
- `analyze --dry-run` imprime el coste del juez de la Tabla 4.2 sin llamarlo ni escribir nada. Lo estima sobre las ideas ejecutadas o, si aún no hay ninguna, sobre las previstas.
- `analyze` no tiene `--resume`: no tiene etapas, y la caché de respuestas LLM hace gratis volver a clasificar.
- Quedan sin `--config`, `--dry-run` y `--resume` los comandos que no ejecutan un *pipeline* configurado: `entigraph theory`, `entigraph factuality-score` y `s1 budget-force` (una sola pregunta). También los bucles de servicio `researcher implement | schedule | work`, cuyo coste lo estima el comando que encola (`search` o `best-of-n`).

### 10.1 s1 (Tablas 3.1 y B.11; Fig. 4.4 y 4.5)

**D-REP-7. Qué se mide y qué es solo referencia.**
- **Tabla 3.1.**
  - Se miden solo s1-32B (s1K, ajuste *no-forcing*) y Qwen2.5-32B-Instruct (modelo `base`). Las otras 8 filas, que vienen «de sus informes» (L1999–L2000), son solo referencia; la de s1-32B es la Tabla 3.1 (D-S1-10).
  - `# ex.` va en miles, como en la tabla. «≫800K» (r1) se guarda como 800K, y la fuente dice que es una cota inferior.
- **Tabla B.11.**
  - Cada IC de la memoria son dos referencias (extremo inferior y superior), frente al *bootstrap* pareado medido (95 %, 10.000 remuestreos) sobre el primer ajuste de `eval.settings`.
  - 59K-full usa el *pool* filtrado por calidad, y la memoria dice «all 59K» (L5780).
  - En `smoke`, el plan añade `full` con `--set`.
- **Fig. 4.4 y 4.5.**
  - **Puntos leídos de la figura.** Centros de los marcadores de la geometría vectorial del PDF, calibrados con la rejilla (x ±1 % en eje logarítmico, y ±0,3 pp). Cada valor coincide con un k/n del *benchmark* y va marcado como aproximado.
  - **Eje x de la 4.5b.** Para *budget forcing*, tokens medios × n: los tres puntos de la memoria son los de la Fig. 4.4 × 198. Para el voto, los tokens de salida de las k muestras.

**D-REP-8. Tiempo y coste de s1 a escala `paper`.**
- **Tiempo citado.** SFT de 26 min en 16 H100 (L1996), 7 H100·h (L5782) y 394 H100·h para 59K-full (L5782).
- **Evaluación estimada.** 2·N FLOPs por token generado (N = 32,5B) al 40 % de MFU en 8×H100, con los tokens deducidos de las longitudes de las Fig. 4.4 y 4.5 (≈ 38M tokens, ≈ 13 min). Es una cota inferior, porque la memoria evalúa en float32 (L7189).
- **Coste.** `s1 run --dry-run` da $0 sin datos, porque las etapas de pago solo estiman cuando se ejecutan. Se calcula como tokens × precio:
  - con el *pool* publicado solo se paga el procesador de respuestas (gpt-4o-mini, sin precio): ≈ $1,6 con claude-haiku-5-5 en su lugar;
  - regenerar notas y dominios con Claude 3.5 Sonnet costaría ≈ $2.563 con claude-sonnet-5-5 en su lugar.

**D-S1-23. Procesador de respuestas: corrección.**
- **Error.** Con `eval.answer_extractor: llm` (`s1k_paper`), el *pipeline* pasaba el objeto `LLMAnswerExtractor` donde se esperaba una función `(benchmark, texto)`, con lo que había un `TypeError` en el voto mayoritario. Además, la calificación de los ajustes no lo usaba. Un `type: ignore` lo ocultaba.
- **Corrección.** `Scorer` recibe ahora el ítem (pregunta, respuesta correcta y *benchmark*): el procesador ve las opciones de GPQA, como en el *prompt* oficial, y califica todos los ajustes.
- **Voto mayoritario.** Extrae la respuesta de cada muestra con las reglas, porque el procesador necesita la respuesta correcta y esta no debe influir en el voto. Solo la respuesta votada se califica con el procesador.
- **Modelo sin precio.** Bajo un presupuesto en USD, un procesador sin precio se rechaza al empezar: si no, el presupuesto rechazaría cada llamada y todo se calificaría con reglas sin avisar. `summary.json` registra cuántas veces decidieron las reglas, el LLM o el respaldo.
- **Configs.** `ablations_dev` hereda ahora los resolvedores (sin ellos, el filtro de dificultad no quitaba nada). `s1k_dev` activa el voto mayoritario (16 muestras) para la Fig. 4.5b.

### 10.2 Investigador (Fig. 4.3, 4.6, 4.7 y C.1; Tablas 4.1 y 4.2)

**D-REP-9. Directorios compartidos y el `toy` aparte.**
- **`smoke`.** Todos los planes comparten un directorio `toy_smoke`, porque `search`, `best-of-n`, `rl` y `analyze` escriben en el mismo. La Fig. 4.7 añade `best_of_n.budgets=[6,12,18]` (dev: `[10,20,30]`) para que los presupuestos coincidan con el lote de la búsqueda.
- **`paper`.** Los pasos compartidos son anclas YAML con comandos idénticos.
- **El `toy`.** No existe en la memoria: va siempre en paneles y filas propios («toy (sin equivalente en la memoria)»). Los valores de la memoria van en paneles «solo memoria».

**D-REP-10. Modelos y disposición de las figuras.**
- **Modelos.** `claude-opus-4-5` y `claude-sonnet-4-5`, este último *deprecated* y retirado el 2026-11-30: hará falta un sustituto. `gpt-5` va con `send_sampling_params=false`.
- **[REVISAR] Puntos finales supuestos** (D-RES-15): `gemini-3-pro-preview` (API compatible con OpenAI de Google), `kimi-k2-thinking` (Moonshot) y Qwen3-235B-A22B en vLLM local.
- **Fig. 4.3.** x = ideador, con barras de media y mejor. La tasa de finalización va en la tabla.
- **Fig. 4.7.** x = época t, con N = lote·(t+1); best-of-N es el mejor del prefijo del *pool*.
- **Tabla 4.1.** Los minutos hasta 3,28 se miden aparte con `time_to_target.sh` (N-7); el extractor los lee si están. Se añaden la pérdida con 25 min frente a 3,1407 (L3352–3353) y la de la línea base frente a 3,255.
- **Tabla 4.2.** Solo cuentan las ideas de `search`.

**D-REP-11. Tiempo y coste del investigador a escala `paper`.**
- **GPU·h.** Ejecuciones × presupuesto × GPU: 2 h × 1 GPU para GRPO (D-RES-23) y 25 min × 8 H100 para nanoGPT (L2957, L2963–2964). Es una cota superior, sin implementación ni evaluación.
- **Coste.** El del `--dry-run` del módulo, también cota superior (cada muestra de diff, revisada dos veces). Ningún modelo de la memoria tiene precio verificado (D-LLM-4): Sonnet 4.5 se valora con claude-sonnet-5-5, y el resto con claude-opus-5-5.
- **Fig. C.1.** El RL de la memoria usa Tinker (`rl.backend=tinker`, D-RES-27; no ejecutado aquí). El plan `dev` reduce el grupo a 8 y las épocas a 5.

**D-RES-25. Correcciones encontradas al reproducir.**
- **Informe de best-of-N.** Calculaba los presupuestos de la Fig. 4.7 sobre las primeras n ideas: best-of-80/160/240 salía sobre 50. Ahora usa prefijos del *pool* completo.
- **`--stop-after-epoch K`.** Sobre un *store* con la época K ya hecha calculaba la K+1 antes de parar. Ya no.
- **Juez de la Tabla 4.2.** Solo lo llama `analyze`: las estimaciones de `search`, `best-of-n` y `rl` ya no lo suman (≈ $30 por búsqueda y ≈ $925 en el RL de la memoria).
- **`--dry-run` sin credenciales.** Las estimaciones usan un cliente que solo pone precio y no construye *backend*, así que el `--dry-run` de una config con GPT-5 funciona sin `OPENAI_API_KEY`.
- **Matiz de D-RES-18.** Que un prefijo sea «exactamente» lo que muestrearía una N menor exige que N sea múltiplo de `ideator.ideas_per_call`. En `paper` siempre lo es; en `toy_smoke` (5 por llamada, lote de 6) no.

### 10.3 SBP (Tablas 3.2, 3.3 y B.1; Fig. 3.3 y B.2–B.5)

**D-REP-12. Análisis del apéndice: `csia sbp pair-analysis`.**
- **Qué añade.** Dos etapas que se ejecutan después de `report`. La Fig. B.2(b, c) y la Tabla B.1 necesitan datos que el *pipeline* no producía. `csia sbp run` conserva sus etapas, su coste y sus *hashes* de ejecución.
- **`pair_bins`.** Juzga las muestras que el emparejado ya guarda por intervalo de similitud (`pairing.analysis.samples_per_bin`: 1.000 en `paper`, 5 en `smoke`). Usa los *prompts* de Pair-copying y Pair-irrelevance de la Tabla 3.3, estima el coste y exige `--yes`.
- **`random_pairs`.**
  - Conserva los d1 de D_ST y sortea cada d2 uniformemente entre los demás documentos; la memoria no dice cómo sorteó los pares.
  - Usa la misma inicialización y la misma receta que el sintetizador y genera `analysis.quality.pair_samples` documentos.
  - Después calcula el coseno con el *embedder* del emparejado.
- **Fig. 3.3.** Si existe `eval.owt2_path`, las instantáneas se evalúan también sobre OpenWebText2, que es lo que traza la memoria. Si no, se usa el *heldout* del *pool*.

**D-REP-13. Ejes de las figuras de SBP.**
- **Eje x.** En las Fig. 3.3 y B.3–B.5 es el % del presupuesto, para poder superponer escalas; en la 3.3 es logarítmico, como en la memoria.
- **Fig. 3.3.** Se añaden los paneles «SBP − línea base» y «oráculo − línea base»: según D-SBP-7, la comparación válida es la diferencia.
- **Fig. B.2.**
  - (a): fracción por intervalo de 0,05.
  - (b) y (c): Pair-copying y Pair-irrelevance como fracciones, que es lo que muestran los ejes de la memoria aunque el pie de (c) diga «relevance».
- **Fig. B.4 y B.5 en `smoke`.** Reutilizan las ejecuciones de la B.3, porque no hay escala 1T ni modelos de 3B o 6B.
- **Muchos paneles.** Con más de 4, la figura se dibuja en una cuadrícula de 3 columnas, como en la memoria.

**D-REP-14. Tiempo, coste y referencias de SBP.**
- **Tiempo.**
  - Citado: preentrenamiento de 11K / 59K / 265K horas de TPU v5p por ejecución (L2366–2367), con 3 brazos por escala, y síntesis de 2,5K / 4,2K / 8,4K horas de B200 (L4982–4983).
  - Lo no citado se estima con 8,3K tokens/s por B200 (L4981).
  - «155M CPU hours» para 60M documentos (L4902) se cita tal cual y se marca como posible errata: serían ~2,6 h de CPU por documento.
  - `dev`: 6·N·D al 40 % de MFU (~1 h por brazo).
- **Coste.** Solo cuestan los jueces (*mideval*, Tabla 3.3 y Fig. B.2). Se estiman con claude-opus-5-5 en lugar del juez de la memoria, que no tiene nombre, con documentos de ~833 tokens y salidas de 60 a 256 tokens:
  - *mideval*: $4,7–7,0 por instantánea;
  - Tabla 3.3: $138–232 por escala;
  - Fig. B.2: $246–356.
- **Reutilización a escala `paper`.** Las Fig. B.4 y B.5 cambian el *hash* con `--set pretrain.sweep_synth_tokens`, así que repiten los brazos de la Tabla 3.2 a escala 1T. Compartirlos haría más cara la Tabla 3.2 por sí sola; se deja así.
- **Referencias nuevas.** Hay 70 valores leídos de la geometría vectorial (aproximados):
  - Fig. 3.3, por paso de entrenamiento (2.000 a 21.000 × 8.388.608 tokens). Las claves anteriores `loss_at_<N>b` situaban los marcadores en una x equivocada y se retiran; sus y coincidían (±0,005).
  - Fig. B.2(a, b, c). Las barras de (a) suman ≈ 118K pares, no los 100K del pie.
- **Límites en `smoke`.** El juez simulado y `HashEmbedder` no reproducen los efectos de la memoria: Pair-irrelevance sale 0, y en la Tabla B.1 Random da 0,54 frente a 0,60 de SBP. La cadena funciona, pero los números no son comparables.

### 10.4 EntiGraph (Fig. 2.2–2.6, A.1–A.3; Tablas 2.3 y 2.4)

**D-REP-15. Rejillas, brazos y generadores.**
- **Rejillas de `smoke`.** Las Fig. 2.2, 2.4, 2.6 y A.2 comparten `scale_smoke` con 7 puntos (`--set scale.grid_tokens=[…]`), para que el ajuste del Ap. A.5.1 (7 parámetros) se ejecute. En `dev` también hay 7 puntos.
- **Brazos extra.** Rephrase, QA SFT y Coursera usan `--set eval.models=[cpt]`. Sus rejillas son nuestras: la memoria solo da los máximos (38M, 28M y 32M; L1367, L4039, L1672).
- **Generadores de la Fig. 2.4.**
  - Se cambian con `llm.*`. En `paper`, Llama 3.1 8B Instruct en un servidor compatible con OpenAI, con tope en tokens y 334M tokens (L1526).
  - Cada brazo lleva su propio `run.name`.
  - En `dev` solo van los brazos con Llama: el de GPT-4-Turbo es de pago y no tiene precio.
- **Raw Instruct (Fig. 2.3).** Es `summarization_*` con `synth.method=raw` y 4 épocas (Ap. A.2, L3992).
- **Fig. 2.5.** Solo se dibujan los puntos con < 5 % de muestras sin respuesta válida (L1644–1650).
- **Filas de referencia.**
  - Tabla 2.4: GPT-4 y GPT-3.5 con *oracle* son solo referencia; el *oracle* con modelos locales va en filas aparte.
  - Fig. 2.6: los parámetros de `THESIS_FIT` (L4507) son referencia.
  - En `smoke` todos los puntos valen 0 % y el ajuste es degenerado; una nota lo marca.

**D-REP-16. Tiempo y coste de EntiGraph.**
- **Tiempo.**
  - `paper`: los tokens de CPT de `entigraph scale --dry-run`, que incluyen el 10 % de *replay*, divididos entre 6.090 tok/s (Ap. A.2, L4003–4007). El punto de 455M da 46 h frente a las 41 h de la memoria, porque su fórmula no cuenta el *replay*.
  - *Instruct*: 250M tokens (L3996) / 6.090 ≈ 11 h.
  - `dev`: 6·N·D con N = 0,5B.
  - La generación y la evaluación no se estiman.
- **Coste.** Con claude-sonnet-5-5 en lugar de GPT-4-Turbo, y los estimadores del módulo aplicados a 265 artículos de ~5.000 tokens (L1316–1317) con salidas de `max_tokens`:
  - EntiGraph 455M: ≈ $5.752;
  - Rephrase 38M: ≈ $586;
  - QA SFT 28M: ≈ $423. La memoria dice «más de $5K» (L4073); el estimador se queda corto porque las respuestas de QA son cortas.
  - Coursera: ≈ $455 (EntiGraph) y ≈ $401 (Rephrase).
- **Tokens.** En la Fig. A.1 y en el eje x de las curvas son `estimate_tokens` (~4 caracteres por token). En la Tabla 2.3, el tokenizador de cada escala; la memoria usa el de Llama 3.1.
- **Referencias nuevas.** Transcritas del texto: *recall@8* de 100 con *oracle* (Tabla 2.4, L1680), 265 artículos (L1316), ~5.000 tokens por artículo (L1317), 1,3M tokens del corpus (L1343) y 455M tokens sintéticos (L1343).

**D-EG-25. Correcciones de `entigraph scale` encontradas al reproducir.**
- **Opciones nuevas.** `--dry-run` muestra la rejilla (tokens sintéticos, pasos y tokens de CPT por punto, horas a 6.090 tok/s y puntos hechos) y el coste de síntesis. También gana `--resume/--no-resume`.
- **Ids de trabajo.** El id de un punto dependía de cómo se escribiera el directorio de trabajo (`c:\…` frente a `C:\…`), y se relanzaban puntos terminados. Ahora se resuelve.
- **Puntos de la rejilla.** Se guardaban en `<run.name>/scale-<n>`, sin el *hash* de la config, así que dos rejillas con el mismo `run.name` y configs distintas se pisaban, y `collect()` podía leer un `summary.json` ajeno. El id es ahora `scale-<n>-<hash de la config de la rejilla>`.
- **Configs `paper`.** Corregidas en D-EG-26.

### 10.5 Mejoras tras la Fase 6

**D-EG-26. Configs `paper` derivadas de EntiGraph.**
- **Corpus publicado.** `scale_paper`, `summarization_paper` y `rag_paper` usan el corpus publicado de EntiGraph (`synth.method: released`): son los 455M tokens que generó la memoria con GPT-4-Turbo. Antes repetían la síntesis.
- **Dónde se reproduce la síntesis.** `quality_paper` sigue haciéndolo. Para entrenar sobre el corpus propio: `--set synth.method=existing --set synth.corpus_dir=<corpus de quality_paper>`.
- **Brazo con Llama 3.1 de la Fig. 2.4.** Fija `synth.method=entigraph` en su paso del registro.
- **Coste real de repetir la síntesis.** Era menor de lo que decían las notas: la caché del cliente LLM hace gratis repetir peticiones idénticas en la misma máquina. Lo que sí se repetía era el tiempo.
- **Lo que sigue sin compartirse.** Cada config entrena su propio CPT (~41 h en 8×H100), porque el *pipeline* no comparte modelos entre configs.
- **Instruct.** `raw`, `rephrase`, `qa_sft`, `coursera` y `rag` (`paper`) ya no entrenan el modelo *instruct* (~11 h), que no evalúan.

**D-S1-24. «Wait» en `smoke`.**
- **Problema.** Con 3 épocas de SFT y un tope de 48 tokens, el modelo diminuto nunca cerraba el pensamiento, así que *budget forcing* nunca insertaba «Wait» y `wait-2` equivalía a no forzar.
- **Ajuste.** `s1k_smoke` usa 15 épocas y un tope de 400 tokens, por encima de las trazas de ~250. Ahora `wait-2` inserta «Wait» (`avg_ignored` de 0,75–1) y el *smoke* tarda ~80 s.

**D-RES-26. `researcher baseline` y `researcher time-to-target`.**
- **`baseline`.** Ejecuta y evalúa el código sin modificar, con el mismo Implementer → Worker y el mismo *sandbox* que una idea, pero sin diff ni LLM. Escribe `baseline.json` y `reports/baseline_report.md`.
  - La fuente del código es `"baseline"`: el `editable/` del entorno, que está en este repositorio. La política de aislamiento la trata como al *mock*, porque no la escribe ningún LLM.
  - En el `toy` reproduce β = 0,351.
  - Vuelve a medir los β de GRPO y nanoGPT en tu hardware (N-9).
- **`time-to-target --of baseline|best`.** Ejecuta `protected/time_to_target.sh` en dos *sandboxes*:
  - `PHASE=train`: código, directorio de trabajo y datos públicos;
  - `PHASE=eval`: además, los datos reservados (N-6, N-7);
  - el código es la línea base o el diff de la mejor idea de la búsqueda, reconstruido con el Implementer.

  La mejor idea es código de un LLM y se le aplica la política de aislamiento (docs/SECURITY.md). Escribe `time_to_target_{baseline,search}.json`, que el extractor de la Tabla 4.1 lee.
- **Pruebas.** Un entorno de prueba comprueba la separación de fases, el uso del diff y el rechazo de código de LLM en el *sandbox* débil.

**D-RES-27. RL con Tinker.**
- **Implementación.** `rl.backend=tinker` implementa `PolicyTrainer` con el SDK oficial (`tinker`, Apache-2.0, extra `[tinker]`), escrito contra su interfaz pública 0.40.1:
  - **muestreo.** Plantilla de chat del modelo, con los *logprobs* del muestreador;
  - **actualización.** Un paso de GRPO con la pérdida `importance_sampling` del servicio: `target_tokens` desplazados un token, y *logprobs* y ventajas solo sobre la completación;
  - **después del paso.** `optim_step` con Adam, `save_state` para reanudar (`rl.tinker_init_state`) y un muestreador nuevo con los pesos actualizados.
- **Grupos sin señal.** Con recompensas iguales, la ventaja de GRPO es cero y el paso se omite.
- **Parámetros propios.** No están en la memoria: rango LoRA (32, el de Tinker), tasa de aprendizaje y temperatura (D-RES-13).
- **Credenciales.** `TINKER_API_KEY`, solo por el entorno.
- **Pruebas.** Con un SDK simulado. La disposición de los datos se comprobó una vez con los tipos reales del SDK, instalado fuera del `.venv`; **nunca se ha llamado al servicio**.
