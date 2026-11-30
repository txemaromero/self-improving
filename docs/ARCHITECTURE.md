# Arquitectura de `csia`

> Implementación unificada del software descrito en *Continually Self-Improving AI* (Z. Yang, Stanford, 2026; arXiv:2603.18073; CC BY 3.0).
> Este documento describe **cómo** está organizado el código. Las decisiones concretas (valores, discrepancias, suposiciones) están en [DECISIONS.md](DECISIONS.md).

Estado: Fases 0 a 5 implementadas; la Fase 6 añade `csia.reproduce` (§11).

---

## 1. Visión general

La tesis define tres propiedades de una IA que se auto-mejora. Cada una corresponde a un subpaquete independiente, y todos comparten una capa común `csia.core`:

```
                    ┌─────────────────────────── csia.cli (typer) ───────────────────────────┐
                    │  csia entigraph …   csia s1 …   csia sbp …   csia researcher …           │
                    └──────┬──────────────────┬──────────────┬──────────────────┬─────────────┘
                           │                  │              │                  │
             P1 (Cap. 2)   ▼    P2 (§3.1)     ▼   P2 (§3.2–3.6) ▼   P3 (Cap. 4)    ▼
                   csia.entigraph        csia.s1          csia.sbp        csia.researcher
                           │                  │              │                  │
                           └──────────────────┴──────┬───────┴──────────────────┘
                                                     ▼
   csia.core: config · llm · data · storage · train · infer · eval · text · jobs · logging · repro
```

**Regla de dependencias**: un módulo de primer nivel (`entigraph`, `s1`, `sbp`, `researcher`) solo importa `csia.core` y librerías externas; nunca otro módulo. Lo comprueba un test (`tests/unit/test_import_boundaries.py`) que recorre el AST de cada fichero. Si dos módulos necesitan lo mismo, ese código sube a `core`.

Ejemplos de código que por esta regla vive en `core` aunque lo use un solo módulo al principio:
- *shingles* de 13 tokens y MinHash: SBP (dedup de pares, Duplicate@1M) y s1 (dedup);
- descontaminación por 8-gramas: s1, y reutilizable para EntiGraph;
- voto mayoritario y *bootstrap* pareado: s1 y researcher;
- lanzador de trabajos (local/Slurm/K8s): barridos de EntiGraph y SBP, y el Worker del researcher.

---

## 2. Escalas y perfiles de ejecución

| Escala | Dónde | Modelos | LLM externo | Datos |
|---|---|---|---|---|
| `smoke` | CPU (también Windows) | modelos aleatorios **construidos localmente** desde una config (sin descargas) | `MockLLM` determinista | corpus sintéticos incluidos en `tests/fixtures/` o generados al vuelo |
| `dev` | 1 GPU Linux | p. ej. Qwen2.5-0.5B, Llama-3.2-1B | API real con tope de gasto | subconjuntos descargados |
| `paper` | clúster | los de la memoria | API real | completos |

La escala es una propiedad de la **config**, no del código: el mismo `run()` ejecuta las tres. Cada experimento tiene `configs/<modulo>/<exp>_base.yaml` (lo común) y tres hijos `<exp>_{smoke,dev,paper}.yaml` que heredan de él mediante `defaults:`.

**Garantía de `smoke`**: no hace ninguna llamada de red. Lo hace cumplir un *fixture* de `pytest` que parchea `socket.socket.connect` y falla si algo intenta conectarse. Así se cubre también la restricción de esta máquina (huggingface.co inaccesible; ver DECISIONS D-ENV-2).

---

## 3. `csia.core`

### 3.1 `core.config`: configuración validada
- Cada módulo define sus esquemas como modelos **pydantic v2** con `extra="forbid"`, de modo que una clave mal escrita es un error y no se ignora en silencio.
- Cargador YAML con herencia: `defaults: [base.yaml, ../core/llm_mock.yaml]` se resuelve en orden, con fusión profunda de diccionarios; las listas se reemplazan y no se concatenan.
- Overrides por CLI: `--set training.lr=1e-5 --set eval.temperatures='[0.1,0.3]'`. El valor se interpreta como YAML.
- Validadores entre campos: p. ej. `SBPConfig` rechaza cualquier generador de datos que no sea un *checkpoint* local derivado del propio experimento (restricción "sin destilación", §3.3 de la memoria).
- La config resuelta se escribe en `config.resolved.yaml` dentro del directorio del *run*.

### 3.2 `core.repro`: reproducibilidad
- `seed_everything(seed)` fija Python, NumPy, Torch (CPU/CUDA) y `PYTHONHASHSEED`.
- `derive_seed(base, *names)` genera semillas hijas estables a partir de un hash, p. ej. `derive_seed(s, "entigraph", "triplets", doc_id)`. Así el resultado no depende del orden ni del grado de paralelismo.
- `RunManifest`: hash de git (o `"nogit"`), *diff* sucio, versiones de librerías clave, plataforma, hardware detectado, semilla y hora. Se escribe junto a cada artefacto.

### 3.3 `core.llm`: cliente LLM unificado
```
LLMClient (async)
 ├── backends: AnthropicBackend · OpenAIBackend · OpenAICompatibleBackend (vLLM/TGI) · MockBackend
 ├── ConcurrencyLimiter (asyncio.Semaphore)
 ├── RateLimiter (token bucket: peticiones/min y tokens/min)
 ├── Retry (tenacity: backoff exponencial + jitter; solo errores reintentables)
 ├── DiskCache (SQLite; clave = sha256(JSON canónico de modelo, mensajes, parámetros, semilla))
 ├── Accounting (tokens de entrada/salida, coste estimado con tabla de precios configurable)
 └── BudgetGuard (tope en USD/tokens; al superarlo lanza BudgetExceeded y deja de despachar
                  peticiones nuevas; las que ya están en vuelo terminan y se cachean)
```
- La API pública es `await client.complete(LLMRequest) -> Completion` y `await client.batch(requests)` (con `complete_sync`/`batch_sync` como atajos síncronos). El modelo siempre llega por config.
- El *backend* de Anthropic no envía `temperature`/`top_p`, porque la API `2026-10-21` los rechaza (DECISIONS D-LLM-1). Las temperaturas distintas de 1 solo se reproducen con *backends* OpenAI-compatibles o modelos locales.
- **MockLLM**: un registro de *responders*, cada uno con un patrón y una función determinista `(prompt, seed) -> texto`. Cada módulo registra los suyos: JSON de entidades, respuestas QA válidas e inválidas, veredicto `Yes`/`No`, diffs válidos e inválidos, ideas en formato `[Experiment]`… También puede inyectar fallos (errores 5xx, JSON roto, *timeouts*) para probar los reintentos y el *parsing* robusto.
- **Control de coste**: todo comando que pueda llamar a APIs de pago calcula primero una estimación (`CostEstimate`). Con `--dry-run` la imprime y termina; si supera `cost.confirm_threshold_usd`, exige `--yes`. Los tests usan siempre `mock`; un *fixture* hace fallar cualquier backend real.

### 3.4 `core.data`: E/S de datos
- **JSONL fragmentado**: `ShardedJsonlWriter` escribe `part-00000.jsonl.gz…` y un `manifest.json` con nº de registros, sha256 y esquema de cada fragmento. `ShardedJsonlReader` lee en *streaming* y verifica el manifiesto.
- **Empaquetado de tokens**: `pack_tokens(docs, tokenizer) -> {tokens.bin, index.npy}`.
  - `tokens.bin` es un memmap `uint16` (vocabulario ≤ 65.535) o `uint32`;
  - el índice guarda el desplazamiento de inicio de cada documento.

  SBP y la mezcla de cómputo igualado necesitan acceso a nivel de documento (para no repetir sintéticos y contar tokens exactos), no solo a una secuencia plana.
- **Ledger de progreso** (SQLite): marca unidades de trabajo hechas (documento, par, tripleta, pregunta…) para reanudar generaciones largas. Es complementario a la caché del LLM: la caché evita pagar dos veces y el *ledger* evita recomputar.

### 3.5 `core.storage`
`Storage` con `put/get/list/exists/delete/open` sobre URIs (`file://`, `s3://`, `gcs://`), implementado sobre `fsspec`. `s3fs` y `gcsfs` van en *extras*. El researcher lo usa como sus "buckets" (`pending/`, `results/`).

### 3.6 `core.train`: entrenador causal LM
Un bucle propio sobre `accelerate`, en lugar de `transformers.Trainer`, porque necesitamos controlar con precisión cuatro cosas: la mezcla por lote, las máscaras, el presupuesto en tokens y la reanudación.

```
TrainConfig ─► Trainer
  sources:      [DataSource(name, dataset, weight)]   # p. ej. entigraph 0.9 / redpajama 0.1
  mixing:       per_batch_coin                        # cada lote sale entero de UNA fuente (replay de EntiGraph, Ap. A.2)
                | per_example                         # alternativa configurable
  masking:      none | response_only | after_separator | custom   # s1: solo traza+respuesta; SBP: solo d2
  budget:       epochs | steps | tokens_seen          # tokens_seen para cómputo igualado
  schedule:     linear_warmup + cosine(min_lr) | constant | warmup + constant
  optim:        AdamW(β1, β2, eps, weight_decay)
  precision:    bf16 | fp32 ;  grad_checkpointing ; FSDP (vía accelerate config)
  checkpoint:   cada N pasos + al terminar; reanudable (modelo, optimizador, scheduler,
                estado de los RNG y posición de cada DataSource)
```
- Una fuente produce ejemplos `{input_ids, labels}`, donde `labels = -100` en las posiciones enmascaradas. El empaquetado/*padding* va en un `Collator` aparte.
- Métricas por paso: pérdida, lr, tokens vistos (totales y por fuente), tokens/s, memoria. Van a `metrics.jsonl` y, si está activo, a wandb.

### 3.7 `core.infer`: muestreo e inferencia
```
Generator (ABC)
  generate(prompts, SamplingParams(n, temperature, top_p, max_tokens, stop, seed),
           logits_processors=None) -> list[list[Sample]]
  ├── VLLMGenerator      (extra [gpu]; Linux)
  └── HFGenerator        (transformers.generate; CPU/GPU; fallback universal)
```
- **Generación por tramos**: `continue_generation(prefix, params)` permite generar hasta un *stop*, modificar el texto y seguir. Es el primitivo sobre el que s1 implementa *budget forcing*, en ambos backends.
- Procesadores de logits personalizados, por ejemplo prohibir el delimitador de fin de pensamiento (`ForbidTokensProcessor`). Con vLLM no se admiten por petición; se usa la estrategia *stop*+recorte (DECISIONS D-CORE-3).
- `models.build_tiny_causal_lm(cfg)` construye GPT-2/Llama diminutos aleatorios sin red, para `smoke`.

### 3.8 `core.eval`: evaluación
- **Registro de benchmarks**: `Benchmark(name, loader, formatter, parser, scorer)`.
- **Parsers** reutilizables: letra final (`A.`…`D.`), múltiples letras, entero 000–999, `\boxed{}`, `Yes`/`No` final.
- **Estadística**: *bootstrap* simple y **pareado** (10.000 remuestreos por defecto, Tabla B.11) e IC percentil; voto mayoritario.
- **Valores de referencia**: `references.yaml` por módulo, donde cada valor lleva su cita (`§2.4.2, Tabla 2.2`). Los informes muestran dos columnas separadas, **Medido** y **Referencia (memoria)**, y nunca se mezclan. Un test comprueba que ningún informe escribe un valor de referencia en la columna "Medido".

### 3.9 `core.text`
n-gramas, *shingles* de k tokens, MinHash/LSH (`datasketch`), Jaccard, normalización (sin puntuación, minúsculas, sin números), descontaminación por 8-gramas e índice de n-gramas para diversidad léxica.

### 3.10 `core.jobs`: lanzador de trabajos (Fase 2)
`JobRunner` con backends `local` (subproceso), `slurm` (plantillas `sbatch`) y `kubernetes` (manifiestos Job). Lo usan:
- los barridos (malla de escalado de EntiGraph, proporciones sintéticas de SBP, trabajos ANN por fragmento);
- el Scheduler/Worker del researcher.

Un trabajo es `{id, command, resources, env, inputs, outputs, timeout}` y es idempotente por `id` (hash del contenido).

### 3.11 `core.logging`
`rich` en consola, `metrics.jsonl` siempre y wandb opcional (`tracking.wandb: on|off`).

### 3.12 Pipelines reanudables (Fase 2; el directorio de ejecución ya existe en `core.run`)
Cada comando de alto nivel (`csia entigraph run`, …) se expresa como una lista de **etapas**. Una etapa:
- declara sus entradas y salidas como URIs de `Storage`;
- deja un marcador `_SUCCESS` con el hash de su config;
- se salta con `--resume` si su marcador existe y la config no ha cambiado.

Además, con `--dry-run` cada etapa imprime su plan y su `CostEstimate`.

Directorio de un *run*:
```
<storage.root>/<modulo>/<experimento>/<run_id>/
  config.resolved.yaml   manifest.json   metrics.jsonl   cost.json
  stages/<etapa>/{_SUCCESS, outputs…}
  checkpoints/   reports/
```

---

## 4. Módulo 1: `csia.entigraph` (Cap. 2, Ap. A)

Implementado en la Fase 2. Guía, etapas del pipeline, configs y estado: [modules/entigraph.md](modules/entigraph.md).

```
corpus (QuALITY | Coursera | genérico) ──► synth.entigraph
   │                                         1. entity_extraction (JSON robusto, ≤N reintentos)
   │                                         2. pares (todos) + tripletas (subconjunto con presupuesto)
   │                                         3. relation_analysis → D_EntiGraph (resumen fuera por defecto, D-EG-2)
   │                                         · async, ledger por doc/par/tripleta, presupuesto de tokens
   │                                         · estadísticas por documento (Fig. A.1)
   │                                         · --use-released-corpus (HF)
   ├─ synth.rephrase / synth.qa_sft (líneas base)
   ▼
 core.data.pack ──► train.cpt  (core.train; replay RedPajama con moneda por lote)
                    train.instruct (UltraChat, opcional)
                    scale: malla de tamaños → core.jobs → recolección (Fig. 2.2)
   ▼
 eval.closed_book_qa (5-shot CoT, 64 muestras, elegir una válida al azar)
 eval.summarization (juez de afirmaciones atómicas; prompts versionados)
 eval.rag (troceado + metadatos, embeddings, FAISS L2, K=128, rerank, top-k, malla)
 analysis.lexical_diversity · analysis.factuality_sample (CSV para anotar)
 theory.toy_model · theory.bounds · theory.mixture_exp_fit   (numpy/scipy, sin LLM)
```
- `prompts.py` contiene los prompts literales del Ap. A.6/A.7, con la atribución CC BY 3.0.
- Los embeddings y el *reranker* del RAG son interfaces (`Embedder`, `Reranker`) con implementación remota (OpenAI/Cohere) y local (sentence-transformers / cross-encoder), además de un `HashEmbedder` para tests.

## 5. Módulo 2a: `csia.s1` (§3.1, §4.4, Ap. B.4, C.3)

Implementado en la Fase 3. Guía, etapas del pipeline, configs y estado: [modules/s1.md](modules/s1.md).

```
data.collect (un cargador por fuente, Tabla B.13) ─► data.traces (maestro configurable vía core.llm)
  ─► data.decontam (8-gramas vs MATH500/GPQA-Diamond/AIME24) + dedup
  ─► data.filters: calidad (errores API, formato por regex configurables)
                   dificultad (Qwen2.5-7B/32B vía Generator o API; juez Yes/No del Ap. B.4.4)
  ─► data.domains (clasificación MSC 2020 con LLM)
  ─► data.select (Algoritmo 2 exacto; ablaciones 1K-random/diverse/longest, 59K-full)
  ─► train.sft (core.train, masking=response_only; delimitadores think/answer)
  ─► infer.budget_forcing (sobre core.infer.continue_generation; máx./mín.; "Wait"; num_ignore)
  ─► eval (AIME24, MATH500, GPQA Diamond; pass@1 greedy; voto mayoritario como línea base paralela)
```
- Budget forcing es un `BudgetForcingController` con dos estrategias para suprimir el fin del pensamiento: `logits_processor` (HF) y `stop_and_trim` (vLLM). Un test verifica que ambas producen el mismo número de inserciones de "Wait".
- El determinismo del Ap. C.3 se fija en la config: `eval.dtype`, `eval.batch_size`, `eval.tensor_parallel`, `eval.continuation_strings`.

## 6. Módulo 2b: `csia.sbp` (§3.2–3.6, Ap. B.1–B.3)

Implementado en la Fase 4. Guía, etapas del pipeline, configs y estado: [modules/sbp.md](modules/sbp.md). Hay tres cambios respecto al diseño de la Fase 0:
- **Modelo.** `model.llama_qknorm` instancia `Qwen3ForCausalLM` de `transformers`, que es exactamente Llama 3 + QK-norm, en lugar de una implementación propia (D-SBP-12).
- **Sin destilación.** La comprobación se hace con `synth_tune.init_from=baseline`, `synthesize.generate.model=synthesizer` y ficheros de procedencia (D-SBP-16).
- **Cómputo igualado.** `CorpusMixture` es un `StepPlanner` que el `Trainer` acepta como plan (D-CORE-7).

```
data.dclm → clean (saltos de línea, URLs largas, ftfy) → filtro ≤4.096 tokens → muestreo D_pretrain
data.tokenizer_train (BPE 49.152) → data.pack (.bin + índice de documentos)
model.llama_qknorm (PreTrainedModel + PretrainedConfig; SDPA; tiny/small/3b/6b)
train.pretrain (línea base / repetición / oráculo)
pairing.embed (Qwen3-Embedding-0.6B | HashEmbedder) → ann_faiss | ann_scann (trabajos por fragmento, Fig. B.1)
   → threshold (α) → dedup_shingles (13 tokens, SentencePiece) → D_ST
synth.synthesizer_tune (d1 <sep> d2, masking=after_separator, init desde línea base, lr constante)
analysis.mideval (puerta: bloquea la síntesis completa si no supera los umbrales)
synth.generate (d1 uniforme, T=1.0, top-p 0.9; vLLM|HF) → synth.filter_repetition
train.compute_matched: CorpusMixture(real, synth, budget_tokens, synth_tokens)
eval.perplexity · eval.mmlu_ppl · eval.qa_harness (lm-eval)
analysis.quality_metrics · random_pairs · concepts
```
- **`CorpusMixture`** es la pieza crítica. Garantiza, y los tests lo comprueban:
  1. el total de tokens vistos coincide exactamente entre línea base, oráculo y SBP;
  2. ningún documento sintético se repite;
  3. los documentos reales rellenan el resto, repetidos con un factor que se informa.
- **Sin destilación**: el validador de `SBPConfig` exige que `synthesizer.init_from` apunte al *checkpoint* de la línea base del mismo experimento y que `synthesizer.backend ∈ {hf, vllm}` con pesos locales. Los LLM externos solo aparecen en las secciones `analysis.*` (jueces).
- ANN distribuido: cada fragmento (claves × valores) es un `Job` de `core.jobs`; la agregación por clave conserva el top-k (200).

## 7. Módulo 3: `csia.researcher` (Cap. 4, Ap. C)

Implementado en la Fase 5. Guía, comandos, entornos y estado: [modules/researcher.md](modules/researcher.md); seguridad: [SECURITY.md](SECURITY.md). Hay dos cambios respecto al diseño de la Fase 0:
- **GRPO.** Su evaluador protegido toma el máximo sobre *checkpoints* guardados, en lugar de evaluar dentro del bucle de entrenamiento (D-RES-23).
- **Datos de los entornos.** Se montan desde `$CSIA_ENV_DATA`, y los de validación solo en la evaluación (D-RES-22).

```
             ┌──────────── search (best_of_n | evolutionary | annealing | rl) ────────────┐
             │   I_t = Ideator(env.context(), historial D<t)  ─►  env.value_batch(I_t)    │
             └───────────────────────────────────────────────┬──────────────────────────┘
                                                             ▼
   AIResearchEnv.value_batch ──► executor (servicios desacoplados por Storage + cola SQLite)
     Implementer: idea → 10 diffs en paralelo (LLM ejecutor, código completo en el prompt)
                  → validación de diff → `patch --dry-run` → ≤2 auto-revisiones con el log
                  → primer diff que aplica → .zip → bucket pending/ (+ metadatos)
     Scheduler:   sondeo periódico → idempotencia por hash → lee resources.yaml → prepara Job
     Worker:      Sandbox.run(run.sh) → eval protegido (fuera del árbol editable, hash verificado)
                  → results/ (métrica, logs, idea, diff) | fallo → value=None ; timeouts duros
```
- **Entornos** (`envs/<nombre>/`). Hay tres: `toy` (CPU, < 30 s), `grpo` y `nanogpt`. Cada uno tiene:
  - `ENV.md`: lo que va en `context()`;
  - `editable/`: el código que ve y modifica el LLM. Incluye `run.sh`, con el comando de lanzamiento y los hiperparámetros, porque en la memoria el lanzador es editable (DECISIONS D-RES-8);
  - `protected/`: `harness.sh` (envuelve `run.sh` con *timeout* y límites), `eval.sh`, el evaluador y los datos de validación. Nunca se renderizan en el prompt; se montan en solo lectura fuera del árbol editable y se verifica su hash;
  - `resources.yaml`.
- **`value` siempre se maximiza**: exactitud en GRPO y 1/pérdida en nanoGPT (D-RES-2). En nanoGPT, el evaluador protegido carga los pesos que exporta el candidato y aplica hiperparámetros congelados e inferencia token a token.
- `render_codebase` muestra números de línea (D-RES-9).
- **Sandbox** (interfaz `Sandbox.run(workdir, cmd, limits, mounts) -> ExecResult`):
  - `DockerSandbox`: efímero, sin red, usuario no root, raíz de solo lectura, límites de CPU/RAM/GPU/pids/tiempo, `protected/` montado en solo lectura fuera del árbol;
  - `ApptainerSandbox` para Slurm;
  - `SubprocessSandbox` para `smoke` y tests: directorio temporal, entorno vacío de credenciales, límites del SO (rlimits en POSIX; Job Objects en Windows) y bloqueo de red. **No es aislamiento fuerte**; está documentado en SECURITY.md.
- **Validación de diffs** (antes de cualquier `patch`): rechaza rutas absolutas, `..`, enlaces simbólicos, binarios, ficheros fuera de `editable/` y cualquier fichero protegido.
- **Búsqueda evolutiva** (Algoritmo 1 literal: `r > β`, `N_exp = ⌊a·N/100⌋`):
  - estado persistido por época en `search/epoch_<t>.jsonl`, reanudable;
  - `num_batches` cuenta los lotes totales, incluido `D₀` (D-RES-4);
  - calendario `a(t)` configurable (D-RES-5);
  - `SubsampleToContext` con un presupuesto de tokens del contexto.
- **RL** (opcional): interfaz `PolicyTrainer` (backends `mock`, `hf` y Tinker, D-RES-27), recompensa = `env.value` (0 si falla).

---

## 8. CLI

`csia <modulo> <comando> [--config X.yaml] [--set k=v]… [--dry-run] [--resume] [--yes]`

| Módulo | Comandos |
|---|---|
| `entigraph` | `run`, `synth`, `train`, `eval`, `scale`, `rag`, `theory` |
| `s1` | `collect`, `select`, `train`, `eval`, `budget-force` |
| `sbp` | `prep`, `tokenizer`, `pretrain`, `pair`, `synth-tune`, `synthesize`, `joint`, `eval`, `analyze` |
| `researcher` | `implement`, `schedule`, `work`, `search`, `best-of-n`, `rl`, `analyze` |
| `reproduce` | `list`, `show`, `run`, `docs`, `report` (§11) |

`run` (en cada módulo) encadena el pipeline `smoke` de extremo a extremo.

## 9. Pruebas

| Nivel | Qué | Dónde corre |
|---|---|---|
| `tests/unit/` | funciones puras, parsers, máscaras, presupuestos, Algoritmos 1 y 2, cotas y simulación teórica | CPU, segundos |
| `tests/integration/` | `smoke` de extremo a extremo por módulo, con `MockLLM` y modelos diminutos | CPU, < 10 min por módulo |
| `tests/security/` | diffs maliciosos, acceso a ficheros protegidos, acceso a red desde el candidato | CPU |

Marcadores `pytest`: `slow`, `gpu` (se salta sin CUDA), `network` (prohibido por defecto) y `posix_only`.

## 10. Dependencias y *extras*

- **Base** (basta para `smoke`): torch (CPU), transformers, datasets, accelerate, tokenizers, sentencepiece, pydantic, typer, rich, tenacity, numpy, scipy, datasketch, faiss-cpu, fsspec, pyyaml, ftfy, anthropic, openai, httpx.
- **Extras**:

  | Extra | Contenido |
  |---|---|
  | `[gpu]` | vllm, flash-attn opcional |
  | `[rag]` | cohere, sentence-transformers |
  | `[ann]` | scann (solo Linux) |
  | `[research]` | docker SDK |
  | `[eval]` | lm-eval |
  | `[cloud]` | s3fs, gcsfs |
  | `[tracking]` | wandb |
  | `[plot]` | matplotlib (figuras de `csia reproduce`) |
  | `[dev]` | ruff, mypy, pytest, pytest-xdist, pre-commit, matplotlib |

## 11. Reproducción: `csia.reproduce` (Fase 6)

`csia.reproduce` orquesta, igual que `csia.cli`, y por eso puede importar los cuatro módulos; ningún módulo lo importa a él.

- **Registro** (`results/<módulo>.yaml`, validado con pydantic). Cada tabla o figura principal de la memoria tiene:
  - sus pasos `csia …` por escala;
  - el hardware, el tiempo y el coste de API, citados o estimados con la base explícita (DECISIONS D-REP-2 y D-REP-3);
  - las notas.
- **Ejecución** (`runner.py`). Cada paso es un proceso `python -m csia.cli …`, que libera la memoria entre pasos y es exactamente el comando documentado. Los *pipelines* se reanudan por etapas, así que los resultados que comparten ejecución no la repiten. `{work}` es el directorio de trabajo del resultado (`artifacts/reproduce/<escala>/<id>`).
- **Extractores** (`extract/<módulo>.py`). Una función por resultado: lee `reports/summary.json` y los ficheros de etapa de los directorios de ejecución y devuelve tablas (`core.eval.Report`, con columnas Medido y Referencia separadas) y paneles de figura. Si falta lo necesario lanzan `NotAvailable`; nunca rellenan huecos.
- **Salida** (`render.py`). Escribe `reports/<escala>/<id>.md`, `.json` y `.png` (matplotlib es opcional; sin él no hay PNG). En las figuras, los valores de la memoria van con estilo propio y la etiqueta «(memoria)».
- **Documentación generada** (`docs.py`). Genera las tablas de [REPRODUCTION.md](REPRODUCTION.md) y `scripts/reproduce/<id>.sh`; un test comprueba que están al día. El estado de cada resultado se deduce de los JSON de `reports/` (D-REP-1).
- **Informe** (`report.py`). `csia reproduce report` reúne en `reports/dev_results.md` todo lo construido, con el entorno de ejecución.

