# Módulo `csia.entigraph`: Synthetic Continued Pretraining con EntiGraph

Implementa el Capítulo 2 y el Apéndice A de la memoria: enseñar a un LM preentrenado el conocimiento de un corpus pequeño generando un corpus sintético grande y diverso (EntiGraph) y haciendo preentrenamiento continuado (CPT) sobre él.

Las decisiones y discrepancias con la memoria están en [DECISIONS.md](../DECISIONS.md), entradas D-EG-1 a D-EG-24. La verificación línea a línea está en [verification/entigraph.md](../verification/entigraph.md).

## Mapa memoria → código

| Memoria | Código |
|---|---|
| §2.2.2, Ap. A.1, A.6.1: EntiGraph (entidades → pares y tripletas) | `synth/entigraph.py`, `synth/parsing.py`, `synth/prompts.py` |
| §2.4.1, Ap. A.3, A.6.2: líneas base Rephrase y QA SFT; Raw CPT | `synth/rephrase.py`, `synth/qa_sft.py`; `synth.method=raw` |
| Corpus EntiGraph publicado | `synth/released.py` (`synth.method=released`) |
| §2.3, Ap. A.1: QuALITY | `data/quality.py` |
| §2.5.3: Coursera Exam QA | `data/coursera.py` |
| Corpus propio del usuario | `data/generic_corpus.py` |
| Ap. A.2: *replay* RedPajama, UltraChat | `data/redpajama.py`, `data/ultrachat.py` |
| Ap. A.2: CPT con *replay* (moneda por lote) | `train/cpt.py` sobre `csia.core.train.Trainer` |
| §2.4.3, Ap. A.2: *instruction tuning* | `train/instruct.py` |
| §2.4.2, Ap. A.7.1: QA de libro cerrado (5-shot CoT, 64 muestras, una válida al azar) | `eval/closed_book_qa.py` |
| §2.4.3, Ap. A.7.2: resúmenes con juez (afirmaciones atómicas) | `eval/summarization.py`, `data/squality.py`, `prompts/summary_*_v1.txt` |
| §2.6, Ap. A.4: RAG de libro abierto, Recall@8, Oracle RAG | `eval/rag.py`, `eval/retrieval.py`, `prompts/quality_retrieval_icl.txt` |
| §2.5.2, Tabla 2.3: diversidad léxica | `analysis/lexical_diversity.py` |
| §2.5.2: muestra de factualidad | `analysis/factuality_sample.py` |
| §2.7, Ap. A.5: modelo de juguete, Teorema 1, mezcla de exponenciales | `theory/toy_model.py`, `theory/bounds.py`, `theory/mixture_exp_fit.py` |
| Fig. 2.2: malla de escalado | `scale.py` (lanza trabajos con `csia.core.jobs`) |

## Pipeline

`csia entigraph run` ejecuta estas etapas, cada una reanudable (`--resume`, por defecto) con su marcador `_SUCCESS`:

```
data → synth → tokenizer → pack → base → cpt → instruct → eval_qa → eval_rag → eval_summarization → analysis → report
```

- **Coste.** Solo `synth`, `eval_rag` (embeddings y *rerank*) y `eval_summarization` (juez) pueden llamar a APIs de pago. Antes de hacerlo calculan una estimación; si supera `cost.confirm_threshold_usd`, exigen `--yes`. `--dry-run` muestra el plan y el coste sin ejecutar nada.
- **Salida.** Cada ejecución escribe en `artifacts/entigraph/<nombre>/<nombre>-<hash>/`:
  - `config.resolved.yaml` y `manifest.json`;
  - `stages/<etapa>/`: corpus sintético, `ledger.sqlite`, *checkpoints*, JSONL por pregunta, CSV de factualidad…;
  - `reports/report.md`: columnas **Medido** y **Referencia (memoria)** separadas;
  - `reports/summary.json`.

## Experimentos y escalas

| Config | Qué reproduce |
|---|---|
| `quality_{smoke,dev,paper}.yaml` | EntiGraph CPT en QuALITY (Fig. 2.2 a 455M tokens) |
| `raw_*`, `rephrase_*`, `qa_sft_*` | Líneas base Raw CPT (4 épocas), Rephrase (38M) y QA SFT (28M) |
| `coursera_*` | Coursera Exam QA (Fig. 2.5) |
| `scale_*` | Malla de escalado y ajuste de mezcla de exponenciales (Fig. 2.2 / A.2) |
| `rag_*` | RAG de libro abierto y Oracle RAG (Tabla 2.4) |
| `summarization_*` | Resúmenes de libro cerrado (Fig. 2.3) |

Lo que cambia según la escala:

- **`smoke`.** CPU, `MockLLM`, corpus sintético de prueba y modelo Llama diminuto: comprueba la fontanería de punta a punta en ~4 min. Las exactitudes son ≈ 0, porque el modelo diminuto no produce respuestas con el formato `Answer: X.`, y el informe lo deja indicado.
- **`dev`.** 1 GPU. Síntesis con Llama 3.1 8B Instruct servido por vLLM (el generador de la ablación §2.5.1) y Qwen2.5-0.5B como modelo base. Necesita acceso a Hugging Face (D-ENV-2).
- **`paper`.** Los hiperparámetros exactos de la memoria: `gpt-4-turbo`, Llama 3 8B, 8×H100.

```bash
csia entigraph run   -c configs/entigraph/quality_smoke.yaml       # criterio de aceptación §5.8
csia entigraph run   -c configs/entigraph/quality_paper.yaml --dry-run
csia entigraph synth -c configs/entigraph/quality_dev.yaml          # solo el corpus sintético
csia entigraph rag   -c configs/entigraph/rag_smoke.yaml
csia entigraph scale -c configs/entigraph/scale_smoke.yaml [--dry-run] [--no-resume]   # malla: plan y coste con --dry-run (D-EG-25)
csia entigraph theory bounds|toy|fit [--bfs-graph current]          # §2.7 / Ap. A.5
csia entigraph factuality-score <csv anotado>                       # §2.5.2
```

## Estado

**Verificado:**
- todos los `smoke` en CPU (EntiGraph, RAG y resúmenes);
- tests unitarios de cada pieza, incluidas las cotas, el modelo de juguete y el ajuste de la teoría;
- el test de integración del pipeline completo con reanudación.

**No ejecutado en este entorno** (sin GPU y sin acceso a Hugging Face):
- todo `dev` y `paper`;
- `VLLMGenerator`;
- `--use-released-corpus`.

**Pendiente de dato del usuario:**
- el precio de `gpt-4-turbo` en `src/csia/core/llm/pricing.yaml` (D-LLM-4);
- el acceso a Hugging Face (D-ENV-2).

## Reproducción de las tablas y figuras

`csia reproduce run <id> --scale smoke|dev|paper` reconstruye cada resultado de este módulo. Los comandos, el hardware, el tiempo, el coste y el estado de cada uno están en [REPRODUCTION.md](../REPRODUCTION.md), y las decisiones en DECISIONS §10.
