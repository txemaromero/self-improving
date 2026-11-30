# Módulo `csia.sbp`: Synthetic Bootstrapped Pretraining

Implementa los §3.2–3.6 y los Apéndices B.1–B.3 de la memoria. SBP aprende la relación entre documentos vecinos del propio corpus de preentrenamiento y la usa para sintetizar un corpus nuevo, **sin destilación**: el sintetizador sale de la línea base preentrenada sobre el mismo D_pretrain. Los modelos de 3B y 6B entrenados con cómputo igualado (200B y 1T tokens) se comparan con una línea base de repetición y con un oráculo de datos únicos.

Las decisiones y discrepancias están en [DECISIONS.md](../DECISIONS.md): D-SBP-1 a D-SBP-11 (Fase 0), D-SBP-12 a D-SBP-20 (Fase 4), D-CORE-7 y D-CORE-8. La verificación línea a línea, con la Tabla B.9, la Fig. B.1, los dos prompts literales y todas las tablas de referencia, está en [verification/sbp.md](../verification/sbp.md).

## Mapa memoria → código

| Memoria | Código |
|---|---|
| §3.4.1: DCLM deduplicado, limpieza (saltos de línea, URLs largas, Unicode), ≤ 4.096 tokens | `data/clean.py`, `data/dclm.py` (`build_pool`, `split_pool`) |
| §3.4.2: D_pretrain uniforme de 10B / 50B; oráculo de 200B / 482B | `data/dclm.py` (`select_documents`, D-SBP-14) |
| §3.4.1: BPE de 49.152 tokens | `core.models.train_bpe_tokenizer` (con `<\|sep\|>`) |
| §3.4.1, Tabla B.9: Llama 3 + QK-norm, GQA, RoPE 5e5, 3B / 6B | `model/llama_qknorm.py` (`Qwen3ForCausalLM`, D-SBP-12) |
| §3.4.2: 8M tokens/paso, coseno 1e-2 → 5e-5, 5 % de calentamiento | `train/pretrain.py`, `configs/sbp/*_paper.yaml` |
| §3.4.2: cómputo igualado, repetición 20×, sintéticos nunca repetidos | `train/compute_matched.py` (`CorpusMixture`, D-SBP-13) |
| §3.3.2, Ap. B.1.1, Fig. B.1: Qwen3-Embedding-0.6B, ScaNN 8 bits, 1.024 × 32 fragmentos, top-200 | `core/embed.py`, `pairing/{embed,ann_faiss,ann_scann,sharded}.py` (D-SBP-17) |
| Ec. 3.2, Ap. B.1.1: α > 0,75; *shingles* de 13 tokens con SentencePiece | `pairing/threshold.py`, `pairing/dedup_shingles.py` |
| Fig. B.2: histograma y tasas por intervalo | `pairing/analysis.py` |
| Ec. 3.3, Ap. B.1.1: `d1 <sep> d2`, pérdida solo en `d2`, contexto 8.192, lr constante 5e-6 | `synth/format.py`, `synth/synthesizer_tune.py` (D-SBP-15) |
| §3.2: prohibida la destilación | `synth/provenance.py` (D-SBP-16) |
| §3.3.2, Ap. B.1.1: `d1` uniforme, T = 1,0, top-p 0,9, filtro de repeticiones | `synth/generate.py` |
| Ap. B.2.3: *mideval* (Pair-relevance, Pair-novelty, Non-repetition) | `analysis/mideval.py` (D-SBP-3, D-SBP-18) |
| §3.5.2, Tabla 3.3, B.2.2: Repetition, Duplicate@1M, Non-factual, Pair-irrelevance, Pair-copying | `analysis/quality_metrics.py`, `analysis/prompts/` |
| §3.6, B.2.1, Tablas 3.4 y B.2–B.4: conceptos latentes | `analysis/concepts.py` |
| Ap. B.1.3, Tabla B.1: pares aleatorios | `analysis/random_pairs.py` |
| §3.4.1: perplejidad (OWT2, LAMBADA, MMLU 5-shot) y QA | `eval/{perplexity,mmlu_ppl,qa_harness}.py` (D-SBP-7, D-SBP-19) |
| Tabla 3.2: línea base, Δ SBP, Δ oráculo, % capturado | `eval/report.py`, `eval/config.py` (`build_report`) |

## Pipeline

`csia sbp run` ejecuta estas etapas, reanudables:

```
pool → tokenizer → split → pack → baseline → oracle → pairing → synth_tune → mideval → synthesize → sbp → eval → analysis → report
```

**Por subcomando**, cada uno ejecuta el pipeline hasta una etapa:
- `csia sbp prep`: hasta `split`;
- `csia sbp tokenizer`: hasta `tokenizer`;
- `csia sbp pretrain`: hasta `oracle`;
- `csia sbp pair`: hasta `pairing`;
- `csia sbp synth-tune`: hasta `synth_tune`;
- `csia sbp synthesize`: hasta `synthesize`, pasando por *mideval*;
- `csia sbp joint`: hasta `sbp`;
- `csia sbp eval`: hasta `eval`;
- `csia sbp analyze`: todo.
- `csia sbp pair-analysis`: todo y, además, las etapas `pair_bins` (Fig. B.2b/c) y `random_pairs` (Tabla B.1) del apéndice (D-REP-12). Juzgan con LLM, así que estiman el coste y exigen `--yes`.

Con `--dry-run`, cualquier subcomando muestra los pasos y los tokens de cada brazo, el factor de repetición y la fracción sintética, sin ejecutar nada.

**Invariantes, comprobadas en tests:**
- los tres brazos ven exactamente los mismos pasos y tokens;
- ningún bloque sintético se usa dos veces;
- los reales se consumen por épocas;
- la máscara de `d2`;
- la puerta de *mideval* bloquea la síntesis.

**Sin destilación.**
- La config rechaza cualquier generador que no sea el sintetizador.
- Cada modelo lleva `sbp_provenance.json` con su papel y el *hash* de D_pretrain.
- El *synthesizer-tuning* y la síntesis comprueban esa procedencia antes de empezar.

**Coste.**
- Solo *mideval* y `analysis` llaman a LLM, y solo como jueces.
- Ambas etapas estiman el coste y exigen `--yes` por encima del umbral.
- El *embedder* corre en local.

**Informe.** Incluye:
- la Tabla 3.2, con línea base, Δ SBP, Δ oráculo y % del Δ del oráculo, frente a las referencias de la escala (`eval.report_scale`);
- los brazos del barrido de mezcla (Ap. B.1.2);
- los puntos de pérdida frente a cómputo (Fig. 3.3), a partir de las instantáneas;
- el resumen del cómputo igualado;
- el embudo del emparejado;
- *mideval*, con Pair-novelty por *checkpoint*;
- la síntesis;
- la Tabla 3.3 con la Tabla B.5.

## Escalas

- **`smoke`** (`scale200b_smoke.yaml`):
  - CPU, unos 2,5 minutos, sin descargas;
  - corpus temático generado (D-SBP-20), BPE de 1.024 tokens y modelo `tiny`;
  - D_pretrain de 6K tokens, 60 pasos (20× D_pretrain) por brazo y 37,5 % sintético;
  - `HashEmbedder` con FAISS exacto en 4 × 2 fragmentos;
  - jueces `MockLLM`.
  - `mixture_smoke.yaml` añade el barrido de mezcla.
- **`dev`** (`scale200b_dev.yaml`):
  - 1 GPU y acceso a HF;
  - modelo `small` (≈ 236M parámetros), D_pretrain de 50M tokens sacado de `Zyphra/dclm-dedup`, presupuesto de 1B tokens;
  - Qwen3-Embedding-0.6B en GPU, síntesis con vLLM y juez real.
- **`paper`:**
  - `scale200b_paper.yaml` (3B, 200B/10B, 75B sintéticos), `scale1t_3b_paper.yaml` (1T/50B, 125B) y `scale1t_6b_paper.yaml` (6B, 250B);
  - `mixture_paper.yaml`: barrido {0, 25, 50, 75, 100}B; para 1T, `--set pretrain.sweep_synth_tokens=[…]`.
  - Requisitos: clústeres de TPU/GPU (11K–265K horas TPU-v5p por preentrenamiento, 2,5K–8,4K horas B200 de síntesis) y copias locales de OWT2, LAMBADA y MMLU.

La memoria advierte que SBP «cannot be scaled down» (§3.7.1). En `smoke` y `dev` se comprueba la maquinaria, no la ganancia.

## Estado

**Verificado en CPU:**
- limpieza y muestreo;
- la arquitectura: recuento de parámetros de 3B/6B y QK-norm;
- `CorpusMixture` con los números de la escala 200B;
- emparejado distribuido igual a la búsqueda exacta;
- umbral, *shingles* y SentencePiece;
- máscara y *synthesizer-tuning*;
- síntesis con filtro;
- *mideval* y métricas de calidad con jueces simulados;
- perplejidad, MMLU-ppl y opción múltiple;
- el pipeline `smoke` de punta a punta.

**No ejecutado** (sin GPU ni acceso a HF):
- `dev` y `paper`;
- vLLM (síntesis y *embeddings*);
- ScaNN (solo Linux);
- lm-evaluation-harness;
- los jueces reales.

## Reproducción de las tablas y figuras

`csia reproduce run <id> --scale smoke|dev|paper` reconstruye cada resultado de este módulo. Los comandos, el hardware, el tiempo, el coste y el estado de cada uno están en [REPRODUCTION.md](../REPRODUCTION.md), y las decisiones en DECISIONS §10.
