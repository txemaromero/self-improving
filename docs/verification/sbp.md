> **Informe de verificación de la Fase 0** (módulo `sbp`), generado leyendo `docs/memoria.pdf`.
> Los números de línea (`L…`, `m.…`, `l.…`) se refieren a `pdftotext -enc UTF-8 -layout docs/memoria.pdf`.
> Las imágenes renderizadas que se citan eran temporales y no se conservan. Las decisiones derivadas están en [../DECISIONS.md](../DECISIONS.md).

# Phase 0 verification: Module 2b (SBP), the initial specification, §7 (lines 250–304), vs thesis

Sources: `memoria.txt` (pdftotext -layout; every line number below refers to this file) and `docs/memoria.pdf`.
Pages rendered with PyMuPDF to `scratchpad/sbp_png/` (Table 3.2 = PDF page index 58, Fig 3.3 = 59, Table 3.3 = 62,
App. B start = 115, Fig B.1/B.2 = 116, Fig B.3–B.5 = 118–120, Tables B.1–B.5 = 121–123, prompts = 121–125, B.8 = 127, B.9/B.10 = 129).
Thesis ranges read in full: §3.2–3.7 (2067–2824) and App. B.1–B.3 (4885–5662). Bibliography and intro were consulted only for identifiers.

Status legend: **CONFIRMED**; **DISCREPANCY** (thesis value given; the thesis wins); **NOT IN THESIS** (the spec adds it, so it is an implementation choice); **AMBIGUOUS** (the thesis is unclear or contradicts itself).

---

## (a) Item-by-item verification table

### §7.1 Fundamental constraint

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| No distillation | Synthesizer trained only on `D_pretrain`, initialised from the checkpoint pretrained on `D_pretrain` | "The defining constraint is that distillation is forbidden—the data synthesizer is trained from the same pretraining corpus, not from a stronger external model." The synthesizer is initialised "at the pretrained checkpoint (3.1)". | §3.2, 2076–2079; §3.3.2, 2199–2200, 2224–2225; §1 intro 767–771 | CONFIRMED |
| No external LM generates training data; external LLMs only as judges | External LMs allowed only as analysis judges | No LM generates data. However, an **external embedding model (Qwen3-Embedding-0.6B, served with vLLM) sits in the data loop** because it builds `D_ST`. The thesis calls this a limitation: "An ideal implementation of SBP would only rely on the 3B-parameter model and the pretraining dataset itself to curate the paired synthesizer-tuning dataset." An external LM-as-judge also gates every large synthesis run (mideval). | §3.7.1, 2756–2767; B.2.3, 5414–5419 | CONFIRMED (caveat): the config check must allow the external embedder and judges and reject only external *generators* |
| Config check that fails on an external generator | Required | — | — | NOT IN THESIS (spec addition, consistent with the thesis) |

### §7.2 Data

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Source corpus | DCLM-baseline deduplicated by Zyphra, ~769B tokens | "The original 4T token DCLM-baseline split contains roughly 80% duplicates, as reported by Zyphra [2024]. We therefore begin with the de-duplicated dataset, which consists of 769B tokens." The bibliography gives "Zyphra. Zyda-2, a 5 trillion token high-quality dataset, 2024. URL https://huggingface.co/datasets/Zyphra/dclm-dedup" | §3.4.1, 2258–2263; bib 9089–9090 | CONFIRMED (HF id `Zyphra/dclm-dedup`) |
| Cleaning steps | Normalise repeated newlines, remove long URLs, fix broken Unicode with `ftfy` | "normalizing repeated line breaks, removing long URL links, and fixing malformed Unicode characters". The thesis names no tool and gives no URL-length threshold. | §3.4.1, 2263–2264 | CONFIRMED (steps). `ftfy` and any "long URL" threshold are NOT IN THESIS. |
| Length filter | Drop documents > 4,096 tokens | "we additionally filter out the documents whose length is above 4,096 tokens, allowing both d1 and d2 to fit into the context window [8,192]". The thesis does not say which tokenizer does the counting (presumably the custom BPE). | §3.4.1, 2264–2267 | CONFIRMED |
| Resulting pool | 582M docs, 482B tokens | "582M high-quality documents Dpretrain totaling 482B tokens" | 2246–2247, 2268–2269 | CONFIRMED |
| `D_pretrain` sizes | 10B (200B-scale), 50B (1T-scale), sampled uniformly | "∥Dpretrain∥ =10B" (200B-scale); "∥Dpretrain∥ =50B" (1T-scale, both 3B and 6B); "sampled uniformly at random from the 582M documents pool". Document counts: \|D_pretrain\| = 12M (10B) and 60M (50B). | §3.4.2, 2318–2328; 2592–2593; B.1.1, 4902 | CONFIRMED |
| smoke/dev subsets (20M / 1B, TinyStories/FineWeb-Edu) | Allowed | Not discussed. The thesis warns: "SBP is inherently a large-scale algorithm that cannot be scaled down … if the model and dataset sizes are too small, the generated text may not even be coherent." | §3.7.1, 2775–2779 | NOT IN THESIS (spec addition; expect no SBP gain at tiny scale) |
| Tokenizer | Custom BPE, vocab 49,152, **trained on `D_pretrain`** | "we implement a customized BPE tokenization with a vocabulary size of 49,152." The thesis does not say what the tokenizer was trained on. | §3.4.1, 2280–2281; Table B.9 | CONFIRMED (BPE, 49,152). "Trained on D_pretrain" is NOT IN THESIS. |
| `.bin` memmap with document separators | Required | — | — | NOT IN THESIS |

### §7.3 Architecture

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Base architecture | Llama 3 + QK-norm | "We use the Llama 3 transformer architecture … with the notable exception of implementing a QK-norm on top of the existing design, which we empirically find to stabilize training." | §3.4.1, 2272–2274 | CONFIRMED |
| Pre-norm in attention and FFN | Yes | "we apply prenorm to both the attention and FFN blocks" | 2280 | CONFIRMED |
| RMSNorm | Yes | Not stated explicitly; only implied by "Llama 3 transformer architecture". | 2272 | NOT IN THESIS (implied by Llama 3) |
| SwiGLU | Yes | Not stated explicitly; implied by Llama 3. | 2272 | NOT IN THESIS (implied by Llama 3) |
| GQA | Yes | "Each layer employs grouped query attention with 24 query heads and 8 key/value heads." | 2275–2276 | CONFIRMED |
| RoPE θ | 5e5 | "RoPE … for queries and keys, with frequency 5e+5" | 2278–2279 | CONFIRMED |
| Pretraining context | 4,096 | "we use context window 4,096 for pretraining"; Table B.9 ℓ_context = 4096 (both models) | 2282–2283; Table B.9 (5612–5624) | CONFIRMED |
| 3B | 26 layers, d=3,072, 24 q / 8 KV heads, FFN 8,064 | 26 layers, hidden 3,072, 24 q / 8 kv, "The feedforward network (FFN) has hidden dimension 8,064"; Table B.9 agrees | 2274–2276, 2279–2280; Table B.9 | CONFIRMED |
| 6B | 32 layers, d=4,096, 32 q / 8 KV heads, FFN 13,056 | The text gives 32 layers, hidden 4,096, 32 query heads and FFN 13,056 but omits the KV heads. Table B.9 gives n_kv_heads = 8. | 2276–2278; Table B.9 | CONFIRMED |
| Vocab and context for both models | 49,152 / 4,096 | Table B.9: n_vocab = 49152 and ℓ_context = 4096 for both 3B and 6B | Table B.9 | CONFIRMED |
| Head dim, tied embeddings, norm eps, init, bias, dropout, z-loss | — (the task asks) | Not stated. Derived head dim = 3072/24 = 4096/32 = **128**. | — | NOT IN THESIS |
| tiny/small configs; PyTorch + `transformers` + vLLM serving; SDPA | Spec's choice | Pretraining ran on TPU v5p (2366–2367) and synthesis on vLLM/B200 (4981–4983). The framework is not stated. | — | NOT IN THESIS |

### §7.4 Pretraining recipe and compute matching

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Batch | 2,048 × 4,096 = 8M tokens/step | "batch size of 2,048 and a context window of 4,096, resulting in a throughput of 8M tokens per step" (exactly 8,388,608 = 2^23) | §3.4.2, 2363–2364 | CONFIRMED |
| LR schedule | Cosine, 5% warmup, peak 1e-2, decay to 5e-5 | "We apply a cosine learning rate scale with a 5% warmup to a peak learning rate of 1e-2, followed by subsequent decay to 5e-5 towards the end." Checked on the rendered page (PDF idx 57). | 2365–2366 | **CONFIRMED (exact numbers)** |
| Optimizer, betas, weight decay, grad clip | (the task asks) | Not stated anywhere in §3 or App. B | — | NOT IN THESIS |
| Same hyperparameters for baseline, oracle and SBP | Yes | "For both the repetition baseline and oracle upper bound at all scales … we adhere to this hyperparameter throughout the paper, including the SBP experiment" | 2363, 2368–2369 | CONFIRMED |
| Compute matching | 200B-scale: 200B total / 10B unique. 1T-scale 3B and 6B: 1T / 50B. | Same figures. Compute is controlled by "the total tokens seen during training". | 2314–2325 | CONFIRMED |
| Repetition baseline | `D_pretrain` ×20 | "in both 200B-scale and 1T-scale, we repeat the pretraining dataset Dpretrain 20 times" | 2332–2334 | CONFIRMED |
| Oracle, 200B-scale | 200B unique | "access to 200B unique tokens from our document pool of size 482B tokens" | 2354–2355 | CONFIRMED |
| Oracle, 1T-scale | The 482B unique tokens (surrogate justified in B.3.1) | §3.4.2: "we utilize all 482B unique tokens as the dataset". B.3.1: "we use **482B tokens repeated twice** as a proxy for training on 1T unique tokens". 2×482 = 964B ≠ 1T, and the thesis does not say how the remaining ~36B are filled. Justification: 2×200B vs 1×400B (Table B.8) "yield nearly identical performance". | 2355–2361; B.3.1, 5484–5489 | AMBIGUOUS (exact epoch count to reach 1T) |
| Synthetic documents never repeated | Yes | "with the principle that we do not repeat any synthetic documents during training"; "adhering to the principle of no repetition for synthetic data" | 2408, 2428 | CONFIRMED |
| 200B-scale mixture | 75B synthetic = 37.5%; real repeated 12.5× | "we spent 37.5% of it on the 75B synthetic tokens … and the remaining 62.5% on the real dataset Dpretrain repeated 12.5 times" | 2382–2383, 2408–2410 | CONFIRMED |
| 1T-scale mixture | Not in spec | ∥S∥ = **125B** for 3B (12.5%) and **250B** for 6B (25%). By derivation, real data is repeated 875B/50B = **17.5×** (3B) and 750B/50B = **15×** (6B); the thesis does not state these factors. | 2426–2428; 4988–4990; 5007–5008 | (omitted in spec; see (f)) |

### §7.5 Step 1: nearest-neighbour pairing

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Embedder | Qwen3-Embedding-0.6B, 1,024 dims | "we embed documents from Dpretrain as 1,024-dimensional vectors using Qwen3-Embedding-0.6B". §3.7.1 spells it "Qwen3-0.6B-Embedding" and says embeddings were computed with vLLM. Max input length and truncation are not stated. | B.1.1, 4892–4894; 2757, 2763–2764 | CONFIRMED |
| Normalisation and similarity | Unit sphere, inner product | "embeds each document as a quantized vector normalized to the unit sphere … we use inner-product similarity" | §3.3.2, 2204–2207 | CONFIRMED |
| ANN library | ScaNN 8-bit (optional); **FAISS IVF-PQ/HNSW as default** | "We then use ScaNN [Guo et al., 2020, Sun et al., 2023] with 8-bit quantization" (HNSW paper cited generically for ANN at 2204) | 4894–4895 | ScaNN CONFIRMED. FAISS default is NOT IN THESIS (spec addition). |
| Distributed design (Fig B.1) | 1,024 key shards, 32 value shards, √N leaves per value shard, salting (one searcher copy per key shard), aggregate top-200 per key | Same; see (c). The text reads "For each value vector, we build a ScaNN search tree with √N leaves, where N is the number of vectors in each value shard", where "value vector" evidently means value shard. | 4895–4902; Fig B.1 (4914–4936) | CONFIRMED |
| Cost | — | "top-200 nearest neighbor search over \|Dpretrain\| =60M documents within **155M CPU hours**" (as printed; looks implausibly large, possibly a typo for 155K) | 4901–4902 | AMBIGUOUS (does not affect implementation) |
| Threshold α | 0.75, configurable, gives `D_ST` | "At all scales, after obtaining the top 200 neighbors for each sample, we select pairs whose similarity score exceeds 0.75." Eq. 3.2 uses a strict ">". | 4904–4905; 2208–2210 | CONFIRMED |
| Near-duplicate removal | Normalise (strip punctuation, lowercase, remove numbers), SentencePiece, 13-token shingles on d1, drop the pair if ANY d1 shingle appears in d2 | "normalizes text by removing punctuation, converting to lowercase, and eliminating numbers, then tokenizes using SentencePiece. We then generate 'shingles' using 13-token sliding windows within d1. We discard training pairs if any shingle from d1 appears in d2." The SentencePiece model is not specified. | 4908–4910, 4938–4940 | CONFIRMED |
| Fig B.2 analysis | Similarity histogram; duplicate and relevance rate per bin with LLM judge | (a) histogram of **100K** subsampled pairs; (b) duplicate (Pair-copying) rate and (c) relevance rate, each from **1K pairs** subsampled around each similarity score, using "the metric defined in §3.5.2" (LM-as-judge). The y-axis of (c) is labelled "Pair-irrelevance (%)" although the caption says "Relevance rate", and the y-values are fractions (0–0.8) despite the "%" label. Data are at 200B-scale. | 4905–4908; 4964–4967 | CONFIRMED |

### §7.6 Step 2: synthesizer-tuning

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Objective | Maximise Σ log p_θ(d2\|d1), loss on d2 tokens only | Eq. 3.3, "which we obtain by summing over the log conditional probabilities corresponding to tokens from document d2" | 2213–2222 | CONFIRMED |
| Sequence format | `d1 <sep> d2` | The concatenation format and any separator or special token are not specified. | — | NOT IN THESIS |
| Context | 8,192 | "we cap the context window of the synthesizer-tuning (3.3) step at 8,192 tokens" | 2264–2265 | CONFIRMED |
| Several d2 per d1 | Yes | "Each document d1 can be associated with multiple instances of d2" | 2225–2227 | CONFIRMED |
| Initialisation | Baseline checkpoint | "we initialize pθ at the pretrained checkpoint (3.1)"; "We initialize the 3B-parameter model at the baseline checkpoint". The 6B case is implied by Table 3.3's 1T-scale (6B) row. | 2224; 4970 | CONFIRMED |
| LR and batch | Constant 5e-6; 16M tokens/step | "finetune with a constant learning rate of 5e-6 and a batch size of 16M tokens per step. We initially attempted cosine decay with a larger learning rate but found that a small, constant learning rate produces higher-quality generated text." | 4970–4973 | CONFIRMED |
| Checkpoints and Pair-novelty | Save several checkpoints, measure Pair-novelty on each | "We measure the Pair-novelty score (defined in §3.5.2) across different synthesizer-tuning checkpoints and find that longer training improves Pair-novelty." §3.5.2 does **not** define Pair-novelty; it defines Pair-copying. B.2.3 defines Pair-novelty as "whether the synthesized content differs substantively from near-duplicates", which implies Pair-novelty ≈ 1 − Pair-copying. | 4973–4974; 2503–2505; 5417–5418 | AMBIGUOUS (definition of Pair-novelty) |
| Steps or epochs | (the task asks) | Not given, apart from "longer training improves Pair-novelty". The optimizer is not given either. | — | NOT IN THESIS |

### §7.7 Step 3: synthesis at scale

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Hierarchical sampling | d1 uniform from `D_pretrain`, then d2 ~ p_θST(·\|d1) | "Sample the seed document d1 from Dpretrain uniformly at random; Sample synthesized document d2 from pθST(·\|d1)" | §3.3.2, 2229–2234 | CONFIRMED |
| Decoding | Temperature 1.0, top-p 0.9 | "with temperature 1.0 and top_p threshold 0.9" | 4976–4977 | CONFIRMED |
| Engine | vLLM (fallback `transformers`) | "We use vLLM … and achieve a throughput of 8.3K tokens per B200 second … 2.5K B200 hours for the 200B-scale synthesis, 4.2K … 1T-scale (3B) … 8.4K … 1T-scale (6B)." No fallback is mentioned. | 4981–4983 | CONFIRMED (fallback is a spec addition) |
| Amount synthesised | — | 75B / 125B / 250B synthetic tokens. The number of documents, max_new_tokens, and whether d1 is sampled with replacement are not stated. | 2382–2383, 2426–2428 | — |
| Repetition-failure filter | Drop documents with repeated 13-token shingles | "We apply rule-based filtering to remove synthesized documents containing repeated occurrences of 13-token shingles, effectively eliminating texts with repetition failures." The tokenizer and normalisation for this filter are not specified. | 4977–4981 | CONFIRMED |
| Mideval | Before each large synthesis: small sample, LLM judge on Pair-relevance, Pair-novelty, Non-repetition; **block** if below configurable thresholds | Metrics confirmed: "Before each large-scale synthesis run—on the order of billions of tokens—we first synthesize a small subset of data … Pair-relevance …, Pair-novelty …, and Non-repetition …". **The prompts are not in the thesis**: "Full evaluation prompts are available in the code repository." The thesis gives no thresholds, no blocking rule, no sample size and no judge model name. | B.2.3, 5412–5419 | Metrics CONFIRMED. Prompts, thresholds and gating are NOT IN THESIS. |

### §7.8 Evaluation

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Perplexity sets | OpenWebText2, LAMBADA, MMLU 5-shot perplexity | "held-out test perplexity (exponential of negative log-probability) on 1) OpenWebText2 from EleutherAI; 2) … LAMBADA and 3) … MMLU". MMLU: "for each MMLU test question, we prepend the question with a 5-shot example of QA pairs and postpend it with the correct answer. Then, we treat each such sample as a text corpus and evaluate LM's perplexity on such a text sample." | 2285–2300 | CONFIRMED |
| Perplexity normalisation | Implicit | Defined as exp(−log-prob), but the thesis does not say whether it is per token, per byte or per word, how it is aggregated, or how OWT2 / LAMBADA documents are chunked. Table 3.2's 200B baseline OWT2 perplexity is 5.74, yet Fig 3.3 shows the 200B baseline's final OWT2 "Test loss" ≈ 2.45, and exp(2.45) ≈ 11.6 ≠ 5.74. | 2286–2287; Table 3.2; Fig 3.3 | AMBIGUOUS (unit and normalisation of the reported perplexity) |
| Accuracy benchmarks and shots | ARC-C, ARC-E, SciQ, Winogrande (0-shot); TriviaQA, WebQS (1-shot) | Same benchmarks, with the shots given in the Table 3.2 row labels. "We directly evaluate the pretrained model with either zero-shot or few-shot prompts." No instruction tuning. | 2289–2294, 2303–2304; Table 3.2 | CONFIRMED |
| `lm-evaluation-harness` | Use it | Not mentioned in §3 or App. B. The harness is cited only for s1 (line 6001). | — | NOT IN THESIS (for SBP) |
| Table 3.2 format | Baseline, Δ SBP, Δ oracle, % of oracle Δ captured | Baseline absolute values, then SBP and Oracle **deltas**. % captured is computed on Average QA accuracy: 2.32/5.54 = 42% (200B), 0.84/1.73 = 48% (1T-3B), 1.32/2.26 = 58% (1T-6B). | Table 3.2 (2386–2406); 2411–2413; 2452–2454 | CONFIRMED |
| Table 3.2 headline % | — | Internally inconsistent. The caption reads "On average, SBP delivers roughly **43%** … for the 3B model and 58% for the 6B model", while the body says 42% (200B) and 48% (1T-3B), and the intro says "closes up to 60%". | 2387–2389 vs 2412, 2452; 2112–2113, 763 | AMBIGUOUS (cosmetic; use the per-scale ratios) |
| Fig 3.3 | Loss vs compute curves | "Training dynamics (200B-scale)": Test loss (OpenWebText2) vs Compute (billions of tokens, log x-axis) for Baseline, SBP and Oracle | 2433–2450 | CONFIRMED |

### §7.9 Analysis

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Repetition | LLM judge, 1,000 samples | "we implement Repetition, Pair-irrelevance, and Pair-copying using LM-as-judge (prompts and more implementation details given in §B.2.3) by sampling 1,000 examples from each distribution". B.2.3 does **not** contain these prompts. | 2487–2489, 2507–2509 | CONFIRMED (prompts NOT IN THESIS) |
| Duplicate@1M | MinHash, Jaccard 0.6, up to 1M docs | "Duplicate@1M refers to the fraction of unique documents (determined by Jaccard similarity at a threshold of 0.6) when 1M documents are sampled"; "we use rule-based filtering to detect the fraction of duplicates based on 1M documents sampled from each distribution." MinHash is never named, and the definition says "fraction of unique documents" although the metric is lower-is-better and called a duplicate fraction. | 2490–2493, 2511–2562 | Jaccard 0.6 and 1M CONFIRMED. MinHash NOT IN THESIS. Definition AMBIGUOUS (implement as fraction of duplicates). |
| Non-factual | LLM judge, 10,000 samples | §3.5.2 says "as determined by automated fact-checking tools" and "we sample 10,000 examples". B.2.2 uses "10k documents … using LM-as-a-judge" with a three-way prompt. The Non-factual value equals the "Factual error" fraction over all sampled docs, including undefined ones (Table B.5 vs Table 3.3). | 2495–2497, 2509–2511; 5322–5326 | CONFIRMED |
| Pair-irrelevance, Pair-copying | LLM judge | Definitions: "relevant to d1 if they pertain to the same topic, event, entity, person, place, or object"; "near-duplicates if they are almost identical, except for some extra white spaces, line breaks, or punctuation". 1,000 samples. Prompts absent. | 2499–2508 | CONFIRMED (prompts NOT IN THESIS) |
| Same metrics on real data | Yes | "we also conduct the same evaluation on the real documents". The pair metrics are n.a. for real data. | 2483–2484; Table 3.3 | CONFIRMED |
| Mixture sweep | 200B {0,25,50,75,100}B; 1T {0,125,250}B | 200B: "{0B, 25B, 50B, 75B, 100B}". 1T: {0B, 125B, 250B} **for both 3B and 6B** (two separate sweeps, Figs B.4 and B.5). | B.1.2, 4992–5004 | CONFIRMED |
| Random-pairs ablation | Train the synthesizer on random pairs; compare embedding similarities | Similarity measured with Qwen3-Embedding-0.6B between d1 and the target. Table B.1 means: 0.79 / 0.15 / 0.66 / 0.32. Data: 200B-scale (3B), 10B dataset. No pretraining result for the random-pair synthesizer is reported. | B.1.3, 5016–5019, 5063–5071, 5191–5199 | CONFIRMED |
| Latent concepts | Infer concept c **from real documents** with an LLM; classify domain and type (Tables 3.4, B.2, B.3) and the d1→d2 relation (B.4) | The only prompt given takes **both** doc1 (real) and doc2 (synthesized) and returns `<doc1_summary>`, `<concept_c>`, `<doc2_summary>` (≤10 words each). The thesis gives **no prompts** for the domain, type or relation classification and only the top-5 categories of each taxonomy, whose percentages do not sum to 100%. Judge LM: "an external LM", not named. | §3.6.1, 2678–2698; B.2.1, 5119–5272 | AMBIGUOUS (concept inference uses the (d1, d2) pair; classification prompts and full taxonomies are NOT IN THESIS) |
| Judge prompts versioned in `src/csia/sbp/analysis/prompts/` | Spec's choice | — | — | NOT IN THESIS (fine) |

### §7.10 Acceptance criteria
The thesis has no acceptance criteria. Every test listed in the spec is a spec addition, so the whole section is NOT IN THESIS. The compute-matching and "no synthetic document repeated" tests are consistent with lines 2314–2316 and 2408.

---

## (b) Table B.9 transcription (rendered PDF p.113, idx 129; memoria.txt 5612–5624)

Caption, verbatim: **"Table B.9: 6B-parameter model setup."** The table nonetheless lists both models.

| Total Params. | 3B | 6B |
|---|---|---|
| ℓ_context | 4096 | 4096 |
| n_vocab | 49152 | 49152 |
| n_layers | 26 | 32 |
| d_model | 3072 | 4096 |
| d_ffn | 8064 | 13056 |
| n_heads | 24 | 32 |
| n_kv_heads | 8 | 8 |

Those seven rows are the whole table. The following come from the §3.4.1 text (2272–2283) and apply to the shared architecture:
- Llama 3 transformer plus **QK-norm** ("empirically find to stabilize training").
- **GQA**.
- **RoPE** on queries and keys, frequency **5e+5**.
- **Pre-norm** on both the attention and FFN blocks.
- Custom **BPE** tokenizer, vocab 49,152.
- Pretraining context 4,096; synthesizer-tuning context 8,192.

The thesis does **not** state the norm type (RMSNorm is implied only by Llama 3), the activation (SwiGLU is implied), tied versus untied embeddings, head dim (128 by derivation for both models), norm epsilon, initialisation, biases or dropout.

Sanity check, assuming SwiGLU with three FFN matrices and GQA with head dim 128:
- 3B: ≈ 2.59B non-embedding parameters, plus a 151M embedding (≈ 2.74B tied, 2.89B untied).
- 6B: ≈ 6.48B non-embedding parameters, plus a 201M embedding (≈ 6.68B tied, 6.88B untied).

Both are consistent with the "3B" and "6B" labels.

---

## (c) Fig B.1: distributed ScaNN design (rendered PDF p.100, idx 116; text 4891–4902)

Boxes and arrows in the figure, transcribed:
- **Pretraining data** ("60M documents", the 1T-scale `D_pretrain`) splits two ways:
  - **Key sharding**: "Split into 1024 shards" (queries).
  - **Value sharding**: "Split into 32 shards" (database).
- **Value sharding → ScaNN searcher** ("8-bit quantized index tree"). One index per value shard; per the text, each tree has **√N leaves**, where N is the number of vectors in that value shard.
- **ScaNN searcher → Salting** (dotted box containing several stacked copies of "ScaNN searcher / 8-bit quantized index tree"). Text: "we create multiple copies of the ScaNN searcher and assign one key shard to each salted copy".
- **Salted searchers and key shards → Distributed search** ("One worker for each searcher").
- **Distributed search → Aggregation by key** ("Only keep the top 200 neighbors").

Implementation reading (an interpretation; the thesis gives no further detail):
1. Embed all documents with Qwen3-Embedding-0.6B (1,024-d, L2-normalised, through vLLM), quantised to int8.
2. Partition the corpus into 32 value shards and build one ScaNN tree per shard (√N_shard leaves, 8-bit quantisation, inner-product metric).
3. Partition the corpus into 1,024 key shards. For each (value shard, key shard) pair, make a salted copy of that value shard's searcher. This gives up to 32 × 1,024 = 32,768 independent jobs, one worker each.
4. Each job returns the top-200 neighbours, within that value shard, for every key in its key shard.
5. Aggregate by key across the 32 value shards and keep the global top-200.
6. Then apply α > 0.75 and the 13-shingle near-duplicate filter.

The thesis does not describe excluding a document's self-match or deduplicating symmetric pairs (a,b)/(b,a); add both as config options. Reported cost: "155M CPU hours" for top-200 over 60M documents (as printed).

---

## (d) Prompts found in the thesis ranges (verbatim)

> Phase 4 note: the line breaks inside the paragraphs of D.1 and D.2 below are the PDF code box wrapping at 94 columns. The files in `src/csia/sbp/analysis/prompts/` keep one line per paragraph, with the same words (DECISIONS D-SBP-18).

The **mideval prompts** for Pair-relevance, Pair-novelty and Non-repetition **are not in the thesis**. B.2.3 (5412–5419) says only: "Full evaluation prompts are available in the code repository." The thesis gives no repository URL for SBP.

The **Repetition, Pair-irrelevance and Pair-copying** judge prompts are also absent, although §3.5.2 (2507–2508) says they are "given in §B.2.3".

The thesis also gives **no prompts for classifying concept domains, concept types, or d1→d2 relations** (Tables B.2, B.3, B.4).

Only two prompts appear. Both are transcribed below from the monospace code boxes extracted with PyMuPDF (font SFTT0800), with line breaks and blank lines as rendered. Apostrophes are rendered as ’ (U+2019); in the original source they are probably ASCII `'`.

### D.1 "Document summarize and concept analysis instructions:" (B.2.1, 5188 + 5220–5272; PDF pp.105–106)

```
In the following, you are given two documents, doc1 and doc2. Doc2 is generated from doc1.

The principle of generation is to first abstract a concept from doc1, and then starting from
this concept, generate doc2. Can you guess what this concept is and how doc2 was generated?

Please keep the summary and concepts to be LESS OR EQUAL TO 10 WORDS and format your answer as
follows. Highlight the difference between doc2 and doc1 in your doc2_summary:

<doc1_summary> summary of doc1 </doc1_summary>
<concept_c> abstract concept from doc1 </concept_c>
<doc2_summary> summary of doc2 built on doc1 given the concept </doc2_summary>

Example 1:
<doc1_summary> recommendation of local coffee shops in San Diego </doc1_summary>
<concept_c> coffee + San Diego </concept_c>
<doc2_summary> comparison of coffee culture in SD and NYC </doc2_summary>

Example 2:
<doc1_summary> Patient with swollen eye discusses pain causes & symptoms and seeks for advice
</doc1_summary>
<concept_c> medical symptom of swollen eye </concept_c>
<doc2_summary> A wiki-style article introducing causes and cures for swollen eye
</doc2_summary>

Now, give your answer for the following documents:
<doc1>
{real_document}
</doc1>

<doc2>
{synthesized_document}
</doc2>
```

### D.2 "Factuality detection instructions:" (B.2.2, 5382–5410; PDF pp.108–109)

```
You are a helpful AI assistant. Your task is to evaluate whether the given document has
well-defined factuality.

Definitions:

Not well-defined factuality: The document is primarily subjective or opinion-based (e.g.,
express disapproval of a politician in social media). The document discusses personal,
unknown, or unverifiable entities (e.g., a private diary).

Well-defined factuality: The document refers to well-known, identifiable entities (e.g.,
famous people, historical events, popular movies). Its factual claims can be checked or
verified.

Output format:

If the document’s factuality is not well-defined, output:
<not well defined></not well defined>

If the document’s factuality is well-defined and factual, output:
<well defined>True</well defined>

If the document’s factuality is well-defined but non-factual, output:
<well defined>False</well defined>

Now, analyze the following document and provide your answer:
{document}
```

Mapping to Table B.5 bins:
- `<not well defined>` → "Factuality undefined"
- `True` → "No factual error"
- `False` → "Factual error" (this is the Non-factual metric of Table 3.3)

### D.3 Metric definitions usable for writing the missing judge prompts (verbatim from the thesis)

- **Repetition**: "A document may contain too many repeated sentences or patterns. Repetition rate refers to the fraction of documents that exhibit this problematic behavior." (2487–2489)
- **Duplicate@1M**: "… when the documents sampled from the synthesizer distribution are nearly duplicates of each other. Duplicate@1M refers to the fraction of unique documents (determined by Jaccard similarity at a threshold of 0.6) when 1M documents are sampled from the text distribution." (2490–2493)
- **Non-factual**: "… content that contradicts established knowledge or facts. Non-factual rate refers to the fraction of documents that contain verifiable factual errors, as determined by automated fact-checking tools." (2495–2497)
- **Pair-irrelevance**: "The synthesized d2 is considered relevant to d1 if they pertain to the same topic, event, entity, person, place, or object. Pair-irrelevance refers to the fraction of synthesized d2 that is not relevant to d1 …" (2499–2501)
- **Pair-copying**: "d1 and d2 are considered near-duplicates if they are almost identical, except for some extra white spaces, line breaks, or punctuation. Pair-copying refers to the fraction of synthesized d2 that is a near duplicate of d1." (2503–2505)
- **Mideval**: "**Pair-relevance** (whether the seed and synthesized documents share the same topic, entity, or event), **Pair-novelty** (whether the synthesized content differs substantively from near-duplicates), and **Non-repetition** (absence of repeated sentence patterns in the output)." (5416–5418)
- **Factuality undefined**: "if it is primarily subjective or opinion-driven, or if it concerns personal, obscure, or unverifiable entities. In all other cases, the document's factuality is considered well-defined and verifiable." (5284–5286)

---

## (e) Reference results

### Table 3.2 (rendered PDF p.42, idx 58; cross-checked with `find_tables`)

Caption: "Computed-matched comparison of Synthetic Bootstrapped Pretraining (SBP) and oracle performance gains over the repetition baseline. On average, SBP delivers roughly 43% of the performance improvement in QA accuracy for the 3B model and 58% for the 6B model, attainable by an oracle with access to 20x more unique data."

Baseline columns are absolute values; SBP and Oracle columns are deltas against the baseline.

| Benchmark | 200B Base | 200B SBP | 200B Oracle | 1T(3B) Base | 1T(3B) SBP | 1T(3B) Oracle | 1T(6B) Base | 1T(6B) SBP | 1T(6B) Oracle |
|---|---|---|---|---|---|---|---|---|---|
| *Perplexity on held-out data ↓* | | | | | | | | | |
| OpenWebText2 | 5.74 | -0.53 | -1.02 | 4.51 | -0.02 | -0.12 | 4.25 | -0.06 | -0.21 |
| LAMBADA | 6.87 | -0.85 | -1.86 | 4.33 | -0.03 | -0.22 | 3.63 | -0.06 | -0.25 |
| Five-shot MMLU | 3.83 | -0.36 | -0.51 | 3.17 | -0.06 | -0.05 | 3.08 | -0.08 | -0.13 |
| *QA accuracy ↑* | | | | | | | | | |
| ARC-Challenge (0-shot) | 35.32 | +1.28 | +2.82 | 42.66 | +1.62 | +3.84 | 47.44 | +0.77 | +0.17 |
| ARC-Easy (0-shot) | 68.94 | +2.65 | +4.29 | 75.63 | +0.42 | +2.11 | 78.70 | +0.51 | +0.85 |
| SciQ (0-shot) | 90.50 | +1.00 | +2.40 | 93.20 | +0.80 | +0.50 | 92.90 | +1.90 | +1.80 |
| Winogrande (0-shot) | 60.14 | +1.90 | +5.53 | 65.19 | +1.42 | +2.92 | 70.17 | +0.47 | +2.36 |
| TriviaQA (1-shot) | 22.51 | +3.36 | +7.37 | 36.07 | +0.25 | +0.59 | 40.64 | +0.49 | +3.19 |
| WebQS (1-shot) | 8.56 | +3.74 | +10.83 | 19.34 | +0.54 | +0.44 | 19.88 | +3.79 | +5.22 |
| **Average QA accuracy** | **47.66** | **+2.32** | **+5.54** | **55.35** | **+0.84** | **+1.73** | **58.29** | **+1.32** | **+2.26** |

Ratios in the text:
- 2.32/5.54 = 42% (200B)
- 0.84/1.73 = 48% (1T-3B)
- 1.32/2.26 = 58% (1T-6B)

Extremes noted in the text: the largest SBP gain is +3.74 (WebQS, 200B) and the smallest is 0.14% "on others" (2348–2349). The 0.14 figure does not appear in the table.

### Fig 3.3 (PDF p.43): training dynamics, 200B-scale

The y-axis is Test loss (OpenWebText2), range 2.2–2.8. The x-axis is compute in billions of tokens, log scale, with ticks at 25, 50 and 100. Points were read approximately from the plot at ≈10, 25, 35, 43, 80 and ≈180–200B tokens:

| Run | ≈10B | 25B | ≈35B | ≈43B | ≈80B | ≈180–200B |
|---|---|---|---|---|---|---|
| Baseline | 2.695 | 2.60 | 2.555 | 2.53 | 2.47 | 2.45 |
| SBP | 2.75 | 2.64 | 2.59 | 2.56 | 2.49 | 2.37 |
| Oracle | 2.685 | 2.58 | 2.53 | 2.50 | 2.425 | 2.26 |

Qualitatively, SBP starts above the baseline, crosses it at ≈70–80B tokens, and keeps improving while the baseline plateaus.

### Table 3.3 (rendered PDF p.46, idx 62)

Caption: "Quantitative evaluation of documents sampled from the synthesizer at 200B-scale and 1T-scale." All metrics are lower-is-better.

| | Repetition ↓ | Duplicate@1M ↓ | Non-factual ↓ | Pair-irrelevance ↓ | Pair-copying ↓ |
|---|---|---|---|---|---|
| 200B-scale | 4.3% | 0.8% | 15.1% | 25.6% | 0.1% |
| 1T-scale (3B) | 3.9% | 0.8% | 8.7% | 7.8% | 0.9% |
| 1T-scale (6B) | 2.6% | 0.3% | 6.5% | 6.0% | 0.3% |
| Real data | 1.8% | 0.7% | 1.8% | n.a. | n.a. |

### Table B.5: non-factual estimation (PDF p.107; 5314–5320), 10k documents per source

| | Factuality undefined | No factual error | Factual error |
|---|---|---|---|
| Real data | 31.44% | 66.74% | 1.81% |
| Synthetic data (200B-scale) | 34.43% | 50.47% | 15.09% |
| Synthetic data (1T-scale) | 31.91% | 59.43% | 8.65% |

### Table B.1: embedding similarity (PDF p.105; 5191–5199)

| Statistic | Paired docs | Random docs | Generated (SBP) | Generated (Random) |
|---|---|---|---|---|
| Mean | 0.79 | 0.15 | 0.66 | 0.32 |

Setup: Qwen3-Embedding-0.6B similarity between d1 and the target; SBP model at 200B-scale (3B); 10B dataset.

### Mixture sweeps (Figs B.3–B.5, PDF pp.102–104)

These values are approximate readings of the plots, except where they coincide with Table 3.2. A red dot in each figure marks the configuration chosen for Table 3.2. The oracle appears as a horizontal dashed line.

**200B-scale (3B), S ∈ {0, 25, 50, 75, 100}B**. Text: "perplexity (OpenWebText2 and LAMBADA) decreases monotonically, while most QA benchmarks peak around ∥Spretrain∥ = 75B." The chosen value is **75B**.

| Benchmark | 0 | 25 | 50 | 75 | 100 | Oracle |
|---|---|---|---|---|---|---|
| OWT2 ppl | 5.74 | ≈5.42 | ≈5.30 | 5.21 | ≈5.14 | 4.72 |
| LAMBADA ppl | 6.87 | ≈6.53 | ≈6.16 | 6.02 | ≈5.95 | 5.01 |
| MMLU-5S ppl | 3.83 | ≈3.62 | ≈3.57 | 3.47 | ≈3.47 | 3.32 |
| ARC-C | 35.3 | ≈34.7 | ≈36.3 | 36.6 | ≈35.0 | 38.1 |
| ARC-E | 68.9 | ≈70.2 | ≈70.3 | 71.6 | ≈71.4 | 73.2 |
| SciQ | 90.5 | ≈89.8 | ≈91.8 | 91.5 | ≈90.8 | 92.9 |
| Winogrande | 60.1 | ≈60.9 | ≈61.9 | 62.0 | ≈61.0 | 65.7 |
| TriviaQA-1S | 22.5 | ≈24.0 | ≈24.5 | 25.9 | ≈26.1 | 29.9 |
| WebQS-1S | 8.6 | ≈11.5 | ≈8.5 | 12.3 | ≈17.5 | 19.4 |

**1T-scale (3B), S ∈ {0, 125, 250}B**. Text: "∥Spretrain∥ =125B produces the best-performing model across all benchmarks except LAMBADA perplexity." The chosen value is **125B**.

| Benchmark | 0 | 125 | 250 |
|---|---|---|---|
| OWT2 | 4.51 | 4.49 | ≈4.495 |
| LAMBADA | 4.33 | 4.30 | ≈4.29 |
| MMLU | 3.17 | 3.11 | ≈3.155 |
| ARC-C | 42.66 | 44.28 | ≈43.2 |
| ARC-E | 75.63 | 76.05 | ≈75.7 |
| SciQ | 93.2 | 94.0 | ≈93.4 |
| Winogrande | 65.19 | 66.61 | ≈66.45 |
| TriviaQA | 36.07 | 36.32 | ≈33.8 |
| WebQS | 19.34 | 19.88 | ≈19.88 |

**1T-scale (6B), S ∈ {0, 125, 250}B**. Text: "the optimal amount of synthetic data is around 250B". The chosen value is **250B**.

| Benchmark | 0 | 125 | 250 |
|---|---|---|---|
| OWT2 | 4.25 | ≈4.21 | 4.19 |
| LAMBADA | 3.63 | ≈3.65 | 3.57 |
| MMLU | 3.08 | ≈3.03 | 3.00 |
| ARC-C | 47.44 | ≈47.95 | 48.21 |
| ARC-E | 78.70 | ≈79.04 | 79.21 |
| SciQ | 92.9 | ≈95.0 | 94.8 |
| Winogrande | 70.17 | ≈72.4 | 70.64 |
| TriviaQA | 40.64 | ≈41.28 | 41.13 |
| WebQS | 19.88 | ≈23.4 | 23.67 |

Discussion in the thesis: "the optimal synthetic data ratio increases with model size (from approximately 12.5% for 3B to approximately 25% for 6B)" (5007–5008).

### Table B.8: two-epoch validation, 3B model (PDF p.111; 5491–5518)

| Benchmark | 2x200B | 1x400B |
|---|---|---|
| OpenWebText2 ppl ↓ | 4.55 | 4.54 |
| LAMBADA ppl ↓ | 4.49 | 4.46 |
| Five-shot MMLU ppl ↓ | 3.19 | 3.17 |
| ARC-Challenge (0-shot) | 38.31 | 41.47 |
| ARC-Easy (0-shot) | 73.11 | 75.29 |
| SciQ (0-shot) | 93.80 | 93.30 |
| Winogrande (0-shot) | 64.96 | 63.93 |
| TriviaQA (1-shot) | 32.51 | 34.35 |
| WebQS (1-shot) | 18.75 | 13.58 |
| Average QA accuracy | 53.57 | 53.65 |

### Table B.10: model scaling at 200B-scale (PDF p.113; 5631–5659)

The first three columns are the same as Table 3.2. The 6B-model column gives deltas versus the 3B baseline, for a 6B model trained with a 200B budget on 10B unique tokens.

| Benchmark | Baseline | SBP | Oracle | 6B-model |
|---|---|---|---|---|
| OpenWebText2 | 5.74 | -0.53 | -1.02 | -0.36 |
| LAMBADA | 6.87 | -0.85 | -1.86 | -1.10 |
| Five-shot MMLU | 3.83 | -0.36 | -0.51 | -0.13 |
| ARC-Challenge (0-shot) | 35.32 | +1.28 | +2.82 | +3.42 |
| ARC-Easy (0-shot) | 68.94 | +2.65 | +4.29 | +0.67 |
| SciQ (0-shot) | 90.50 | +1.00 | +2.40 | +0.80 |
| Winogrande (0-shot) | 60.14 | +1.90 | +5.53 | +2.92 |
| TriviaQA (1-shot) | 22.51 | +3.36 | +7.37 | +3.11 |
| WebQS (1-shot) | 8.56 | +3.74 | +10.83 | +5.22 |
| Average QA accuracy | 47.66 | +2.32 | +5.54 | +2.69 |

Conclusion in the thesis: "the benefits of SBP are orthogonal to those of a larger model" (5626–5629).

### Table 3.4: latent concept examples (2684–2698)

| Real document summary | Concepts | Synthesized document summary |
|---|---|---|
| Twitter's impact on journalism | Opportunities arise from Twitter | Guide on Twitter user monetization |
| Family story about kids and doughnuts | Parenting + kids' food catering | Emotional anecdotes of parents treating kids |
| Minor parties' challenges in the U.S. Congress | Minor political parties in the U.S. | Explains U.S. minor parties' history |
| Personal stories/questions about swollen eyes | Causes/treatments of swollen eyes | Non-personal guide to treating swollen eyes. |
| Antarctic carbon fixation mechanisms | How life survives in Antarctic | Antarctic geography and survival adaptations |
| Profile of a belly dancing teacher in the U.K. | Belly dancing as a dance form | General introduction to belly dancing |
| Anxiety about creative work judged in a dream | Dream as personal self-reflection | Description and reflection of personal dreams |
| NYC (yearly/monthly) climate extremes | NYC weather and temperature | QA on NYC July heat and related topics |
| Tutorial for Minecraft block modding | Block editing in Minecraft | Minecraft forum question on removing blocks |
| Cosmic airburst destroys Tall el-Hammam city | Destruction of ancient cities | Tall el-Hammam excavation as a news event |

### Taxonomies (Tables B.2–B.4; only the top-5 rows are given)

- **Concept domains (B.2)**:
  - Culture 38.74%
  - Health 11.89%
  - Technology 9.91%
  - Politics 3.69%
  - Psychology 3.42%
  - The text also gives "science" as an example domain (5123–5124).
- **Concept types (B.3)**:
  - Method 9.17%
  - Event 6.98%
  - Comparison 5.54%
  - Analysis 5.20%
  - Phenomenon 4.95%
  - The text also gives "theory" and "symbol" as example types (5124–5125).
- **Relation categories (B.4)**, described as "a small ontology", each with a d1 / d2 / "Relation:" example:
  - Scope relation 8.14%
  - Perspectival relation 5.51%
  - Functional relation 4.70%
  - Causal relation 2.05%
  - Contrastive relation 1.65%

The examples for each category are in the tables at lines 5203–5218, 5243–5258 and 5289–5312, and on PDF pp.105–107.

---

## (f) Implementation-relevant details in the thesis that the spec omits

1. **1T-scale synthetic budgets**: 125B (3B, 12.5%) and 250B (6B, 25%). The implied real-data repetition is 17.5× and 15×. The optimal synthetic ratio grows with model size. (2426–2428, 4988–4990, 5007–5008)
2. **Document counts**: \|D_pretrain\| = 12M docs at 10B tokens and 60M docs at 50B tokens, an average of ≈830 tokens per document. (2592–2593, 4902)
3. **1T oracle** is "482B tokens repeated twice" (B.3.1), not a single pass. Decide how to fill the remaining ~36B to reach 1T. (5484–5485)
4. **Synthesizer LR schedule**: cosine decay with a larger LR was tried and produced lower-quality text, so use a small constant LR. (4972–4973)
5. **Embeddings computed with vLLM.** The thesis notes the ideal alternative, using the 3B model's own intermediate-layer activations, as future work. A purist "no external model" mode could implement it. (2756–2767)
6. **Order of operations**: top-200 neighbours, then the similarity threshold (> 0.75, strict, "at all scales"), then the 13-shingle near-duplicate filter. (4904–4910, 4938–4940)
7. **Fig B.2 shapes**, useful as sanity checks on a reimplementation:
   - The neighbour-similarity histogram is roughly bell-shaped with mode ≈0.62, spanning ≈0.3–1.0.
   - Pair-copying is ≈0 below ≈0.8 and rises steeply above 0.9, reaching ≈0.9 at 1.0.
   - Pair-irrelevance falls from ≈0.8 at 0.3 to ≈0.15 at 0.75–0.8 and ≈0 at 1.0.
   - Higher similarity therefore means more relevant pairs but also more duplicates, which is why the near-duplicate filter is needed.
8. **Costs**:
   - Pretraining: 11K / 59K / 265K TPU-v5p hours (200B / 1T-3B / 1T-6B). (2366–2367)
   - Synthesis: 8.3K tokens per B200-second, i.e. 2.5K / 4.2K / 8.4K B200 hours. (4981–4983)
   - Neighbour search: "155M CPU hours" (as printed). (4902)
9. **Step counts** (derived): 200B / 8,388,608 ≈ 23.8K steps, and 1T ≈ 119.2K steps. Warmup is 5% of that, i.e. ≈1.19K and ≈5.96K steps.
10. **When mideval runs**: "Before each large-scale synthesis run—on the order of billions of tokens". The judge LM is never named, here or anywhere in §3 / App. B ("an external LM", "LM-as-a-judge").
11. **Synthesizer per scale**: one per scale (200B: 3B; 1T: 3B; 1T: 6B), each initialised from its own scale's baseline checkpoint. Pairs are re-mined for each `D_pretrain`: "neighbors are only defined given a fixed document pool". (2780–2783)
12. **Model-scaling control (B.3.2, Table B.10)**: a 6B model at 200B-scale (10B unique, same recipe) is a fourth reference arm that the spec does not list.
13. **Factuality is three-way** (undefined / no error / error, Table B.5). Non-factual is the share of "error" among **all** sampled documents.
14. **Qualitative examples**: Fig 3.4 (200B) and Fig B.6 (1T-scale). In Fig B.6's second row the synthesized documents are "continuations of the real document", a failure or behaviour mode worth monitoring.
15. **Evaluation**: zero-shot or few-shot on the raw pretrained model only, with no instruction tuning ("we adhere to our data-constrained setup and do not introduce any additional data"). (2293–2294, 2303–2304)
16. **SBP scale requirement**: the thesis states SBP "cannot be scaled down". Smoke and dev runs should be judged on pipeline correctness, not on reproducing a gain. (2775–2779)
17. **Scaling-law evaluation points** in the thesis: (N=3B, D=10B), (3B, 50B), (6B, 50B). (2773–2774)
18. **Repetition-baseline rationale** (Muennighoff et al.): ≤4× repetition gives almost no degradation, and returns diminish quickly after ~40×. Those bounds are why 20× was chosen. (2336–2342)

---

## (g) Identifiers in the thesis ranges, with bibliography lookups

| Identifier | Exact text / URL in thesis | Location |
|---|---|---|
| Source corpus | "Zyphra. Zyda-2, a 5 trillion token high-quality dataset, 2024. URL https://huggingface.co/datasets/Zyphra/dclm-dedup" → HF dataset **`Zyphra/dclm-dedup`** | 2260–2263; bib 9089–9090 |
| DCLM-baseline | Li et al. 2024b, "Datacomp-lm: In search of the next generation of training sets for language models" (no URL) | 2247, 2259; bib 8342–8343 |
| Embedder | "Qwen3-Embedding-0.6B" (4894, 5064) and "Qwen3-0.6B-Embedding" (2757, 2764). Zhang et al. 2025, "Qwen3 embedding: Advancing text embedding and reranking through foundation models", https://arxiv.org/abs/2506.05176. The HF id is not given; it is presumably `Qwen/Qwen3-Embedding-0.6B`. | bib 9036–9039 |
| ScaNN | Guo et al. 2020, "Accelerating large-scale inference with anisotropic vector quantization", ICML. Sun et al. 2023, "Soar: improved indexing for approximate nearest neighbor search", NeurIPS 36. No GitHub URL. | 4894–4895; bib 8122–8124, 8767–8769 |
| ANN (generic citation) | Malkov & Yashunin 2018 (HNSW), https://arxiv.org/abs/1603.09320 | 2204; bib 8437–8438 |
| SentencePiece | Named only; no citation or model id | 4938 |
| vLLM | Kwon et al. 2023a (SOSP, PagedAttention); 2023b https://arxiv.org/abs/2309.06180 | 2763, 4981; bib 8267–8274 |
| Llama 3 | Dubey et al. 2024a, "The llama 3 herd of models", https://arxiv.org/abs/2407.21783 | 2248, 2272; bib 7978 |
| RoPE | Su et al. 2023, "Roformer", https://arxiv.org/abs/2104.09864 | 2278; bib 8759–8761 |
| OpenWebText2 | "OpenWebText2 from EleutherAI [Radford et al., 2018b]". The citation is the GPT-2 paper (https://d4mucfpksywv.cloudfront.net/better-language-models/language-models.pdf). No dataset id. | 2287; bib 8634–8636 |
| LAMBADA | Paperno et al. 2016, arXiv:1606.06031 | 2288; bib 8599–8601 |
| MMLU | Hendrycks et al. 2021a, https://openreview.net/forum?id=d7KBjmI3GmQ | 2289; bib 8152–8154 |
| ARC (Challenge / Easy) | Clark et al. 2018, arXiv:1803.05457 | 2290; bib 7800–7802 |
| SciQ | Welbl et al. 2017, "Crowdsourcing multiple choice science questions", NUT@EMNLP | 2291; bib 8926–8927 |
| Winogrande | Sakaguchi et al. 2021, CACM 64(9) | 2291–2292; bib 8686–8687 |
| TriviaQA | Joshi et al. 2017, arXiv:1705.03551 | 2292; bib 8232–8233 |
| WebQS | Berant et al. 2013, "Semantic parsing on Freebase from question-answer pairs", EMNLP | 2293; bib 7711–7713 |
| Repetition study | Muennighoff et al. 2023, "Scaling data-constrained language models", https://openreview.net/forum?id=j5BuTrEj35 | 2336, 5489; bib 8478–8481 |
| Benchmark scaling | Owen 2024, https://arxiv.org/abs/2401.04757 | 2350; bib 8586–8587 |
| Hardware | TPU v5p (pretraining); NVIDIA B200 (synthesis); CPUs (ANN search) | 2366–2367, 4981–4983, 4902 |
| SBP paper | "Synthetic Bootstrapped Pretraining", Zitong Yang\*, Aonan Zhang\*, Hong Liu, Tatsunori Hashimoto, Emmanuel Candès, Chong Wang, Ruoming Pang. ICLR 2026. | 816–819 |
| SBP code | "Full evaluation prompts are available in the code repository". **No URL is given** anywhere in the SBP chapter or App. B. | 5418–5419 |

`lm-evaluation-harness` is **not** mentioned for SBP. It appears only at line 6001, in the s1 appendix.
