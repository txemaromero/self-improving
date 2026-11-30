> **Informe de verificación de la Fase 0** (módulo `entigraph`), generado leyendo `docs/memoria.pdf`.
> Los números de línea (`L…`, `m.…`, `l.…`) se refieren a `pdftotext -enc UTF-8 -layout docs/memoria.pdf`.
> Las imágenes renderizadas que se citan eran temporales y no se conservan. Las decisiones derivadas están en [../DECISIONS.md](../DECISIONS.md).

# Phase 0 verification — Module 1 (EntiGraph / Synthetic CPT)

Scope: the initial specification, §5 (lines 154–210) and Annex A.1–A.7 (lines 425–633), checked against thesis Ch. 2 (memoria.txt 1083–1893) and Appendix A (memoria.txt 3941–4885).
Line numbers marked `m.` refer to `memoria.txt`; `spec` refers to the initial specification. PDF page indices (0-based, PyMuPDF) are given where pages were rendered.
Formulas and prompts were checked against the PDF itself (rendered pages, glyph positions), not only against the text extraction.

Status legend: **CONFIRMED** · **DISCREPANCY** (thesis wins) · **NOT IN THESIS** (spec adds it) · **AMBIGUOUS**

---

## (a) Item-by-item table

### §5.1–5.2 Problem and data

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Small corpus size | `D_source` ~1M tokens (spec 157) | "small, specialized corpora with ∼1M tokens" | §2.8.2, m.1865 | CONFIRMED |
| Closed-book setting | no corpus access at test time (spec 157) | "we do not allow the model to access the source documents Dsource at test time" | §2.2.1, m.1258–1259 | CONFIRMED |
| A_synth via prompted LM, then CPT on D_synth | spec 157 | Eq. (2.1) `Asynth : Dsource → Dsynth`; "We implement Asynth using a prompted LM" | §2.2.1, m.1243–1249 | CONFIRMED |
| QuALITY source | Pang et al., 2022 (spec 160) | QuALITY [Pang et al., 2022] | §2.3, m.1315–1316 | CONFIRMED |
| # articles | 265 articles/stories (spec 160) | "265 articles and short books on genres such as science fiction and journalism" | §2.3, m.1316–1317 (also m.1167 "265 books") | CONFIRMED |
| Avg article length | ~5,000 tokens (spec 160) | "averaging ∼5,000 tokens" (1.3M/265 = 4,906) | §2.3, m.1317 | CONFIRMED |
| Total corpus | 1.3M tokens (spec 160) | "1.3M tokens" | m.1167, m.1343 | CONFIRMED |
| Questions per article | 10–20, 4 options (spec 160) | "10–20 multiple choice questions accompanying each article"; "four-choice, single-answer" | m.1319; §2.4.2 m.1404 | CONFIRMED |
| Total questions | 4,609 (spec 160) | "This provides 4,609 unambiguous queries Qtest" | §2.3, m.1323–1324 | CONFIRMED |
| Source repo `nyu-mll/quality`; dedupe articles, union questions of available splits | spec 160 | Thesis names no repo/split. (External knowledge, verify on download: QuALITY v1.0.1 train = 150 articles / 2,523 q, dev = 115 / 2,086 → 265 / 4,609, exactly the thesis numbers; the test split has hidden labels.) | — | NOT IN THESIS (consistent) |
| Question contextualization template | `In the context of "{title}", written by {author} in {year}, {question} There is only one correct choice.` (spec 161) | §2.3 gives a *different* template: "In the context of article {article_name} by {author_name}, what does the author think about..." (m.1322–1323); A.4.2: "contextualized with the article title and author name, as described in §2.3" (m.4110–4111). Only the few-shot exemplars use `In the context of "<title>", written by <author> in <year>, <question, first letter lower-cased> There is only one correct choice.` (m.4656–4657). The thesis gives **no** explicit template for the real test questions. | §2.3 m.1322; A.4.2 m.4110; A.7.1 m.4654–4731 | AMBIGUOUS |
| Spec cross-reference for that format | "ver formato exacto en el prompt few-shot del §5.8" (spec 161) | The few-shot prompt is in spec Anexo A.6. §5.8 is the acceptance criteria (spec-internal error). | — | DISCREPANCY (spec-internal) |
| Validation split for tuning (Raw CPT, RAG) | reserve a question validation split (spec 161) | "accuracy over a QuALITY QA validation split" (Raw CPT) and "grid search on a QuALITY QA validation split" (RAG). Size not given, and not said to be disjoint from the 4,609 Q_test. | A.2 m.3991–3992; A.4.3 m.4147 | AMBIGUOUS (size and overlap unspecified; reference accuracies appear to be on all 4,609) |
| sQuALITY human summaries | spec 162 | "human-written summaries from sQuALITY [Wang et al., 2022]" | §2.4.3, m.1480–1482 | CONFIRMED |
| Coursera Exam QA (An et al. 2023, L-Eval) | spec 163 | "Coursera Exam QA dataset [An et al., 2023]"; bib: "L-eval: Instituting standardized evaluation for long context language models" | m.1625; bib m.7670–7671 | CONFIRMED |
| Coursera size | 15 transcripts, 124K tokens (spec 163) | "15 lecture transcripts and 124K raw tokens" | §2.5.3, m.1638 | CONFIRMED |
| Coursera format | multiple correct answers, variable # options (spec 163) | "questions can have multiple correct answers, and the number of options is not fixed to four choices" | m.1632–1633 | CONFIRMED |
| RedPajama replay pool | ~1B-token sample (spec 164) | "replay at a rate of 0.1 using 1B RedPajama tokens [TogetherAI, 2023]". The version (v1/v2/sample) is not stated. | A.2, m.3985 | CONFIRMED |
| UltraChat for instruction tuning | HF H4-filtered, ≈250M tokens with Llama 3.1 8B Instruct template (spec 165) | "UltraChat ... [Ding et al., 2023] filtered by the Huggingface team [Tunstall et al., 2023] ... using the Llama 3.1 8B Instruct chat template ..., obtaining a 250M token instruction tuning dataset". Tunstall et al. 2023 = "The Alignment Handbook" (HF H4). | A.2, m.3994–3997; bib m.8846–8848 | CONFIRMED |
| `generic_corpus.py` loader | spec 166 | — | — | NOT IN THESIS |

### §5.3 EntiGraph algorithm

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Step 1 entity extraction → JSON `{"summary","entities"}` | spec 170 | entity_extraction prompt asks for `{"summary": ..., "entities": [...]}` | §2.2.2 m.1275–1278; A.6.1 m.4523–4550 | CONFIRMED |
| Robust JSON parsing / retries | spec 170 | — | — | NOT IN THESIS |
| All pairs | spec 171 | "analyze all pairwise relations between entities"; "we enumerate all entity pairs and generate a description for each" | A.1 m.3945–3946; A.6.1 m.4553 | CONFIRMED |
| Subset of triplets | spec 171 | "and a subset of all triplet relations" | A.1 m.3946–3947; m.1293 | CONFIRMED |
| How the triplet subset is chosen (default: uniform sampling without replacement up to a per-document token budget) | spec 171 | Not specified (no size, no sampling rule) | — | NOT IN THESIS |
| Full document in the relation-analysis context | spec 171 | `D_{Ei1…Eik} ∼ LMaug relation_analysis(D, Ei1, …, Eik)` | §2.2.2 m.1289 | CONFIRMED (message format unspecified) |
| D_EntiGraph = Step-2 outputs **plus the summary (configurable)** | spec 172 | "we collect all sampled synthetic texts from Step 2 as the EntiGraph output: DEntiGraph = {DEi1...Eik, ...}". No summary. | §2.2.2 m.1296–1297 | DISCREPANCY: the thesis uses Step-2 texts only. Including the summary must be opt-in and default off. |
| Async, resumable generation, budget control | spec 174 | — | — | NOT IN THESIS |
| Paper target 455M tokens with GPT-4-Turbo | spec 174 | "generate 455M synthetic tokens from 1.3M real tokens using GPT-4"; fn 2: "We use the gpt-4-turbo model as of Aug. 19, 2024." | m.1172, m.1342–1344, m.1372 | CONFIRMED |
| Ablation: Llama 3.1 8B Instruct, 334M tokens | spec 174 | "we generate 334M synthetic tokens"; "We generated 334M EntiGraph tokens using Llama 3.1 8B Instruct" | §2.5.1 m.1526; §2.8.1 m.1856 | CONFIRMED |
| Per-document stats → Fig A.1 histograms | raw tokens, # entities, synthetic tokens (spec 174) | Fig A.1: "Histograms over the 265 QuALITY articles and books. (a) The token count of raw articles. (b) The number of extracted entities. (c) The token count of EntiGraph synthetic data (generated for each book)." Axes (rendered, PDF p.93): (a) x "Token count (K)", about 2–8.5K, bimodal (peaks ~2.5K and ~6.5–7K), y "Frequency" up to 30; (b) x "Entity count", 0–100, mode ~40, y up to ~41; (c) x "Token count (K)", about 0–5,500K per book (mean 455M/265 ≈ 1.72M), y up to 30. | A.1 m.3949–3971 | CONFIRMED |
| `--use-released-corpus` from HF | spec 174 | Corpus at `https://huggingface.co/datasets/zitongyang/entigraph-quality-corpus` (fn 3) | m.1373 | CONFIRMED (the option itself is a spec addition) |

### §5.4 Synthetic-data baselines

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Raw CPT: jointly tune epochs and replay on validation | spec 179 | "we jointly tune the number of epochs (repetition factor) and the RedPajama replay rate on accuracy over a QuALITY QA validation split" | §2.4.1 m.1359–1361; A.2 m.3989–3992 | CONFIRMED (grid values not given) |
| Raw CPT result | 4 epochs, replay 0.1 (spec 179) | "We select a configuration with 4 epochs and a 0.1 replay rate." | A.2 m.3992 | CONFIRMED |
| Rephrase CPT: easy/medium/hard prompts, temperature 1.0 | spec 180 | "repeatedly applies three fixed prompts (easy, medium, and hard rephrase) to QuALITY articles at temperature 1.0" | §2.4.1 m.1363–1366 | CONFIRMED |
| Number of rephrase styles | 3 (spec 180, Anexo A.4) | A.6.2 says "We use **four** rephrase styles:" (m.4620) but lists only Easy, Medium, Hard. Fn 5 (m.1375–1376) explains that Maini et al.'s 4th (QA) prompt is deferred to A.3. | m.4620 vs m.1366 | AMBIGUOUS (internal thesis inconsistency; three is correct for Rephrase CPT) |
| Rephrase corpus size | 38M tokens (spec 180) | "We stopped generating paraphrases at 38M tokens". Note: the last Rephrase point in vector-extracted Fig 2.2 is at about 33M (see Appendix X). | m.1367 | CONFIRMED (text); minor figure mismatch |
| Rephrase on Coursera | 22M (spec 180) | "For the Rephrase baseline, we generate synthetic data up to 22M tokens" | §2.5.3 m.1647–1648 | CONFIRMED |
| QA SFT: QA prompt, temperature 1.0, 28M tokens, same CPT procedure | spec 181 | "We repeat this prompt many times at temperature 1.0, resulting in 28M tokens ... We perform the same continued pretraining procedure as in §2.4.1 on Llama 3 8B" | A.3 m.4039–4041 | CONFIRMED |

### §5.5 Training

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Base model | Llama 3 8B Base, full-parameter, FSDP (spec 184) | "continue pretraining Llama 3 8B Base ... full parameter training with Fully Sharded Data Parallelism (FSDP, Zhao et al. [2023])" | A.2 m.3975–3982 | CONFIRMED |
| Context / batch | 2048 / 16 (spec 185) | "context length of 2048 and batch size of 16" | A.2 m.3976 | CONFIRMED (whether 16 is global is not stated; assume global, 16×2048 = 32,768 tokens/step) |
| LR schedule | 5% linear warmup + cosine, peak 5e-6 (spec 185) | "linear learning rate warmup for 5% of total steps, followed by cosine decay with peak learning rate 5e-6" | A.2 m.3976–3977 | CONFIRMED (min LR for CPT not stated) |
| EntiGraph CPT epochs | 2 (spec 186) | "on the 455M token EntiGraph corpus for 2 epochs with replay on the RedPajama dataset" | §2.4.1 m.1354–1355; A.2 m.4006 | CONFIRMED |
| Replay mechanism | 0.1, biased coin per batch from RedPajama (spec 186) | "For each training batch, we flip a biased coin such that with 10% probability we load RedPajama data instead of EntiGraph synthetic data." | A.2 m.3984–3987 | CONFIRMED |
| Scaling experiment | subsample without replacement to various sizes, one model per size (spec 187) | "we randomly subsample without replacement from the EntiGraph corpus with varying sample sizes, continually pretrain Llama 3 8B Base on each subsample" | §2.4.2 m.1410–1412 | CONFIRMED |
| Scaling grid sizes | log grid, e.g. 0.1M…455M (spec 187) | Not listed in the text. Vector-extracted from Fig 2.2: 36 EntiGraph points from ≈0.18M to ≈455M (list in Appendix X; they look like fractions of 455M). | Fig 2.2, PDF p.35 | CONFIRMED (grid only recoverable from the figure) |
| Instruction tuning | UltraChat, 1 epoch, batch 512, ctx 2048, warmup + cosine to 0, peak 5e-6 (spec 188) | "linear learning rate warmup followed by cosine decay to 0 with peak learning rate 5e-6, and train the model for 1 epoch with a batch size of 512 and context window of 2048" | A.2 m.3997–3999 | CONFIRMED (warmup fraction not stated) |
| AlpacaEval validation | optional (spec 188) | win rate vs GPT-4 "improves from 0% to 6.25%, comparable to Llama 2 Chat 13B's 7.7%" | A.2 m.3999–4001 | CONFIRMED |
| Throughput and time | ~6,090 tok/s on 8×H100, ~41 h for 455M×2 (spec 189) | "one 8×H100 node ... throughput of 6090 tokens per second ... 455M×2/6090 seconds, or about 41 hours" (= 41.5 h) | A.2 m.4003–4007 | CONFIRMED |

### §5.6 Evaluation

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Closed-book QA prompt | fixed 5-shot chain-of-thought (spec 192) | "We evaluate with 5-shot chain-of-thought prompting"; "we use the following fixed 5-shot prompt" | §2.4.2 m.1405–1406; A.7.1 m.4651–4652 | CONFIRMED |
| Sampling and selection | 64 samples, discard those not ending in A./B./C./D., pick a valid one at random, not majority vote (spec 192) | "its last two characters should be "A.", "B.", "C.", or "D." ... we sample 64 responses and select only those that parse to the correct format. From these valid attempts, we randomly select one as the final answer. This is different from majority voting in self-consistency prompting" | A.7.1 m.4734–4741 | CONFIRMED |
| Validity rule = last two characters | spec 547 | Same sentence as above. Whitespace stripping, stop sequences and max tokens are not specified. | m.4734–4735 | CONFIRMED |
| Closed-book sampling temperature | not stated in spec | not stated in thesis (only the RAG temperature is tuned, m.4152) | — | NOT IN THESIS (gap in both) |
| Report parse-error rate and bootstrap CI | spec 192 | — | — | NOT IN THESIS |
| Reference: Llama 3 8B Base | 39.49% (spec 192) | 39.49% | m.1381, m.1409 | CONFIRMED |
| Reference: Raw CPT | 38.15% | 38.15% | Fig 2.2 legend m.1381 | CONFIRMED |
| Reference: EntiGraph CPT (455M) | 56.22% | "from 39.49% ... to 56.22%" | m.1408–1409 | CONFIRMED |
| Reference: GPT-3.5 / GPT-4 closed-book | 44.81% / 51.30% | "GPT-3.5 achieves 44.81% accuracy and GPT-4 achieves 51.30%". Fig 2.4 text calls the GPT-4 baseline "GPT-4-Turbo" (m.1559). | m.1332–1333 | CONFIRMED |
| Coursera evaluation | same procedure, parser for multiple answers / variable options; curve starts where parse error < 5% (spec 193) | "we begin the scaling curve in Fig. 2.5 starting from token counts where parsing error rates fall below 5%". The Coursera prompt and parser are not described. | §2.5.3 m.1641–1646 | CONFIRMED (parser design NOT IN THESIS) |
| Summaries: short/long prompts | spec 194 | Table A.1 prompts (see §(b)) | A.7.2 m.4754–4766 | CONFIRMED |
| Summary metric | (i) atomic claims; (ii) true/false vs source; (iii) salient/cosmetic if true; normalize false and salient counts by the human summary's; average (spec 194) | "(i) We use GPT-4 to break the summary into atomic claims, similar to Min et al. [2023]; (ii) We provide both the list of claims and the source article to a judge model (also GPT-4). The judge determines whether each claim is true or false based on the source article. If the claim is true, we further ask the model to determine whether the claim is salient (contributes to the main message) or cosmetic (factual details that do not aid understanding). (iii) For each summary, we obtain the number of false and salient claims and normalize by the corresponding count from the human summary. We report the average of these normalized metrics across the QuALITY corpus articles in Figure 2.3." | A.7.2 m.4745–4752; §2.4.3 m.1485–1490 | CONFIRMED |
| Judge prompts | design your own, versioned (spec 194) | Not given. Judge = GPT-4 (fn 2: gpt-4-turbo as of Aug. 19, 2024, m.4782). | — | CONFIRMED (no prompts in thesis) |
| Summarizers compared | — | EntiGraph Instruct, Raw Instruct, GPT-3.5, GPT-4, each with short and long prompts (m.1494–1496). Table A.1 caption also lists "Reprhase Instruct" [sic], which Fig 2.3 does not include. | m.1494; m.4766 | info |
| RAG chunking | RecursiveCharacterTextSplitter, no overlap, chunk_size ∈ {256,512,1024} characters, metadata prepended (spec 196) | "Recursive CharacterTextSplitter from Chase [2022]" (LangChain) ... "non-overlapping chunks and tune chunk size in characters" ... "we prepend this metadata [title, author, year] to each document chunk" ... "Document chunk_size ∈ {256, 512, 1024}" | A.4.1 m.4090–4098; A.4.3 m.4149 | CONFIRMED |
| Embeddings / index | text-embedding-3-large; FAISS L2 (spec 196) | "OpenAI text-embedding-3-large"; "FAISS similarity search with a Euclidean distance metric". m.4113 also calls it "approximate nearest-neighbor search"; the index type is not given. | m.4100–4106, m.4116–4118 | CONFIRMED |
| K and reranker | K = 128; Cohere rerank-english-v3.0 (spec 197) | "We fix the number of retrieved chunks to K = 128"; "Cohere rerank-english-v3.0" | m.4143; m.4124 | CONFIRMED |
| RAG grid | k ∈ {1,2,4,8,16}; best_first/best_last; temperature ∈ {0.1,0.3,0.5,0.7} (spec 197) | identical list | A.4.3 m.4149–4152 | CONFIRMED |
| Context placement | contexts before the question (spec 197) | "placing retrieved contexts first, followed by the question and answer choices, significantly outperforms question-then-contexts; we use this format throughout" | m.4131–4133 | CONFIRMED |
| RAG sampling | 64 samples, same filter (spec 197) | "We generate 64 responses for each question and filter out responses that do not parse to one of the four choices. We then randomly select one valid response" | m.4135–4138 | CONFIRMED |
| Per-model grid search on validation | spec 198 | "For each language model + RAG pipeline, we independently tune ... via grid search on a QuALITY QA validation split" | m.4146–4147 | CONFIRMED |
| Recall@8 | proportion of questions whose correct article is among the 8 reranked chunks (spec 198) | "the proportion of questions for which the salient article appears in the top 8 reranked document chunks" | Table 2.4 caption m.1684–1685 | CONFIRMED |
| Oracle RAG | full document in context (spec 198) | "GPT-4 and GPT-3.5 Oracle RAG provide an upper bound with a perfect retriever, by placing the entire relevant document in-context" | m.1685–1686 | CONFIRMED |
| Open-book few-shot prompt | — | Not in the thesis: "We provide our full few-shot chain-of-thought evaluation prompts for the open-book setting in our code release." Tuned hyperparameters are also only in the code release (m.4153). | m.4128–4129 | NOT IN THESIS (must be designed or taken from the repo) |
| Lexical diversity | 100 random articles, Llama 3.1 tokenizer, n = 2,4,8,16, overlap / total synthetic tokens (spec 199) | "randomly select 100 QuALITY articles, tokenize them with the Llama 3.1 tokenizer ... count the n-grams in the synthetic data that appear in the set of n-grams for the raw article. For each n and synthetic augmentation method, we sum this overlap count across articles and normalize by the total number of synthetic tokens generated for the 100 articles" | §2.5.2 m.1600–1606 | CONFIRMED (counts are occurrences with multiplicity, summed over articles before normalizing) |
| Factuality sample | 150 random sentences, subjective/supported, proportion subjective and factuality rate with 95% bootstrap CI (spec 200) | "split the 455M token EntiGraph corpus into sentences and randomly sample 150 sentences ... label whether each sentence is subjective or not, and among non-subjective sentences ... supported by the article text or not." Factuality rate = supported non-subjective / non-subjective. Annotators were the authors. | §2.5.2 m.1573–1586 | CONFIRMED |

### §5.7 Theory

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Toy model M0 | off-diagonal i.i.d. Bernoulli(p), p = λ/V (spec 203) | "M0 ∈ {0,1}^{V×V}, which has i.i.d. Bernoulli off-diagonal entries with mean p"; "assume p = λ/V for some constant λ > 1" | §2.7.1 m.1744–1745, m.1753–1754 | CONFIRMED |
| Step t | sample (x_t, y_t) uniformly with x ≠ y; BFS from x_t in M0; if a path exists, add (x_t, z_i) for all i and (x_t, y_t) (spec 203) | "Sample (xt, yt) ∈ {(x,y) ∈ V² : x ≠ y} uniformly at random" ... "breadth-first search (BFS) on the directed graph represented by the adjacency matrix M0 starting at xt. If no such path exists, do nothing. If there exists a path (xt, z¹t, ..., z^kt t, yt) ... Dt = {(xt,z¹t), ..., (xt,z^kt t), (xt,yt)} ∪ Dt−1, D0 = Dsource; Mt = Mt−1 + Σ_{(x,y)∈Dt\Dt−1} Ixy". The path is the BFS shortest path (A.5, m.4202). | §2.7.1 m.1760–1767 | CONFIRMED |
| Acc definition | E[‖M_t‖₁ ∣ M0] / (V(V−1)), averaged over generation seeds (spec 203) | "Acc(Mt) = E[∥Mt∥1 ∣ M0]/(V(V−1)), where the expectation is over randomness from synthetic data generation (not the source documents Dsource)" | m.1771–1773 | CONFIRMED (number of seeds not stated) |
| Fig A.3 parameters | V = 100, p = 0.03, three regimes (spec 203) | "Accuracy Acc(Mt) with respect to time t, for V = 100 and p = 0.03" (so λ = 3). Panels (rendered, PDF p.104): (a) linear, t ∈ [0, 12,000], Acc 0.03 → ~0.66; (b) log-linear, t ≈ 1.5×10⁴–3.5×10⁴ (log x), Acc ~0.66 → ~0.88; (c) plateau, t ≈ 3.5×10⁴–10⁵, Acc ≈ 0.88–0.90. The x-axis label says "Number of synthetic tokens", but it is t. | A.5.1 m.4461–4462, m.4487–4488 | CONFIRMED |
| C_λ, ρ(λ) | C_λ = (1−ρ(λ))², ρ the smallest solution in [0,1] of ρ = exp(λ(ρ−1)) (spec 204) | identical (rendered PDF p.44) | Def. 2, m.1780–1783 | CONFIRMED |
| C_LB | 1 − 1/(V(V−1)) (spec 204) | identical (rendered) | m.1784 | CONFIRMED |
| C_UB | 1 − (1+ε) log V / (V(V−1) log λ) (spec 204) | identical (rendered; the denominator is V(V−1)·log λ, and ε is the same ε as in the theorem) | m.1784–1785 | CONFIRMED |
| Theorem 1 inequality | `p + C_λ(1 − C_LB^t)(1−ε) ≤ Acc(M_t) ≤ p + C_λ(1 − C_UB^t)(1+ε)` (spec 204) | **(p + C_λ(1 − C_LB^t))(1 − ε) ≤ Acc(M_t) ≤ (p + C_λ(1 − C_UB^t))(1 + ε)** as V → ∞, with probability → 1, for any t ≥ 1 and ε > 0. The (1 ± ε) factor multiplies the **whole** bracket including p, as both the theorem statement and the proof's last lines (PDF p.85) show. | Thm 1, m.1787–1789; proof A.5 m.4288–4307 | DISCREPANCY (parenthesization) |
| Mixture-of-exponentials model | y(x) = a − b1·r1^x − b2·r2^x − b3·r3^x, scipy curve_fit (spec 205) | "We fit the empirical observations to the formula y(x) = a − b1 r1^x − b2 r2^x − b3 r3^x ... We use the non-linear least squares method implemented by Virtanen et al. [2020]" (SciPy) | A.5.1 m.4499–4504 | CONFIRMED |
| Units of x | synthetic tokens in millions (spec 205) | "where x is the EntiGraph token count (in millions) and y(x) is the QuALITY QA accuracy" (in %) | m.4503 | CONFIRMED |
| Fitted coefficients | 64.5456 − 13.8352·0.9989^x − 8.4705·0.8961^x − 3.932·0.0546^x (spec 205) | "y(x) = 64.5456 − 13.8352 × (0.9989)^x − 8.4705 × (0.8961)^x − 3.932 × (0.0546)^x" (rendered PDF p.105). Sanity checks: y(0.1) = 39.39, y(455) = 56.16, RMS residual 0.26 pp against the 36 points extracted from Fig 2.6. | m.4507 | CONFIRMED |
| "Reference points" for the regression test | spec 205 | The thesis has no table of points; they are recoverable only from vector Fig 2.2/2.6 (Appendix X). Initial guess and bounds: "We provide the implementation in our code release" (m.4509). | — | NOT IN THESIS (points recovered approximately) |

### Anexo A header

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| License | CC BY 3.0 (spec 427) | "This work is licensed under a Creative Commons Attribution-3.0 United States License. https://creativecommons.org/licenses/by/3.0/legalcode" | m.26–28 | CONFIRMED (it is the US port, CC BY 3.0 US) |
| Section mapping (A.1→A.6.1, …, A.7→A.7.2/Tabla A.1) | spec 429–629 | all match the thesis sections | — | CONFIRMED |

---

## (b) Prompt-text diffs (Anexo A.1–A.7 vs thesis)

Method: thesis text was taken from the PDF with PyMuPDF (exact Unicode). Each prompt was diffed token by token against the spec code block after whitespace normalization, and then compared again at exact glyph positions in the monospace font (advance 4.2318 pt per character) to catch extra spaces and indentation.

All prompts are typeset in `SFTT0800` (cm-super typewriter, T1 encoding).

### Global issue: apostrophes (AMBIGUOUS, decide once)
Wherever the spec has ASCII `'`, the thesis PDF shows **U+2019 `’`**. Double quotes are ASCII `"` in both. In T1 typewriter fonts, an ASCII `'` in verbatim or listings typesets as the right-quote glyph unless `upquote` is loaded, while `"` stays straight. That is exactly the observed pattern (straight `"` everywhere, curly `’` everywhere), so the underlying prompt source almost certainly used ASCII `'`. For a byte-literal copy of the PDF, use `’`. To reproduce the original prompt string, keep ASCII `'`, which the spec already does. Occurrences:
- A.1: `article’s` (spec 440)
- A.2: `article’s`, `discussion’s` (spec 467)
- A.3: `article’s`, `discussion’s` (spec 496)
- A.6 (11): `Hugo’s` (560), `citizens’` (567, 575), `Huxley’s` (574), `Shakespeare’s` (589), `O’Brien` (601, 606), `Orwell’s` (605), `ship’s` (613, 620), `Melville’s` (620)
- A.4, A.5, A.7: none.

### A.1 entity_extraction (thesis A.6.1, PDF p.106, m.4526–4550)
Literal differences (thesis wins):
1. **Double space**: thesis `Your response should be  structured in a JSON format` (two spaces between "be" and "structured"); spec line 443 has one space.
2. **Double space**: thesis `  "summary":  "<A concise summary of the article>",` (two spaces after the colon); spec line 450 has one space.
3. Apostrophe `article’s` (see above).

Everything else matches word for word, including the typos to keep ("should include but not limited to", "* Object:" in the singular). The indentation matches too: bullets at 4 spaces, `discussion.` continuation at 6, the JSON lines at 2.

### A.2 pair relation (thesis A.6.1, PDF p.107, m.4557–4580)
Only the apostrophes differ (`article’s`, `discussion’s`). Line structure matches, including the 3-space continuation `   are required to rephrase ...`, `   the article.` and the 4-space `    in context of <title>`. The typo "each section of the output include" is kept.

### A.3 triplet relation (thesis A.6.1, PDF p.107–108, m.4584–4615)
1. Apostrophes (`article’s`, `discussion’s`).
2. **Indentation**: the thesis continuation line `<entity3> in context of <title>` is indented **4** spaces; spec line 509 uses **6**.
Words are otherwise identical. The thesis has no indent on "You are required to rephrase the content of the article three times:", unlike the pair prompt, and the spec matches this. That inconsistency suggests the line breaks are literal source formatting rather than automatic wrapping, so the spec's choice to keep them is reasonable.

### A.4 Rephrase easy / medium / hard (thesis A.6.2, PDF p.108, m.4622–4644)
**Identical** to the thesis for all three, including line breaks, once the `[EASY]/[MEDIUM]/[HARD]` labels are removed. Typos kept: "read a article", "every content". Thesis side note: A.6.2 says "We use four rephrase styles:" (m.4620) but lists three.

### A.5 QA SFT (thesis A.3, PDF p.95, m.4031–4037)
**Identical**, including the ~70-character line breaks.

### A.6 QuALITY 5-shot (thesis A.7.1, PDF p.109–110, m.4654–4732)
Only the 11 apostrophes differ. Confirmed: Example 3 uses `Choices:` instead of `### Choices`; `"Brave New World,"`, `"Romeo and Juliet,"`, `"1984,"` and `"Moby-Dick,"` have the comma inside the quotes in the Thought process lines; `Misérables` uses U+00E9 in both. There is one blank line between examples, and the block ends with `## Example 6`.
- Spec text issue (spec 547): "Tras el último ejemplo se añade `## Example 6`…". The literal prompt block already ends with `## Example 6`, so appending it again would duplicate it. Only the question block should be appended.
- How the real test question is appended after `## Example 6` (presumably `### Question` / `### Choices` / `### Thought Process and Answer`) is **not in the thesis**; the spec infers it.
- Validity rule (m.4734–4735): "If the model correctly follows the few-shot prompt format, its last two characters should be "A.", "B.", "C.", or "D."". CONFIRMED.

### A.7 Summarization prompts (thesis A.7.2, Table A.1, PDF p.111, m.4757–4766)
- The templates match exactly: `Summarize the article {article title} by {author name} for me.` and `Write an extremely long and detailed article regarding the book {article title} by {author name}.`
- AMBIGUOUS instantiation: the worked example under the short template reads **`Give a short summary of “Cosmic Yo-Yo” by Ross Rocklynne.`**, which is different wording from the template. The long example is `Write an extremely long and detailed article regarding the book “Cosmic Yo-Yo” by Ross Rocklynne.` Titles are wrapped in curly quotes “…” (typeset from TeX ``…''). Table A.2 (m.4829–4830) uses `Summarize the article “Defining Decay Down” by “David Plotz” for me.`, which quotes the author too. Table 2.2 uses `Summarize “Defining Decay Down”.` Choose and document: template only, or template plus quoted title.
- Table A.1 caption typo: "Reprhase Instruct".

---

## (c) Implementation-relevant details the spec omits (or the thesis leaves open)

**Generation (EntiGraph)**
1. Generator ID: `gpt-4-turbo` "as of Aug. 19, 2024" (m.1372, m.4782). No temperature, top-p or max-tokens is given for EntiGraph. Temperature 1.0 is stated only for Rephrase (m.1366) and QA SFT (m.4039).
2. Triplet subset: neither its size nor its selection rule is given (m.3946–3947).
3. D_EntiGraph contains only Step-2 relation texts (m.1296–1297). The Step-1 summary and entity list are not part of the corpus. Make the summary opt-in and off by default.
4. The relation-analysis user message format (how D, title and entities are passed) is not given. The prompt refers to `<title>`, so the title must be supplied.
5. Synthetic token counts (455M / 334M / 38M / 28M / 22M) do not state a tokenizer. CPT uses Llama 3 8B; the lexical-diversity analysis explicitly uses the Llama 3.1 tokenizer (the two share the 128K vocabulary).
6. Per-book EntiGraph volume averages ≈1.72M tokens, ranging up to ~5.5M (Fig A.1c). Entity counts range 0–100 with mode ~40 (Fig A.1b).

**Training**
7. Unspecified: optimizer and its hyperparameters, weight decay, gradient clipping, precision, minimum LR of the CPT cosine, sequence packing, BOS/EOS separators, and whether batch 16 is global (assume global: 16×2048 = 32,768 tokens/step, so ≈27.8K steps for 455M×2).
8. Replay: the RedPajama version is unspecified (bib points to `github.com/togethercomputer/RedPajama-Data`). It is not stated whether replay batches count toward the "2 epochs" (with a per-batch coin, the EntiGraph epochs likely define the length).
9. Scaling grid: the thesis doesn't say whether each subsample is trained for 2 epochs with identical hyperparameters. The reading "continually pretrain Llama 3 8B Base on each subsample" suggests the same recipe.
10. Raw CPT: the grid of epochs and replay rates searched is not given. Raw CPT = 1.3M × 4 epochs.
11. Instruction tuning: the warmup fraction and loss masking (assistant-only or not) are unspecified. The **Llama 3.1 8B Instruct chat template is applied to a Llama 3 8B Base–derived model**; its special header tokens exist in the Llama 3 vocabulary but are untrained in the base model. Raw Instruct = Raw CPT + the same instruction tuning.

**Evaluation**
12. Closed-book QA: sampling temperature, top-p, max new tokens and stop sequences are unspecified. A stop on the next `## Example` (or similar) is needed for the last-two-characters rule to work. The thesis also doesn't say what happens when all 64 samples are invalid (count as wrong).
13. Question formatting: the exemplars lower-case the question's first letter after the comma ("…in 1862, what is …") and append " There is only one correct choice." The thesis uses QuALITY `year` metadata (the exemplars and RAG metadata include year, m.4095–4097), but §2.3's template has no year.
14. RAG: the retrieval query is the contextualized question **including its four answer choices** (m.4110–4112). The FAISS index type is not given ("approximate nearest-neighbor" but "Euclidean"; IndexFlatL2 is a safe choice). The reranker returns all K reordered and the top k are kept (m.4124–4126). Open-book prompts and tuned hyperparameters exist only in the code release.
15. Coursera: the few-shot prompt, number of shots and multi-answer parser are not described.
16. Summaries: GPT-4 does claim splitting and judging. The salient definition is "contributes to the main message"; cosmetic is "factual details that do not aid understanding" (m.4749–4750). The human summary must go through the same pipeline to obtain the normalizers. [Resuelto en la Fase 2, DECISIONS D-EG-20: plot question, first reference, v1.3.] Unspecified: which sQuALITY reference summary is used (sQuALITY has several per story), which subset of articles is evaluated (sQuALITY covers only part of QuALITY), and summary sampling parameters. The metric is a mean of per-summary ratios.
17. Lexical diversity: overlap is counted over synthetic n-gram occurrences, with membership tested against the set of article n-grams, summed over the 100 articles and divided by total synthetic tokens. It is unstated which Rephrase subset is used.
18. Factuality: the sentence splitter and number of bootstrap resamples are unspecified.

**Theory**
19. For Fig A.3, λ = pV = 3. Numerically ρ(3) = 0.059520, C_λ = 0.884502 and p + C_λ = 0.9145, which matches the ≈0.9 plateau in Fig A.3(c). This makes a good regression test for `toy_model.py` / `bounds.py`. The number of seeds and of M0 draws is unstated.
20. log V / log λ is base-independent, so any log base works in C_UB. For V = 100, λ = 3: log V/log λ = 4.191807, C_LB = 0.999898990, C_UB(ε=0.1) = 0.999534244.
21. Mixture fit: the initial guess, bounds and maxfev are not given ("We provide the implementation in our code release", m.4509).

**Thesis-internal inconsistencies worth knowing**
- "four rephrase styles" with three listed (m.4620).
- The §2.3 question template differs from the few-shot exemplar format (m.1322 vs m.4656).
- Rephrase is stated as 38M tokens (m.1367), but the last Fig 2.2 point is ≈33M.
- Table A.1's short-prompt example wording differs from the template.
- "Reprhase Instruct" (m.4766).
- Proof typo "(a, z¹, z¹, …, zᵏ, b)", where z² was meant (m.4202).
- "Recursive CharacterTextSplitter" (m.4091) and "text-embedding -3-large" (m.4101) are line-break artifacts. The real names are `RecursiveCharacterTextSplitter` and `text-embedding-3-large`.

---

## (d) Identifiers mentioned (Ch. 2 + App. A, plus bibliography entries they cite)

| What | Identifier | Where |
|---|---|---|
| Code release | `https://github.com/ZitongYang/Synthetic_Continued_Pretraining.git` | fn 1, m.1371 |
| EntiGraph corpus (HF dataset) | `https://huggingface.co/datasets/zitongyang/entigraph-quality-corpus` | fn 3, m.1373 |
| EntiGraph CPT weights (HF model) | `https://huggingface.co/zitongyang/llama-3-8b-entigraph-quality` | fn 4, m.1374 |
| Synthetic generator | `gpt-4-turbo` (as of Aug. 19, 2024) | fn 2 m.1372; fn 2 m.4782 |
| Weak generator (ablation) | Llama 3.1 8B Instruct (no HF id given) | m.1522 |
| Base model | Llama 3 8B Base (Dubey et al. 2024a, `https://arxiv.org/abs/2407.21783`) | m.1354; bib |
| Closed-book comparators | GPT-3.5, GPT-4 (Fig 2.4 text: "GPT-4-Turbo") | m.1332–1333, m.1559 |
| Summarization judge | GPT-4 (= gpt-4-turbo Aug. 19, 2024) | m.4745–4747, m.4782 |
| QuALITY | Pang et al. 2022, NAACL, `https://aclanthology.org/2022.naacl-main.391` (doi 10.18653/v1/2022.naacl-main.391) | bib m.8589–8595 |
| sQuALITY | Wang et al. 2022, EMNLP, `https://aclanthology.org/2022.emnlp-main.75` | bib m.8871–8876 |
| Coursera Exam QA | from L-Eval, An et al. 2023 (no URL in bib) | m.1625; bib m.7670 |
| RedPajama | `https://github.com/togethercomputer/RedPajama-Data` | bib m.8821–8822 |
| UltraChat | Ding et al. 2023 (no URL); filtered per "The Alignment Handbook" `https://github.com/huggingface/alignment-handbook` (Tunstall et al. 2023). Likely HF id: `HuggingFaceH4/ultrachat_200k` (not stated in thesis). | m.3994–3995; bib m.7874, m.8846 |
| AlpacaEval | `https://github.com/tatsu-lab/alpaca_eval` | bib m.8354–8356 |
| Text splitter | LangChain `RecursiveCharacterTextSplitter`, `https://github.com/langchain-ai/langchain` | m.4091; bib m.7775 |
| Embeddings | OpenAI `text-embedding-3-large` (Neelakantan et al. 2022, `https://arxiv.org/abs/2201.10005`) | m.1702, m.4101, m.4116 |
| Vector index | FAISS (Douze et al. 2024, `https://arxiv.org/abs/2401.08281`) | m.1702–1703, m.4106 |
| Reranker | Cohere `rerank-english-v3.0` (`https://cohere.com/rerank`) | m.1703, m.4124; bib m.7807 |
| Atomic claims | FActScore, Min et al. 2023, `https://arxiv.org/abs/2305.14251` | m.1487, m.4746 |
| Rephrase prompts source | Maini et al. 2024, `https://aclanthology.org/2024.acl-long.757` | m.1364, m.4619 |
| Curve fitting | SciPy (Virtanen et al. 2020) | m.4504 |
| FSDP | PyTorch FSDP (Zhao et al. 2023) | m.3982, m.4004 |
| Random-graph lemmas | Karp 1990 ("The transitive closure of a random digraph"); Durrett 2010; van der Hofstad 2016 | A.5 m.4226, m.4239, m.4348 |
| Thesis license | CC BY 3.0 US, `https://creativecommons.org/licenses/by/3.0/legalcode` | m.26–28 |

---

## (e) Exact transcription of Definition 2 / Theorem 1 (from the rendered PDF, page index 44 = thesis p.28) and proof endpoints (index 99–101 = pp.83–85)

**Definition 2.** Let C_λ = (1 − ρ(λ))², where ρ(λ) denotes the extinction probability for a Poisson(λ) branching process (i.e., ρ is the smallest solution in [0, 1] to the fixed-point equation ρ = exp(λ(ρ − 1))). For any fixed ε > 0, we further define

    C_LB = 1 − 1 / (V(V − 1)),        C_UB = 1 − (1 + ε) log V / ( V(V − 1) log λ ).

LaTeX: `C_{\mathrm{LB}} = 1 - \frac{1}{V(V-1)}, \quad C_{\mathrm{UB}} = 1 - \frac{(1+\varepsilon)\log V}{V(V-1)\log\lambda}`

**Theorem 1.** *For any time t ≥ 1 and any ε > 0, the link density satisfies, with probability → 1,*

    ( p + C_λ (1 − C_LB^t) ) (1 − ε)  ≤  Acc(M_t)  ≤  ( p + C_λ (1 − C_UB^t) ) (1 + ε)     as V → ∞.

LaTeX: `\left(p + C_\lambda\left(1 - C_{\mathrm{LB}}^t\right)\right)(1-\varepsilon) \le \mathsf{Acc}(M_t) \le \left(p + C_\lambda\left(1 - C_{\mathrm{UB}}^t\right)\right)(1+\varepsilon) \quad \text{as } V\to\infty.`

The (1 ± ε) factor multiplies the whole bracket including p. The proof's final lines (thesis p.85) confirm this:
- Upper: Acc(M_t) ≤ |D_source|/(V(V−1)) + |R|(1 − (1 − q̄_{i,j})^t)/(V(V−1)) ≤ (1 + ε) ( p + (1 − ρ(λ))² ( 1 − ( 1 − (1+ε) log V / (V(V−1) log λ) )^t ) ).
- Lower: Acc(M_t) ≥ |D_source|/(V(V−1)) + |R\D_source|/(V(V−1)) · (1 − (1 − 1/(V(V−1)))^t) ≥ (1 − ε) ( p + (1 − ρ(λ))² ( 1 − ( 1 − 1/(V(V−1)) )^t ) ).
- Key intermediate steps: q̄_{i,j} = Σ_{(i,j)∈R} q_{i,j} / |R| ≤ (1 + ε) log V / (V(V−1) log λ) w.h.p.; (1−ρ)²(1−ε)V(V−1) ≤ |R| ≤ (1−ρ)²(1+ε/3)V(V−1); Lemma A.5.2: P[ℓ_{a,b} > (1+ε) log V / log λ] < exp(−V^ε δ); for (i,j) ∈ R\D_source, q_{i,j} ≥ 1/(V(V−1)).

**Spec correction for `bounds.py` (spec 204):** replace `p + C_λ(1 − C_LB^t)(1−ε) ≤ Acc ≤ p + C_λ(1 − C_UB^t)(1+ε)` with `(p + C_λ(1 − C_LB^t))(1−ε) ≤ Acc ≤ (p + C_λ(1 − C_UB^t))(1+ε)`. The C_λ, ρ, C_LB and C_UB definitions in the spec are correct.

**Related formulas (rendered):**
- Eq. (2.2) (p.28) and A.5.1 (p.89): Acc(M_t) ∼ p + C ( 1 − Σ_{k=1}^{∞} μ(k) (1 − a_k)^t ), where A ∼ B means A/B → 1 in probability as V → ∞ and a_k = k/(V(V−1)) (p.86–87).
- Erdős–Rényi approximation (p.86): Acc(M_t) ∼ p + C_λ ( 1 − Σ_{ℓ=0}^{∞} (λ−1)/λ^{ℓ+1} Σ_{k=1}^{∞} p_ℓ(k) (1 − k/(V(V−1)))^t ).
- Lemma A.5.3 / three phases (p.87–88): f(t) = Θ(p + t) for 0 ≤ t ≤ t1; Θ(log t) for t1 ≤ t ≤ t2; Θ(1) for t ≥ t2, with the change of variable T = tV(V−1).
- Fit (p.89): y(x) = a − b1 r1^x − b2 r2^x − b3 r3^x, fitted as **y(x) = 64.5456 − 13.8352 × (0.9989)^x − 8.4705 × (0.8961)^x − 3.932 × (0.0546)^x**, with x = EntiGraph tokens in millions and y = QuALITY QA accuracy (%).

---

## Appendix X — Reference numbers to report next to ours

### Exact numbers stated in the text/tables
| Id | Quantity | Value | Location |
|---|---|---|---|
| Fig 2.2 | Llama 3 8B Base (closed-book) | 39.49% | m.1381, m.1409 |
| Fig 2.2 | Raw CPT | 38.15% | m.1381 |
| Fig 2.2 | EntiGraph CPT @455M | 56.22% | m.1409 |
| Fig 2.2 / §2.3 | GPT-3.5 / GPT-4 closed-book | 44.81% / 51.30% | m.1333 |
| §2.3 / Table 2.4 | GPT-3.5 / GPT-4 open-book (Oracle RAG) | 72.60% / 86.09% (Recall@8 100.0) | m.1334, m.1680 |
| Table 2.4 | EntiGraph CPT + RAG | 62.60% acc, Recall@8 99.63 | m.1680 |
| Table 2.4 | Llama 3 8B Base + RAG | 60.35% acc, Recall@8 99.63 | m.1680 |
| §2.6 | Gain from RAG vs from EntiGraph | +20.86 (39.49→60.35) vs +16.73 (39.49→56.22): ">80%" | m.1716–1721 |
| Table 2.3 | n-gram overlap % EntiGraph (n=2/4/8/16) | 23.40 / 3.66 / 0.24 / 0.00 | m.1610 |
| Table 2.3 | n-gram overlap % Rephrase | 21.35 / 3.04 / 0.51 / 0.22 | m.1611 |
| §2.5.2 | Proportion subjective | 0.532 (95% bootstrap CI [0.455, 0.610]) | m.1584 |
| §2.5.2 | Factuality rate | 0.944 (95% bootstrap CI [0.889, 0.986]) | m.1586 |
| Fig 2.5 / §2.5.3 | Coursera: Llama 3 8B Base → EntiGraph CPT | 48.26% → 53.87% (log-linear up to 32M tokens) | m.1655, m.1671–1672 |
| A.2 | AlpacaEval win rate vs GPT-4 | 0% → 6.25% (Llama 2 Chat 13B: 7.7%) | m.4000–4001 |
| A.3 | QA SFT generation cost | > $5K for 28M tokens (OpenAI pricing, Sep 2024) | m.4073, m.4103 |
| A.5.1 | Mixture-of-exp fit | coefficients above | m.4507 |

### Approximate values read from vector figures (PyMuPDF `get_drawings`, calibrated on gridlines; about ±1–2% in x, ±0.05 pp in y)
- **Fig 2.2 / Fig 2.6, EntiGraph CPT (GPT-4-Turbo), 36 points, tokens (M): accuracy (%)**
  0.182:40.15; 0.319:41.15; 0.455:41.21; 0.592:41.73; 0.728:42.60; 0.864:43.02; 0.91:42.96; 1.14:43.39; 1.82:43.48; 2.73:44.14; 3.64:45.22; 4.55:45.65; 5.46:45.70; 6.37:47.25; 8.19:47.18; 9.1:47.57; 13.6:49.46; 22.8:50.33; 25.0:50.33; 29.6:50.74; 38.7:50.88; 45.5:51.23; 68.2:52.18; 114:52.52; 159:52.76; 191:53.13; 205:53.43; 237:53.84; 250:54.26; 296:54.56; 328:54.90; 341:54.85; 373:55.03; 414:56.00; 441:55.83; 450(≈455):56.22.
  Fig 2.2 and Fig 2.6 give the same points. The thesis fit gives RMS residual 0.26 pp on them, which makes them usable as "reference points" for the `mixture_exp_fit.py` regression test.
- **Fig 2.2 Rephrase CPT (GPT-4-Turbo), 20 points**: 0.168:38.78; 0.336:40.05; 0.672:40.85; 0.84:41.19; 1.01:41.22; 1.68:41.93; 2.02:41.64; 2.35:41.89; 2.69:42.00; 4.03:43.10; 6.05:43.86; 6.72:43.89; 8.06:43.95; 9.41:44.87; 11.4:45.31; 13.4:45.64; 16.8:46.07; 21.8:46.22; 24.2:46.42; 33.3:46.89. The text says generation stopped at 38M.
- **Fig 2.4 EntiGraph with Llama 3.1 8B Instruct**: 3.34:42.67; 15.0:46.05; 28.4:47.65; 33.4:47.95; 53.4:48.42; 107:49.33; 301:51.51; 334:51.70.
- **Fig 2.4 Rephrase with Llama 3.1 8B Instruct**: 2.38:42.00; 23.8:45.09; 104:47.29; 119:47.48.
- **Fig 2.5 Coursera EntiGraph (GPT-4-Turbo)**: 12.8:51.31; 19.2:52.25; 22.4:52.70; 32.0:53.81. Rephrase (single point below 5% parse error) is ≈22–23M: ≈51.0.
- **Fig A.2 QA SFT, 15 points**: 0.276:39.30; 0.552:41.09; 0.828:41.80; 1.38:42.79; 1.66:43.18; 1.93:43.92; 2.21:43.98; 2.48:44.23; 5.52:46.50; 8.28:48.86; 11.0:49.52; 13.8:50.37; 19.3:51.95; 22.1:52.20; 27.3:52.99.
- **Fig 2.3 closed-book summarization (salient ratio, false ratio, both relative to human = 1.0)**: Raw short (0.110, 2.41); Raw long (0.081, 8.78); GPT-3.5 short (0.131, 1.83); GPT-3.5 long (0.212, 4.51); GPT-4 short (0.176, 1.99); GPT-4 long (0.312, 4.34); EntiGraph short (0.499, 0.86); EntiGraph long (1.181, 3.95); Human (1.0, 1.0). Error bars are present in the figure but not extracted.
- **Fig A.3 toy model (V=100, p=0.03)**: see the table row in §5.7. The plateau ≈0.90 is consistent with p + C_λ(λ=3) = 0.9145.
