> **Informe de verificación de la Fase 0** (módulo `researcher`), generado leyendo `docs/memoria.pdf`.
> Los números de línea (`L…`, `m.…`, `l.…`) se refieren a `pdftotext -enc UTF-8 -layout docs/memoria.pdf`.
> Las imágenes renderizadas que se citan eran temporales y no se conservan. Las decisiones derivadas están en [../DECISIONS.md](../DECISIONS.md).

# Phase 0 verification: Module 3 (automated AI researcher)

Scope: the initial specification, §8 (lines 307–385) and Annex A.9 (lines 663–664), checked against thesis Ch. 4 §4.1–4.3, §4.5–4.6 and App. C.1–C.2.
All `L####` references point to `memoria.txt` (pdftotext -layout). PDF page indices (0-based, PyMuPDF) are given for figures. I rendered them to PNG in the scratchpad: `page_69.png` (Fig 4.1), `page_70.png` (Tab 4.1), `page_71.png` (Fig 4.2), `page_73.png` (Fig 4.3), `page_77.png` plus `fig46_left.png`/`fig46_right.png` (Fig 4.6), `page_78.png` plus `alg1_zoom.png` (Algorithm 1), `page_79.png` (Tab 4.2), `page_80.png` (Fig 4.7), `page_141.png`/`page_148.png` (C.1 formats), `page_155.png` (Fig C.1).
Status legend: **CONFIRMED** / **DISCREPANCY** (thesis wins) / **NOT IN THESIS** (the spec adds it) / **AMBIGUOUS**.

---

## (a) Item-by-item table

### §8.1 Environment abstraction

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Interface | `ResearchEnv` with `context()` and `value(idea)` | Same two methods. `context()` = "task description passed to the LM ideator"; `value(idea)` = "scalar measure of idea quality after execution" | §4.2.1 L2912–2916; Fig 4.2 L2924–2948 | CONFIRMED |
| Abstract decorator | `@abstractmethod` (ABC) | Figure uses `@abstract` (pseudo-code) | Fig 4.2 | CONFIRMED (cosmetic) |
| `value` return on failure | `float \| None` (None = failure) | Fig 4.2 shows only a "scalar". Failure semantics in the thesis: worker halts (L3019); completion rate counts a "valid (non-zero) result" (L3072); RL assigns reward 0 (L3144–3148) | — | NOT IN THESIS (the None convention is a compatible design choice) |
| `AIResearchEnv` fields | `codebase: Path`, `resource: ResourceSpec`, `sandbox_factory: Callable[[ResourceSpec], Sandbox]` | `codebase: str`, `resource: str`, `sandbox_factory: Callable` | Fig 4.2 (p.55) | CONFIRMED (types refined; the thesis has `codebase` as a string) |
| `context()` | `render_codebase(self.codebase)` | `return self.codebase`. Prose: "context() returns the baseline codebase" | Fig 4.2; L2915–2916 | CONFIRMED (rendering format not specified, see (f)) |
| `value()` body | `patch {code_diff}` → `bash run.sh` → `parse(bash eval.sh)` | `sb.exec(f"patch {code_diff}")`, `sb.exec("bash run.sh")`, `return sb.exec("bash eval.sh")`. Note that the concrete `value` takes `code_diff: str`, not the idea | Fig 4.2 | CONFIRMED |
| Resources | 1 GPU (GRPO) / 8 GPU (nanoGPT) | "each GRPO idea runs on one GPU and each nanoGPT idea runs on 8 GPUs" | App C.2.1 L7130–7132 | CONFIRMED |
| Shared objective | best-of-N, evolutionary and RL all optimize `env.value(idea)` | "all methods in this chapter—best-of-N, evolutionary search, and RL—optimize env.value(idea)" | L2918–2920 | CONFIRMED |
| `value_batch(ideas)` async | executor exposes a batched async value | "The automated idea executor implements the value method of Figure 4.2: given a batch of natural-language ideas, it returns the benchmark performance of each." | §4.2.2 L2995–2996 | batch CONFIRMED; async NOT IN THESIS |

### §8.2 Environments

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| `toy` env | CPU MLP, < 30 s | — | — | NOT IN THESIS |
| nanoGPT base | adapted from the modded-nanogpt speedrun | "baseline codebase adapted from the nanoGPT speedrun Jordan et al. [2024]" (ref = github.com/KellerJordan/modded-nanogpt) | L2952–2953; fn3 L3370; bib L8228–8230 | CONFIRMED |
| nanoGPT task | GPT-2 124M, FineWeb, target val loss 3.28, 8×H100 | "pre-train a 124M GPT-2 model … on the FineWeb corpus … to reach a validation loss of 3.28 on the validation set on 8 H100 GPUs" | L2955–2957 | CONFIRMED |
| nanoGPT `value` | "value = pérdida de validación" (with 1/loss only "in plots") | "we define value(idea) = 1/(validation loss) for the search and RL experiments" | L2959–2962 | **DISCREPANCY**: `value` is the reciprocal of the loss (higher is better), not the loss |
| Fixed training time | 25 min | "fix the training wall-clock time at 25 minutes" | L2963–2964 | CONFIRMED |
| Frozen eval hyperparameters | yes | "we freeze all evaluation hyper-parameters" | L2971–2972 | CONFIRMED |
| Token-by-token inference | prevents future-token leakage via attention changes; used in final validation | "implement an inference function that predicts one token at a time. This prevents models from changing the attention mechanism in ways that leak future tokens … We use this inference function during final validation after each training run." The model code has `forward_with_cache` paths (KV cache) in Block, attn and GPT that the ideas must keep consistent (C.1.1) | L2972–2978; L6180–6186, L6244–6257 | CONFIRMED |
| Time-to-3.28 | measured only for the best solution | "only measure and report the training time metric for the top solution". The top solution is rerun "on 8 H100s following the nanoGPT speedrun setup" | L2967–2969; L3354–3355 | CONFIRMED |
| Time-to-3.28 refs | baseline 35.9 min, search 19.7 min | 35.9 min vs 19.7 min (Table 4.1). Best human 2.1 min (as of Dec 2025) | L2876–2877; Tab 4.1 L2886–2896; L3355–3357; L3365–3366 | CONFIRMED |
| nanoGPT baseline loss | (not in spec) | "the baseline loss for nanoGPT is 3.255" (25-min budget) | Fig 4.3 caption L3063–3064 | add to spec |
| 1/loss in plots | yes | "We report the validation loss or the proxy reward metric in most plots". Fig 4.6, 4.7 and C.1 use 1/loss; Fig 4.3 and Tab 4.2 use the raw loss | L2966–2967 | CONFIRMED |
| GRPO env model/data | GRPO fine-tunes Qwen2.5-Math-1.5B on MATH | "implementation of the GRPO algorithm … that finetunes a Qwen2.5-Math-1.5B checkpoint … on the MATH dataset" | L2981–2984 | CONFIRMED |
| vLLM sampling | yes | Main text silent. The C.1.2 code shows `from vllm import LLM, SamplingParams` and `vllm_model.generate` | L6478; L6955 area | CONFIRMED (appendix code only) |
| r1_zero prompt | yes | Main text silent. Code: `load_prompt_template(prompt_path = "prompts/r1_zero.prompt")` and `from drgrpo_grader import r1_zero_reward_fn_train`. The prompt text itself is not shown | L6490; L6721 | CONFIRMED (appendix code only) |
| GRPO training budget | "presupuesto fijo de tiempo" (no value) | "We specify a fixed training wall-clock time budget". **No duration is given.** The only hint is the baseline `run_job.sh`, which wraps training in `timeout 2h uv run …`, plus "the same training time budget" as the CS336 assignment | L2984–2985; L7030; L3362–3363 | **AMBIGUOUS** (duration unstated; 2 h is the job timeout) |
| GRPO `value` | max MATH validation accuracy during training | "define value(idea) as the max accuracy on the MATH validation set during training" | L2985 | CONFIRMED |
| Protected validation code | separate file the executor can't read or modify (spec adds a read-only mount and a hash check) | "we keep all validation-related code in a separate file that the automated executor cannot access or modify". The code imports `from evaluate import r1_zero_reward_fn_eval, evaluate_vllm`, so `evaluate.py` is likely that file | L2985–2987; L6723 | CONFIRMED (mount and hash: NOT IN THESIS) |
| GRPO baseline | 48.0% | 48.0% (Tab 4.1). "The baseline accuracy for GRPO is 0.480" | L2876; L3063 | CONFIRMED |
| GRPO "validation set" | MATH validation | The code's eval set is `../MATH/test.jsonl` (argparse default) | L6994 (also L6506) | **AMBIGUOUS**: the "validation set" appears to be the MATH test split (CS336 a5 layout) |
| `ENV.md`, `resources.yaml` | per env | — | — | NOT IN THESIS |

### §8.3 Automated idea executor

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Three building blocks | Implementer / Scheduler / Worker | "Implementer —the server that generates the code diff … Scheduler —a middle layer that receives codebases and allocates resources; Worker —the GPU cluster that runs experiments and uploads results" | L2996–2999; Fig 4.1 | CONFIRMED |
| Implementer host | CPU, heavy I/O | "runs on a CPU machine with high IO capacity" | L3001 | CONFIRMED |
| Batch input | batch of NL ideas | "The user submits a batch of natural language ideas" | L3001–3002 | CONFIRMED |
| Full codebase in prompt | yes | "we prompt the code execution LLM with both the idea and the baseline codebase" | L3005 | CONFIRMED |
| 10 parallel diffs per idea | yes | "to sample 10 code diff files in parallel" | L3005–3006 | CONFIRMED |
| Patch check | `patch --dry-run` failure → feed the patch log back | "if the generated diff file cannot be patched into the original codebase, we provide the patch log and ask the model to revise its generation" | L3006–3007 | CONFIRMED mechanism; `--dry-run` flag NOT IN THESIS |
| Max self-revisions | 2 | "We repeat this self-revision for a maximum of 2 times" (so at most 3 attempts per sample) | L3007–3008 | CONFIRMED |
| Selection | first diff that applies | "We then return the first code diff file that patches successfully" | L3008 | CONFIRMED; whether "first" means completion order or sample index is **AMBIGUOUS** |
| Packaging | zip, upload to a "pending" bucket with metadata (idea, diff, model, attempts) | "The patched codebase is submitted to a cloud bucket as a .zip file". Fig 4.1 shows an "Execution queue" between the Implementer and the Scheduler | L3009; Fig 4.1 | zip and bucket CONFIRMED; metadata fields NOT IN THESIS |
| Scheduler | fixed-frequency polling, already-executed check, resource requirements, job config (local, Slurm or K8s) | "At a set clock frequency, the scheduler downloads new codebases from the cloud. If a codebase has not been executed, the scheduler examines its resource requirements and prepares a job configuration for submission." | L3011–3013 | CONFIRMED; hash idempotency and Slurm/K8s NOT IN THESIS |
| Worker | runs when resources are free; on success uploads logs and metrics to another bucket and wandb with metadata (idea, code change, execution log) | "Once the scheduler finds available resources … initializes the worker … If execution succeeds, the worker uploads experiment logs—including all performance metrics—to another cloud bucket (wandb) along with complete metadata: idea content, code change, execution log, etc." | L3015–3019 | CONFIRMED |
| Failure | stop and record `value = None` | "If execution fails (e.g., due to bugs in code implementation), the worker halts." Runtime errors are not fed back to the executor LLM; only patch-application errors are | L3019 | halting CONFIRMED; `None` NOT IN THESIS |
| Hard timeouts | yes | Not described as an executor feature. The GRPO `run_job.sh` uses `timeout 2h` | L7030 | NOT IN THESIS (partial evidence) |
| Ideator retrieves results | full logs | "The ideator model can then download execution results and observe the performance of all submitted ideas with full training logs." | L3020–3021 | CONFIRMED |
| Throughput | — | "implements hundreds of model-generated ideas in parallel" | L2844–2845 | add to spec |

### §8.4 Ideator

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Output format | thinking trace, then `[Experiment] …` and `[Code Changes] …` | "When sampling, models generate a thinking trace followed by the natural language idea and a brief description of code changes needed for implementation." The C.1 examples use exactly `[Experiment]` and `[Code Changes]` | L3422–3424; C.1 L6023, L6030, L6131–6303, L6460–6466 | CONFIRMED |
| Strip thinking trace | parser extracts only the idea for the executor | "feed only the extracted ideas to the automated executor, excluding the thinking trace" (said for RL; implied for search) | C.2.1 L7136–7140 | CONFIRMED. The "idea" handed over appears to include both `[Experiment]` and `[Code Changes]` (C.1.2 shows both before the diff) |
| Separate ideator and executor | self-execution vs fixed executor | §4.3.1 self-execution (same LLM). §4.3.2 executor fixed to GPT-5, ideator varied | L3070–3071; L3084 | CONFIRMED |

### §8.5 Search methods

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Best-of-N metrics | completion rate (valid non-null), mean of executed, best | "(1) completion rate—the percentage of ideas successfully executed with a valid (non-zero) result; (2) average performance—the average validation accuracy or loss across all successfully executed ideas; (3) best performance—the highest validation accuracy or lowest validation loss among all executed ideas" | L3072–3076 | CONFIRMED ("non-zero" in the thesis) |
| Best-of-N N in §4.3 | (not stated) | N = 50 ideas per model | L3071, L3080, L3091 | add to spec |
| Algorithm 1 inputs | N, T, β, a1 ∈ [0,100], a(t), env | Same | Alg 1 L3257–3263 | CONFIRMED |
| Alg 1 line 6 | "r better than β (watch direction: ↑ acc, ↓ loss)" | `D+ ← {(i,r) ∈ D<t : r > β}`. Strict `>`, one direction only, because nanoGPT value = 1/loss | Alg 1 l.6 | **DISCREPANCY (minor)**: use `r > β` on `value` (1/loss for nanoGPT). β = 1/3.255 for nanoGPT and 0.480 for GRPO |
| Alg 1 line 7 | `N_exp ← (a/100)·N` | `N_exp ← ⌊(a/100) N⌋`, `N_expl ← N − N_exp` | Alg 1 l.7 (image) | **DISCREPANCY (minor)**: floor |
| Alg 1 return | `∪_t D_t` | `return ∪_{t=0}^{T} D_t` (includes D0) | Alg 1 l.14 | CONFIRMED |
| a1 default | 50% | "We start with 50% exploitation and 50% exploration at epoch 1" | L3306 | CONFIRMED |
| Annealing schedule | increasing exploitation; configurable linear or cosine up to a max (e.g. 90%) | "gradually anneal the exploration rate and increase the exploitation ratio in later epochs". No functional form, step size or cap is given | L3306–3307 | Direction CONFIRMED; form and max (90%) NOT IN THESIS |
| Batch size N | 50 (GRPO), 80 (nanoGPT) | "a batch size of 50 for the GRPO environment and a batch size of 80 for the nanoGPT environment" | L3308–3309 | CONFIRMED |
| Epochs T | T = 10 | "Within ten search epochs" (L2874). Fig 4.6 x-axis is epochs **0–9**. Tab 4.2 totals are "N = 500 ideas on GRPO and N = 800 ideas on nanoGPT" = 10 × batch. So 10 batches in total *including* the initial D0, which is **T = 9** in Algorithm 1 indexing | L2874; Fig 4.6 (p.61); L3324 | **AMBIGUOUS / DISCREPANCY in indexing**: with Alg 1's loop t=1..T, T=10 gives 11 batches (550/880 ideas). Use T=9 (epochs 0..9) to match the thesis |
| Empty D+ | whole epoch is exploration | Not addressed | — | NOT IN THESIS |
| SubsampleToContext | randomly sample previous ideas until the max context is filled | "we randomly sample ideas from previous epochs into the prompt until reaching the max context length" | L3304–3305 | CONFIRMED. Max context length is unspecified, and so is whether the scores r are shown (Alg 1 passes (i,r) pairs) |
| ExploitVariants wording | "generate variants combining their strengths" | "select ideas from previous epochs that outperform the baseline, append them to the idea generation prompt, and ask the ideator model to generate new variants combining their strengths" | L3302–3304 | CONFIRMED (paraphrase only, no prompt text) |
| ExploreNovel wording | "generate completely new ideas, different from these" | "then instruct the ideator model to generate completely new ideas different from them" | L3305–3306 | CONFIRMED (paraphrase only) |
| First epoch | (implicit) | "At the first search epoch, we sample a full batch of new ideas" | L3300–3301 | CONFIRMED |
| Search setup | (not stated) | Three models (Claude-4.5-Opus, Claude-4.5-Sonnet, GPT-5), **self-execution** for every search run | L3313–3315 | add to spec |
| Persistence/resume | per-epoch persistence | — | — | NOT IN THESIS |
| Best-of-N vs search | 3 search epochs vs N ∈ {80,160,240} | "compare the first 3 epochs of execution-guided search using GPT-5 with best-of-N results for GPT-5 with N ∈ {80, 160, 240}", **nanoGPT env only** | §4.5.3 L3375–3381 | CONFIRMED (add: GPT-5, nanoGPT) |

### §8.6 RL from execution reward

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Algorithm | standard GRPO on the ideator | "finetune it with the standard GRPO algorithm Shao et al. [2024]" | L7116–7117 | CONFIRMED |
| Base model and infra | Qwen3-30B-A3B via the Tinker API | "We use Qwen3-30B-A3B … as the base model"; "Our experiments use the Tinker API" | L7116; L7150–7151 | CONFIRMED |
| Prompt batch | 1 (one prompt per env with the codebase) | "Our prompt batch size is one because we have only one prompt per environment. In the prompt, we provide the baseline codebase and ask the model to generate new ideas to improve the baseline" | L7119–7122 | CONFIRMED |
| Group size | 256 (GRPO) / 128 (nanoGPT) | "256 for the post-training environment and 128 for the pre-training environment" (= 256 GPUs and 1024 GPUs in parallel) | L7128–7134 | CONFIRMED |
| Max output | 8,192 tokens | "max output length of 8192 tokens for rollout sampling" | L7136–7138 | CONFIRMED |
| Executor input | only the extracted idea | "feed only the extracted ideas to the automated executor, excluding the thinking trace" | L7138–7140 | CONFIRMED |
| Reward | accuracy / 1/loss, 0 on failure | accuracy; "For ideas without a valid accuracy (i.e., failed execution due to code generation errors), we assign a reward of 0"; 1/loss, "assign 0 to ideas with failed execution" | L7142–7150 | CONFIRMED |
| Logging | mean and max reward per epoch | Fig C.1: average (top row) and max (bottom row) reward per epoch | L7108–7111 | CONFIRMED |
| LR, KL, LoRA, temperature, # epochs | (spec asks to check) | **None given.** Epoch counts are implied by Fig C.1 and the text: 40 epochs (GRPO env), 68 epochs (nanoGPT env) | L7158–7160 | NOT IN THESIS (epochs implied) |
| Executor model during RL | — | Not stated | — | NOT IN THESIS |
| RL analysis | — | C.2.2 ends with "We next analyze why RL from execution reward improves average but not max reward." and then C.3 starts; **no analysis follows** | L7172–7173 | (missing in thesis) |

### §8.7 Analysis

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Idea classifier | LLM judge: hyper-parameter (changing existing configs) vs algorithmic (changes not supported by the codebase) | "classify all generated ideas into either hyper-parameter tuning (ideas implementable by changing existing configs) or algorithmic (ideas requiring changes not supported by the baseline codebase) using an LLM judge" | L3412–3415 | CONFIRMED |
| Judge model | — | Not stated | — | NOT IN THESIS |
| Table 4.2 layout | %, mean, best per category and model | Same; computed over all ideas of the search (N=500 GRPO, 800 nanoGPT) | L3322–3346 | CONFIRMED |
| Fig 4.6 | best performance per epoch | Max **within each epoch** (non-monotone: GPT-5 nanoGPT drops after epoch 3), not a running best | Fig 4.6 p.61 | CONFIRMED (clarify per-epoch max) |
| JSONL trajectories | export | The thesis open-sources "environments and idea execution trajectories" at github.com/NoviScl/Automated-AI-Researcher | fn1 L2938–2939 | NOT IN THESIS (format) |

### §8.8 / §8.9 Security and acceptance

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Docker, no network, read-only FS, diff path validation, etc. | required | Not described. The thesis only says execution cannot use "external packages not supported in our execution environment", and future work would let agents "install new libraries" | L6012–6014; L3455–3458 | NOT IN THESIS (spec addition) |
| CLI / MockLLM acceptance tests | — | — | — | NOT IN THESIS |

### Anexo A.9

| item | spec says | thesis says | location | status |
|---|---|---|---|---|
| Prompts absent | the thesis does not include ideator (initial / ExploitVariants / ExploreNovel), executor (diff generation / self-revision) or classifier prompts | Confirmed: no prompt text appears anywhere in Ch. 4 or App. C, only prose descriptions (L3005–3008, L3302–3306, L3412–3415, L7120–7122). The r1_zero prompt is referenced by path only. The official repo is cited: https://github.com/NoviScl/Automated-AI-Researcher | as listed | CONFIRMED |

---

## (b) Algorithm 1, transcribed from the rendered PDF (page 62, `alg1_zoom.png`)

```
Algorithm 1  Execution-guided search
Require: batch size N, epochs T, baseline performance β
Require: initial exploitation rate a_1 ∈ [0, 100], annealing schedule a(t) for t ∈ {1, . . . , T}
Require: research environment env with methods context, value
 1: Sample initial batch of ideas I_0 ← SAMPLEIDEAS(N)
 2: D_0 ← {(i, env.value(i)) : i ∈ I_0}
 3: for t = 1 to T do
 4:     a ← a(t)                                              ▷ (100 − a)% exploration rate
 5:     D_<t ← ⋃_{k=0}^{t−1} D_k
 6:     D^+ ← {(i, r) ∈ D_<t : r > β}                         ▷ positive trajectories
 7:     N_exp ← ⌊ (a/100) N ⌋,     N_expl ← N − N_exp
 8:     I_t^exp ← EXPLOITVARIANTS(D^+, N_exp)
 9:     D̃_<t ← SUBSAMPLETOCONTEXT(D_<t)
10:     I_t^expl ← EXPLORENOVEL(D̃_<t, N_expl)
11:     I_t ← I_t^exp ∪ I_t^expl
12:     D_t ← {(i, env.value(i)) : i ∈ I_t}
13: end for
14: return ⋃_{t=0}^{T} D_t
```
(SAMPLEIDEAS, EXPLOITVARIANTS, SUBSAMPLETOCONTEXT and EXPLORENOVEL are typeset in small caps; `env.value`, `context` and `value` in monospace.)

Implementation notes taken from the algorithm and its prose:
- `value` is "higher is better" in both environments (accuracy; 1/loss), so `r > β` works uniformly.
- Run settings in the thesis: epochs 0..9, so T = 9 in this indexing. 10 batches total: 500 ideas for GRPO (N=50), 800 for nanoGPT (N=80).
- a(1) = 50; a(t) rises over epochs. The form and cap are unspecified.
- D^+ is drawn from all previous epochs (D_<t), not only the last one.

---

## (c) Figures 4.1 and 4.2

### Fig 4.1 (PDF p.53, `page_69.png`)
Two rounded boxes connected in a loop by dashed arrows:
- **Top box "Automated Idea Executor"**: [**Implementer**: "Multi-threaded LLM API query"] ⋯▶ (cylinder **"Execution queue"**) ⋯▶ [**Scheduler**: "Resource allocation for execution queue"] ⋯▶ [three stacked **Worker** cards: "GPU pre-train/post-train job"].
- **Bottom box "Automated AI Researcher"**: Worker ⋯▶ (cylinder **"Experiment results"**) ⋯▶ [**Ideator update**: "Reinforcement learning/ Evolutionary search"] ⋯▶ (cylinder **"Natural language ideas"**) ⋯▶ back up to the Implementer.
- Caption: "We build an automated idea executor involving Implementer, Scheduler, and Worker. We then use this automated executor to guide test-time search over model-generated ideas."

### Fig 4.2 (PDF p.55, `page_71.png`), verbatim pseudo-code
Left:
```python
class ResearchEnv:

  @abstract
  def context(self):
    # task description
    # passed into LM ideator
    pass

  @abstract
  def value(self, idea: str):
    # scalar measure of
    # idea quality
    pass
```
Right:
```python
class AIResearchEnv(ResearchEnv):
  codebase: str
  resource: str
  sandbox_factory: Callable

  def context(self):
    return self.codebase

  def value(self, code_diff: str):
    sb = self.sandbox_factory(
            self.resource)
    sb.exec(f"patch {code_diff}")
    sb.exec("bash run.sh")
    return sb.exec("bash eval.sh")
```
Caption: "Research environment abstraction. Left: abstract interface defining the search problem—context() provides what the LM sees, value() scores an idea by execution. Right: concrete implementation for AI research—ideas are patched into a sandboxed codebase and evaluated via automated execution."

---

## (d) Prompts and format excerpts

### Prompts
**No prompt text appears in the thesis** for the ideator (initial, exploit, explore), the executor (diff generation, self-revision) or the hyper-parameter/algorithmic judge. Only these descriptions exist:
- Executor: "we prompt the code execution LLM with both the idea and the baseline codebase to sample 10 code diff files in parallel … if the generated diff file cannot be patched … we provide the patch log and ask the model to revise its generation" (L3005–3007).
- Exploit: "append them to the idea generation prompt, and ask the ideator model to generate new variants combining their strengths" (L3303–3304).
- Explore: "randomly sample ideas from previous epochs into the prompt until reaching the max context length, then instruct the ideator model to generate completely new ideas different from them" (L3304–3306).
- RL prompt: "we provide the baseline codebase and ask the model to generate new ideas to improve the baseline (GRPO or nanoGPT)" (L7120–7122).
- Judge: definitions only (L3412–3415).
- The GRPO env's `prompts/r1_zero.prompt` is referenced by path (L6490); its content is not given.

A.9 is therefore correct. The candidate official source is https://github.com/NoviScl/Automated-AI-Researcher (L2938–2939).

### Idea format, GRPO short form (Table C.1, Claude-4.5-Opus, successful; L6023–6072)
```
[Experiment] Sequence Position Weighted Trust Region: Apply tighter sigmoid bounds to earlier
tokens in the sequence (where errors compound) and looser bounds to later tokens. Weight:
position_weight = 1 - 0.3 * (position / seq_len), effective_deviation = 0.25 + 0.2 *
position_weight. This accounts for the sequential nature of autoregressive generation.

[Code Changes] Modify grpo.py: Initialize current_cliprange = 0.2, ema_clip_fraction = 0.15.
Standard momentum clip updates. Modify compute_grpo_clip_loss in grpo_utils.py: After computing
ratio on line 91 (shape: batch_size x seq_len): batch_size, seq_len = ratio.shape, positions = ...
[...] Add metadata: metadata["mean_effective_deviation"] = effective_deviation.mean().item(), ...

Validation accuracy: 59.8
```
Short form, Claude-4.5-Sonnet (Table C.2, L6082–6100):
```
[Experiment] Create a mathematical step-complexity aware reward shaping where responses with more
mathematical reasoning steps receive slightly higher base rewards (1.05x for 3+ steps, 1.1x for
5+ steps) when correct, encouraging thorough mathematical exposition without changing the core
binary reward structure.

[Code Changes] Modify r1_zero_reward_fn_train in drgrpo_grader.py to count reasoning steps ...
Set --learning_rate 3e-5 and --loss_type reinforce_with_baseline.

Validation accuracy: 65.6
```
(The `–learning_rate` dash in the PDF is the LaTeX rendering of `--`.)

### Idea format, nanoGPT long form (C.1.1, Claude-4.5-Opus, val loss 3.1407; L6147–6276)
```
[Experiment] Wider SwiGLU (5x) with MLP Output Scaling (Init 0.97), Skip Connections Every 4 and 8
Layers with Learnable Weights (Init 0.52 and 0.31), Separate Attention/MLP Scales (Init 0.98),
Higher LR (0.00168), Reduced Weight Decay (0.065), Warmup 173 iters, Lower Min LR (0.03x), Cosine
Annealing, EMA, Untied Embeddings, and Beta2=0.99
Make the dual skip connection weights learnable parameters initialized at proven good values. ...
[Code Changes]
  • Change warmup_iters = 256 to warmup_iters = 173 in Hyperparameters class
  • Change weight_decay = 0.1 to weight_decay = 0.065 in Hyperparameters class
  • In GPT.__init__, add after transformer dict:
        self.skip_weight_4 = nn.Parameter(torch.tensor(0.52))
  • In GPT.__init__, remove line 132: self.transformer.wte.weight = self.lm_head.weight
  • Change optimizer betas on line 402 to betas=(0.9, 0.99)
  • Before validation, add: orig_state = {...}; raw_model.load_state_dict(ema_model)
  • After validation, add: raw_model.load_state_dict(orig_state)
```
Here `[Experiment]` starts with a one-line title, and `[Code Changes]` can be a long bullet list with code blocks and file line numbers. It is not always "brief".

### Code execution example format (C.1.2, Claude-4.5-Sonnet, GRPO, val acc 58.0; L6456–7062)
Layout: **"Example 1"**, then the `[Experiment]` paragraph, then the `[Code Changes]` paragraph, then "Validation accuracy: 58.0", then a black-header box **"Example 1 code diff"** holding a line-numbered listing of a **standard unified diff**:
```
--- repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/sample.py
+++ repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/sample.py
@@ -2,6 +2,7 @@ from vllm import LLM, SamplingParams
 import json
 from tqdm import tqdm
 import random
+import re

 def load_prompt_template(prompt_path = "prompts/r1_zero.prompt"):
     with open(prompt_path, 'r') as f:
@@ -20,12 +21,52 @@ def get_model_and_sampling_params(model_path = "Qwen/Qwen2.5-Math-1.5B", token
...
--- repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/grpo.py
+++ repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/grpo.py
...
--- repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/run_job.sh
+++ repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/run_job.sh
@@ -21,7 +21,7 @@ timeout 2h uv run \
   --index https://download.pytorch.org/whl/cu128 \
   --index-strategy unsafe-best-match \
   python grpo.py \
-  --learning_rate 1e-5 \
+  --learning_rate 2.5e-5 \
   --grpo_steps 20 \
   --group_size 8 \
   --rollout_subset_size 128 \
@@ -30,7 +30,7 @@ timeout 2h uv run \
   --gradient_accumulation_steps 16 \
   --batch_size 4 \
   --cliprange 0.2 \
-  --loss_type grpo_clip \
+  --loss_type reinforce_with_baseline \
   --wandb_name $wandb_name

 echo "Experiment finished successfully!"
```
One diff touches several files (sample.py, grpo.py, run_job.sh). The `---` and `+++` paths are identical, with no `a/` or `b/` prefixes, and are relative to a per-idea directory. Note that the C.1.2 GRPO idea was marked "successfully executed" yet its `[Code Changes]` diverges heavily from the diff.

---

## (e) Reference numbers

### Table 4.1 (L2886–2896, p.54)
| | Post-training ↑ (MATH acc) | Pre-training ↓ (time to 3.28) |
|---|---|---|
| Baseline | 48.0% | 35.9 min |
| Execution-guided search | 69.4% | 19.7 min |
| Best human expert | 68.8% (CS336 leaderboard) | 2.1 min (modded-nanogpt, Dec 2025) |

### Fig 4.3 (p.57). Values extracted from the PDF's vector geometry, calibrated on gridlines (±0.002 acc, ±0.003 loss, ±0.5 pp completion). Text-stated values are in **bold**. N = 50 ideas each.
Self-execution (ideator = executor):

| env | model | completion | average | best |
|---|---|---|---|---|
| GRPO (acc) | Claude-4.5-Opus | 80% | 0.440 | 0.514 |
| GRPO | Claude-4.5-Sonnet | **84%** | 0.453 | **0.604** |
| GRPO | GPT-5 | 52% | 0.432 | 0.486 |
| nanoGPT (loss) | Claude-4.5-Opus | ~96% (>90%) | 3.528 | **3.237** |
| nanoGPT | Claude-4.5-Sonnet | **90%** | 3.323 | 3.250 |
| nanoGPT | GPT-5 | 64% | 3.354 | 3.240 |

Executor fixed to GPT-5 (ideator varies; "ranging from 42% to 78%"):

| env | ideator | completion | average | best |
|---|---|---|---|---|
| GRPO | Claude-4.5-Sonnet | **42%** | 0.352 | 0.494 |
| GRPO | Gemini 3 | 62% | 0.451 | 0.522 |
| GRPO | Kimi-K2-Thinking | 54% | 0.429 | 0.492 |
| GRPO | Qwen3-235B-A22B | 46% | 0.417 | **0.502** |
| nanoGPT | Claude-4.5-Sonnet | **78%** | 3.299 | 3.240 |
| nanoGPT | Gemini 3 | 68% | 3.389 | 3.244 |
| nanoGPT | Kimi-K2-Thinking | 62% | 4.292 | 3.239 |
| nanoGPT | Qwen3-235B-A22B | 58% | 3.310 | **3.238** |

Baselines: GRPO 0.480; nanoGPT 3.255 (caption L3063–3064). "Gemini 3" appears only as a bar label; the exact variant is never named (**AMBIGUOUS**).

### Fig 4.6: max per epoch (p.61; vector-extracted, consistent with Tab 4.2 and the text)
nanoGPT, 1/loss (loss in parentheses):

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Opus | .3090 (3.236) | .3107 (3.219) | .3131 (3.194) | .3147 (3.178) | .3165 (3.160) | .3177 (3.148) | .3180 (3.145) | .3182 (3.143) | .3182 (3.143) | **.3184 (3.1407)** |
| GPT-5 | .3087 (3.239) | .3117 (3.208) | .3128 (3.197) | **.3155 (3.170)** | .3152 | .3135 | .3125 | .3139 | .3121 | .3136 |
| Sonnet | .3084 (3.243) | .3108 | .3109 | .3113 | .3117 (3.208) | .3116 | .3117 | .3117 | .3116 | .3116 |

GRPO, accuracy:

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Opus | .514 | .508 | .524 | .546 | .522 | .574 | .606 | .592 | **.616** | .592 |
| GPT-5 | .494 | .502 | .550 | .582 | .542 | .500 | .588 | .576 | .500 | **.600** |
| Sonnet | .604 | .668 | **.694** | .674 | .638 | .664 | .660 | .622 | .686 | .672 |

Text: Sonnet reaches 69.4% at epoch 2 (L3350–3351); Opus reaches min loss 3.1407 at epoch 9 (L3352–3353).

### Fig 4.7: best-of-N vs search, nanoGPT, GPT-5 (p.64; vector-extracted)
| epoch (budget) | 0 (80 ideas) | 1 (160) | 2 (240) |
|---|---|---|---|
| Best-of-N (N=80/160/240), 1/loss | 0.3089 | 0.3089 | 0.3091 |
| Search, 1/loss | 0.3087 | 0.3117 | 0.3128 |

### Table 4.2 (p.63, verified on the rendered page)
| env | model | HP % | HP avg | HP best | Algo % | Algo avg | Algo best |
|---|---|---|---|---|---|---|---|
| GRPO (acc↑) | GPT-5 | 5.0% | 45.0% | 50.2% | 95.0% | 44.5% | **60.0%** |
| GRPO | Claude-4.5-Sonnet | 41.1% | 48.4% | **69.4%** | 58.9% | 45.0% | 67.4% |
| GRPO | Claude-4.5-Opus | 3.7% | 44.4% | 50.4% | 96.3% | 46.5% | **61.6%** |
| nanoGPT (loss↓) | GPT-5 | 15.4% | 3.254 | 3.195 | 84.6% | 3.894 | **3.170** |
| nanoGPT | Claude-4.5-Sonnet | 31.3% | 3.251 | **3.208** | 68.7% | 3.679 | **3.208** |
| nanoGPT | Claude-4.5-Opus | 8.7% | 3.329 | 3.147 | 91.3% | 3.419 | **3.141** |

The pdftotext layout version (L3330–3346) scrambles the row labels. Use this table.

### Fig C.1: RL from execution reward (p.139; vector-extracted)
- GRPO env, average reward: 0.277 (ep0), 0.253 (ep1, min) → 0.360 (ep40); peak 0.367 (ep28). 41 points, epochs 0–40.
- GRPO env, max reward: fluctuates between 0.500 and 0.542 (ep0 0.532, ep40 0.542) with no trend.
- nanoGPT env, average reward (1/loss): range 0.2875–0.3057 (ep0 0.296, ep68 0.303). Epochs 0–68.
- nanoGPT env, max reward: fluctuates between 0.3090 and 0.3094 (loss about 3.232–3.236).
- **Text vs figure inconsistency (AMBIGUOUS)**:
  - L7157–7158: "average accuracy on the GRPO environment increases from 0.253 to 0.343 after 40 training epochs". The figure ends at about 0.360.
  - L7159–7161: "the average reward on the nanoGPT environment increases from 0.194 to 0.246 after 68 epochs … corresponding to a decrease in average validation loss from 5.150 to 4.066". The figure's y-axis is 0.2875–0.3057, so 0.194 and 0.246 are not on the plot.
  - Possibly the text averages include the 0 rewards of failures and the plot does not. The thesis does not say.

---

## (f) Implementation-relevant details the spec omits

1. **Diff format**: a standard unified diff (`---`/`+++`/`@@`). It can span several files, including the launch script (`run_job.sh`). In the GRPO env the launch script and its CLI hyperparameters are therefore **editable**. Paths are identical old/new with no `a/`/`b/` prefix, relative to a per-idea folder (L6474–6476, L7026–7028).
2. **Run storage layout hint**: `repo_variants_full_pipeline_bsz50_fixed2_epoch7/idea_43/…`, i.e. one folder per epoch/run and one subfolder per idea (`idea_<k>`).
3. **Codebase rendering probably carries line numbers.** Ideas cite exact lines: "after computing ratio on line 91" (L6040), "remove line 132" (L6206), "betas on line 402" (L6215), "Modify line 326", "replace lines 408–414", "line 527", "Before line 483", "After line 509" (L6285–6345). The rendering is not described (**AMBIGUOUS**). A line-numbered rendering would support this behaviour.
4. **GRPO baseline codebase** (the Stanford CS336 assignment-5 layout; dataset path `CS336_data/a5-alignment/MATH/`):
   - Files: `grpo.py` (`train_loop`, `evaluate_model`, argparse), `grpo_utils.py` (`compute_group_normalized_rewards`, `compute_grpo_clip_loss`, `grpo_microbatch_train_step`), `sample.py` (`load_prompt_template`, `get_model_and_sampling_params`, `load_dataset_with_prompt_template`, `sample_rollout`), `drgrpo_grader.py` (`r1_zero_reward_fn_train`), `evaluate.py` (`r1_zero_reward_fn_eval`, `evaluate_vllm`), `utils.py` (`tokenize_prompt_and_output`, `get_response_log_probs`), `prompts/r1_zero.prompt`, `run_job.sh`.
   - Baseline launch: `--learning_rate 1e-5 --grpo_steps 20 --group_size 8 --rollout_subset_size 128 --gradient_accumulation_steps 16 --batch_size 4 --cliprange 0.2 --loss_type grpo_clip`, wrapped in `timeout 2h uv run --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match python grpo.py`.
   - Argparse defaults: lr 1e-5, grpo_steps 200, group_size 8, rollout_subset_size 256, grad_accum 16, batch_size 4, cliprange 0.2, loss_type grpo_clip, train `../MATH/train.jsonl`, eval `../MATH/test.jsonl`, wandb project `grpo-math`.
   - Optimizer: `AdamW(lr, weight_decay=0.0, betas=(0.9, 0.95))`. Rollouts are sampled with vLLM batch_size=512.
   - `loss_type ∈ {grpo_clip, reinforce_with_baseline, …}`. Sonnet's winning finding was `reinforce_with_baseline` with no clipping (L3347–3351).
   - (L6721–6752, L6990–7060)
5. **nanoGPT baseline codebase** (inferred from idea diffs): a single llm.c-style GPT-2 training script.
   - `Hyperparameters` class with `warmup_iters = 256`, `weight_decay = 0.1`, `learning_rate = 0.0015`.
   - AdamW `betas=(0.9, 0.95)` (line 402). Tied embeddings `self.transformer.wte.weight = self.lm_head.weight` (line 132) and `self.lm_head.LLMC_SKIP_INIT = 1` (line 131).
   - `rmsnorm`, `Block.forward_with_cache`, `GPT.forward_with_cache` (the KV-cache path used by the token-by-token validator), `get_lr` (lines 408–414), grad clip (line 527).
   - **The validation call sits inside the editable script.** The winning ideas swap in EMA weights "before validation" and restore them "after validation" (L6265–6270, L6339–6345). Protection relies on frozen eval hyperparameters and the token-at-a-time inference, not on hiding the call site. A sandbox that forbids touching the validation call site would block the thesis's top nanoGPT idea.
6. **No runtime-error feedback loop**: only patch-application failures go back to the executor LLM (max 2 revisions). Runtime failures simply halt (L3019).
7. **The execution environment cannot install packages.** Failures often come from "external packages not supported in our execution environment" (L6012–6014; L3455–3458).
8. **Search runs are self-execution** (ideator = executor) for Opus, Sonnet and GPT-5 (L3313–3315). The best-of-N comparison uses GPT-5 on nanoGPT only.
9. **Fig 4.6 plots the per-epoch max**, not the cumulative best. Track both.
10. **Not specified anywhere**:
    - Sampling temperature, thinking budget, ideas per ideator call (RL: one idea per rollout)
    - Max context length for SubsampleToContext, and whether scores are shown in exploit/explore prompts
    - Judge model
    - Executor model during RL
    - RL learning rate, KL, LoRA, sampling settings
    - GPU type for the 25-min nanoGPT search runs (H100 is stated only for the final speedrun timing) and for GRPO runs
    - GRPO training-time budget value
11. **Hardware scale for RL**: 256 GPUs (GRPO env) or 1024 GPUs (nanoGPT env) per RL batch (L7130–7134).
12. **Completion rate uses "non-zero"**: "valid (non-zero) result" (L3072). The Opus nanoGPT bar is about 95.9%, which is not a multiple of 2%, so the effective N may be below 50 in some runs.
13. Table 4.3 (L3496–3543) gives three more GRPO idea examples per model with accuracies. Opus: 61.6, 59.2. Sonnet: 64.0, 45.2, 58.0. GPT-5: 58.2, 49.4.

---

## (g) Identifiers in scope

- Repos / URLs:
  - https://github.com/NoviScl/Automated-AI-Researcher (environments plus idea execution trajectories; fn1 L2938–2939)
  - https://github.com/stanford-cs336/assignment5-alignment-leaderboard (fn2 L3369)
  - https://github.com/KellerJordan/modded-nanogpt (fn3 L3370; bib L8228–8230)
  - https://download.pytorch.org/whl/cu128 (L7032)
- HF ids appearing verbatim: `Qwen/Qwen2.5-Math-1.5B` (code, L6494 and L6988).
- Models named (no HF id given):
  - Qwen3-30B-A3B (RL base; HF would be `Qwen/Qwen3-30B-A3B`)
  - Qwen3-235B-A22B
  - Kimi-K2-Thinking
  - Gemini 3 (variant unnamed)
  - GPT-5
  - Claude-4.5-Opus
  - Claude-4.5-Sonnet
- Datasets: FineWeb (Penedo et al. 2024, arXiv 2406.17557); MATH (Hendrycks et al. 2021c, NeurIPS; also arXiv 2103.03874). File paths: `../MATH/train.jsonl`, `../MATH/test.jsonl`, `/juice5b/scr5b/nlp/aihinton/CS336_data/a5-alignment/MATH/test.jsonl`.
- Services: Tinker API (Thinking Machines Lab 2025); wandb (project `grpo-math`); uv.
- Key references:
  - GRPO / DeepSeekMath, arXiv 2402.03300
  - Qwen2.5-Math tech report, arXiv 2409.12122
  - Qwen3 tech report, arXiv 2505.09388
  - Kimi K2, arXiv 2507.20534
  - AlphaEvolve, arXiv 2506.13131
  - One-example RLVR (Wang et al. 2025, NeurIPS)
  - Jointly Reinforcing Diversity and Quality (Li et al. 2025, arXiv 2509.02534)
  - Allen-Zhu 2025, Canon Layers
  - Si et al. 2025a, arXiv 2506.20803
  - Si et al. 2025b, ICLR 2025
  - Lehman et al. 2023 (ELM)
  - Koza 1994
  - DeepSeek-R1 2025
  - GPT-2 (Radford et al. 2018b)
- Source publication: "Towards Execution-Grounded Automated AI Research", Si*, Yang*, Choi, Candès, Yang, Hashimoto, arXiv 2026 (L812–813).
