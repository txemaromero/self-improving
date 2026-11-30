"""Configuration of SBP step 1, nearest-neighbour pairing (§3.3.2; App. B.1.1, memoria.txt L4890-4940).

Defaults are the thesis values wherever the thesis gives one; every other default is marked as our own
choice. ``smoke`` configs override the shard counts and the index (1,024 key shards make no sense for a
few hundred documents; :func:`csia.sbp.pairing.sharded.plan` also clamps them to the corpus size).
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.embed import EmbedderConfig


class EmbeddingConfig(StrictModel):
    """How embeddings are stored on disk (``embeddings/part-*.npy``)."""

    chunk_size: int = Field(default=100_000, gt=0)  # documents per part file (own choice)
    # §3.3.2 (L2205) speaks of "a quantized vector"; float16 halves the store, float32 keeps search exact.
    dtype: Literal["float32", "float16"] = "float32"


class AnnConfig(StrictModel):
    """Sharded top-k search of Fig. B.1 (App. B.1.1, L4894-4902)."""

    # App. B.1.1 (L4894): ScaNN; FAISS is the default here (DECISIONS D-SBP-10; ScaNN is Linux-only).
    backend: Literal["faiss", "scann"] = "faiss"
    # "ivf" is the thesis search tree with sqrt(N) leaves (L4897-4898); "flat" is exact; "hnsw" is FAISS-only.
    index: Literal["flat", "ivf", "hnsw"] = "ivf"
    # App. B.1.1 (L4894-4895): "ScaNN ... with 8-bit quantization" -> sq8 (int8 scalar quantisation).
    quantization: Literal["none", "sq8", "pq"] = "sq8"
    nlist: int | None = Field(default=None, gt=0)  # None: ceil(sqrt(N)) leaves per value shard (L4897-4898)
    nprobe: int | None = Field(default=None, gt=0)  # None: ceil(sqrt(nlist)) leaves searched (own choice)
    train_sample_size: int = Field(default=100_000, gt=0)  # vectors used to train the tree (own choice)
    pq_m: int = Field(default=64, gt=0)  # PQ sub-quantisers (faiss only; must divide the dimension)
    pq_nbits: int = Field(default=8, ge=1, le=16)
    hnsw_m: int = Field(default=32, gt=1)
    hnsw_ef_search: int = Field(default=128, gt=0)
    top_k: int = Field(default=200, gt=0)  # App. B.1.1 (L4901-4902) and Fig. B.1: "top 200 neighbors"
    key_shards: int = Field(default=1024, gt=0)  # Fig. B.1: keys "Split into 1024 shards"
    value_shards: int = Field(default=32, gt=0)  # Fig. B.1: values "Split into 32 shards"
    # Not in the thesis (verification/sbp.md §c): a document is never its own neighbour.
    exclude_self: bool = True
    search_batch_size: int = Field(default=8192, gt=0)  # queries per search call (memory bound)
    threads: int | None = Field(default=None, gt=0)  # OpenMP threads for faiss; None: library default
    seed: int = 0  # training-sample selection
    # How run_pairing executes the shard jobs: in this process, or one subprocess per job (csia.core.jobs).
    execution: Literal["inprocess", "local_jobs"] = "inprocess"
    max_parallel: int = Field(default=1, gt=0)  # local_jobs only

    def leaves(self, n: int) -> int:
        """Number of tree leaves for a value shard of ``n`` vectors: sqrt(N) (App. B.1.1, L4897-4898)."""
        nlist = self.nlist if self.nlist is not None else math.ceil(math.sqrt(n))
        return max(1, min(nlist, n))

    def probes(self, nlist: int) -> int:
        """Leaves visited per query. The thesis does not give it; default ceil(sqrt(nlist))."""
        nprobe = self.nprobe if self.nprobe is not None else math.ceil(math.sqrt(nlist))
        return max(1, min(nprobe, nlist))

    def result_fields(self) -> dict[str, object]:
        """Fields that determine the search result (execution knobs excluded); hashed into the plan."""
        return self.model_dump(exclude={"search_batch_size", "threads", "execution", "max_parallel"})


class ThresholdConfig(StrictModel):
    # Eq. 3.2 (L2208-2210) uses a strict ">" and App. B.1.1 (L4904-4905) "exceeds 0.75", at all scales.
    alpha: float = 0.75
    max_pairs_per_d1: int | None = Field(
        default=None, gt=0
    )  # not in the thesis (no cap); applied after dedup
    # Not in the thesis: keep only the first of (a, b) / (b, a). Both directions are distinct training
    # examples of p(d2|d1) (Eq. 3.3), so the default keeps them.
    drop_symmetric: bool = False


class DedupConfig(StrictModel):
    """Rule-based near-duplicate removal (App. B.1.1, L4909-4910 and L4938-4940)."""

    enabled: bool = True
    shingle_k: int = Field(default=13, gt=0)  # "13-token sliding windows within d1" (L4939)
    # L4938: "tokenizes using SentencePiece"; "words" (csia.core.text.word_tokenize) only when asked for.
    tokenizer: Literal["sentencepiece", "words"] = "sentencepiece"
    # The thesis does not name the SentencePiece model (verification/sbp.md §7.5). Give a path to reuse one;
    # otherwise one is trained on a sample of D_pretrain (own choice, below).
    sentencepiece_model: str | None = None
    sp_model_type: Literal["unigram", "bpe"] = "unigram"
    sp_vocab_size: int = Field(default=32_000, gt=0)  # upper bound; small corpora get fewer pieces
    sp_sample_docs: int = Field(default=100_000, gt=0)
    sp_character_coverage: float = Field(default=0.9995, gt=0.0, le=1.0)  # SentencePiece default
    sp_num_threads: int = Field(default=4, gt=0)
    seed: int = 0  # document sample for SentencePiece training
    cache_size: int = Field(default=100_000, ge=0)  # token sequences kept in memory


class AnalysisConfig(StrictModel):
    """Fig. B.2 support (L4905-4908, caption L4964-4967); no LLM calls here."""

    hist_min: float = 0.0
    hist_max: float = 1.0
    hist_bins: int = Field(default=40, gt=0)
    # Fig. B.2(b, c): "1K pairs around a specific similarity score", x axis 0.3-1.0.
    sample_min: float = 0.3
    sample_max: float = 1.0
    sample_bin_width: float = Field(default=0.05, gt=0.0)
    samples_per_bin: int = Field(default=1000, ge=0)
    include_text: bool = True  # attach d1/d2 texts to the samples, for the LLM judge
    max_chars: int | None = Field(default=None, gt=0)
    seed: int = 0


class PairingConfig(StrictModel):
    # App. B.1.1 (L4893-4894): Qwen3-Embedding-0.6B (the core default; the thesis ran it with vLLM, §3.7.1).
    # smoke configs set kind=hash.
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    ann: AnnConfig = Field(default_factory=AnnConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
