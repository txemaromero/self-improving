"""SBP step 1 end to end: embed -> sharded top-k -> alpha threshold -> 13-shingle dedup (App. B.1.1).

Order of operations from the thesis (L4904-4910, L4938-4940): top-200 neighbours per document, keep pairs
with similarity > 0.75, then remove near-duplicates. Outputs in ``work_dir``::

    embeddings/                 unit-norm document embeddings (csia.sbp.pairing.embed)
    ann/                        plan, indexes, partial and aggregated top-k (csia.sbp.pairing.sharded)
    dedup/spm.model             SentencePiece model trained on a D_pretrain sample (unless one is given)
    pairs.jsonl                 D_ST: {"d1": int, "d2": int, "sim": float}
    analysis/bin_samples.jsonl  Fig. B.2 per-bin candidate samples (with texts), for an LLM judge
    stats.json                  counts, histograms, rule-based duplicate rate per bin, timings
    pairing.done.json           config hash; a rerun with the same config returns the stored result
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from csia.core.embed import Embedder, build_embedder
from csia.core.jobs import LocalRunner
from csia.core.repro import stable_hash
from csia.sbp.pairing.analysis import BinSampler, Histogram, histogram_edges, sample_edges, write_bin_samples
from csia.sbp.pairing.config import PairingConfig
from csia.sbp.pairing.dedup_shingles import NearDuplicateFilter, build_shingle_tokenizer
from csia.sbp.pairing.embed import EMBEDDINGS_DIR, CorpusTexts, embed_corpus
from csia.sbp.pairing.sharded import iter_topk, launch, load_plan, search_local
from csia.sbp.pairing.threshold import PairArrays, cap_per_d1, drop_symmetric, select_pairs, write_pairs

log = logging.getLogger(__name__)

PAIRS = "pairs.jsonl"
STATS = "stats.json"
DONE = "pairing.done.json"


@dataclass
class PairingResult:
    work_dir: Path
    pairs_path: Path
    stats_path: Path
    samples_path: Path | None
    stats: dict[str, Any]

    @property
    def n_pairs(self) -> int:
        return int(self.stats["n_pairs"])

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (paths as strings + headline counts), e.g. for a pipeline stage."""
        keys = ("n_docs", "n_candidates", "n_above_alpha", "n_removed_near_duplicates", "n_pairs", "alpha")
        return {
            "work_dir": str(self.work_dir),
            "pairs_path": str(self.pairs_path),
            "stats_path": str(self.stats_path),
            "samples_path": str(self.samples_path) if self.samples_path is not None else None,
            **{k: self.stats[k] for k in keys if k in self.stats},
        }


def _config_hash(corpus_dir: Path, cfg: PairingConfig) -> str:
    return stable_hash({"corpus": str(corpus_dir.resolve()), "cfg": cfg.model_dump(mode="json")})


def run_pairing(
    corpus_dir: str | Path, work_dir: str | Path, cfg: PairingConfig, *, embedder: Embedder | None = None
) -> PairingResult:
    """Build D_ST from the corpus in ``corpus_dir`` (``{"id", "text"}`` sharded JSONL, dense ids).

    ``embedder`` overrides ``cfg.embedder`` (tests, or a model already in memory). Every stage resumes from
    what is on disk; a finished run with the same config returns immediately.
    """
    corpus = Path(corpus_dir)
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    chash = _config_hash(corpus, cfg)
    done = wd / DONE
    samples_path = wd / "analysis" / "bin_samples.jsonl"
    if done.exists() and json.loads(done.read_text(encoding="utf-8")).get("config_hash") == chash:
        stored: dict[str, Any] = json.loads((wd / STATS).read_text(encoding="utf-8"))
        log.info("pairing already done in %s (%d pairs)", wd, stored["n_pairs"])
        return PairingResult(
            wd, wd / PAIRS, wd / STATS, samples_path if samples_path.exists() else None, stored
        )

    timings: dict[str, float] = {}
    t = time.perf_counter()
    emb = embedder or build_embedder(cfg.embedder)
    manifest = embed_corpus(corpus, wd / EMBEDDINGS_DIR, emb, cfg.embedding)
    timings["embed_s"] = time.perf_counter() - t

    t = time.perf_counter()
    if cfg.ann.execution == "local_jobs":
        launch(wd, cfg.ann, LocalRunner(wd / "ann" / "logs", max_parallel=cfg.ann.max_parallel))
    else:
        search_local(wd, cfg.ann)
    plan = load_plan(wd)
    timings["search_s"] = time.perf_counter() - t

    t = time.perf_counter()
    need_texts = cfg.dedup.enabled or (cfg.analysis.include_text and cfg.analysis.samples_per_bin > 0)
    texts = CorpusTexts(corpus) if need_texts else None
    dedup: NearDuplicateFilter | None = None
    tokenizer_name = None
    if cfg.dedup.enabled:
        assert texts is not None
        tok = build_shingle_tokenizer(cfg.dedup, corpus_dir=corpus, work_dir=wd)
        tokenizer_name = tok.name
        dedup = NearDuplicateFilter(tok, texts, k=cfg.dedup.shingle_k, cache_size=cfg.dedup.cache_size)
    timings["dedup_setup_s"] = time.perf_counter() - t

    a = cfg.analysis
    hist_candidates = Histogram(histogram_edges(a.hist_min, a.hist_max, a.hist_bins))
    hist_above = Histogram(histogram_edges(a.hist_min, a.hist_max, a.hist_bins))
    bin_edges = sample_edges(a.sample_min, a.sample_max, a.sample_bin_width)
    above_by_bin = Histogram(bin_edges)
    removed_by_bin = Histogram(bin_edges)
    sampler = BinSampler(bin_edges, a.samples_per_bin, a.seed)
    n_candidates = n_above = n_removed = 0
    kept_parts: list[PairArrays] = []

    t = time.perf_counter()
    for key_start, ids, scores in iter_topk(wd, cfg.ann):
        valid = ids >= 0
        n_candidates += int(valid.sum())
        hist_candidates.add(scores[valid])
        rows, cols = np.nonzero(valid)
        sampler.add(rows + key_start, ids[rows, cols], scores[rows, cols])
        above = select_pairs(key_start, ids, scores, alpha=cfg.threshold.alpha)  # Eq. 3.2, strict ">"
        n_above += len(above)
        hist_above.add(above.sim)
        above_by_bin.add(above.sim)
        if dedup is not None and len(above):
            kept, removed = dedup.filter(above)
            n_removed += int(removed.sum())
            removed_by_bin.add(above.sim[removed])
        else:
            kept = above
        kept_parts.append(cap_per_d1(kept, cfg.threshold.max_pairs_per_d1))
    pairs = PairArrays.concat(kept_parts)
    n_after_cap = len(pairs)
    n_capped = n_above - n_removed - n_after_cap
    if cfg.threshold.drop_symmetric:
        pairs = drop_symmetric(pairs)
    n_symmetric = n_after_cap - len(pairs)
    write_pairs(wd / PAIRS, pairs)
    timings["select_s"] = time.perf_counter() - t

    hist_pairs = Histogram(histogram_edges(a.hist_min, a.hist_max, a.hist_bins))
    hist_pairs.add(pairs.sim)
    write_bin_samples(samples_path, sampler, a, texts)
    if texts is not None:
        texts.close()

    n_d1 = int(np.unique(pairs.d1).size) if len(pairs) else 0
    dup_rate = [
        {"bin_lo": lo, "bin_hi": hi, "n_above_alpha": n, "n_removed": r, "rate": r / n if n else None}
        for lo, hi, n, r in zip(
            bin_edges[:-1], bin_edges[1:], above_by_bin.counts, removed_by_bin.counts, strict=True
        )
    ]
    index_meta = json.loads((wd / "ann" / "index" / "v00000" / "meta.json").read_text(encoding="utf-8"))
    stats: dict[str, Any] = {
        "n_docs": manifest.n_docs,
        "embedder": manifest.embedder,
        "dim": manifest.dim,
        "ann": {
            "backend": cfg.ann.backend,
            "factory_v0": index_meta.get("factory"),
            "top_k": cfg.ann.top_k,
            "key_shards": plan.n_key_shards,
            "value_shards": plan.n_value_shards,
            "exclude_self": cfg.ann.exclude_self,
        },
        "alpha": cfg.threshold.alpha,
        "n_candidates": n_candidates,
        "n_above_alpha": n_above,
        "n_removed_near_duplicates": n_removed,
        "n_removed_cap": n_capped,
        "n_removed_symmetric": n_symmetric,
        "n_pairs": len(pairs),
        "n_d1_with_pairs": n_d1,
        "pairs_per_d1": len(pairs) / n_d1 if n_d1 else 0.0,
        "dedup": {
            "enabled": cfg.dedup.enabled,
            "tokenizer": tokenizer_name,
            "shingle_k": cfg.dedup.shingle_k,
        },
        "candidate_similarity_histogram": hist_candidates.to_json(),
        "above_alpha_similarity_histogram": hist_above.to_json(),
        "pair_similarity_histogram": hist_pairs.to_json(),
        "near_duplicate_rate_by_bin": dup_rate,
        "bin_samples": sampler.bin_counts(),
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
    }
    (wd / STATS).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    done.write_text(json.dumps({"config_hash": chash}), encoding="utf-8")
    log.info(
        "pairing: %d candidates, %d > alpha=%.2f, %d near-duplicates removed, %d pairs",
        n_candidates,
        n_above,
        cfg.threshold.alpha,
        n_removed,
        len(pairs),
    )
    return PairingResult(wd, wd / PAIRS, wd / STATS, samples_path, stats)
