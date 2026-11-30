"""Held-out perplexity of a causal LM (§3.4.1; DECISIONS D-SBP-7).

"We evaluate held-out test perplexity (exponential of negative log-probability) on 1) OpenWebText2 from
EleutherAI [...]; 2) Narrative understanding with LAMBADA [...] and 3) [...] MMLU" (memoria.txt L2286-2289).

The thesis does not say how the perplexity is normalised or aggregated, nor how long documents are chunked
(D-SBP-7; Table 3.2's OpenWebText2 perplexity 5.74 is not exp of Fig. 3.3's ~2.45 test loss). Choices here,
all reported in :attr:`PerplexityResult.normalisation`:

* **headline = per-token perplexity, corpus-level**: ``exp(sum of token NLLs / number of scored tokens)``
  over all documents, with the model's own tokenizer (D-SBP-7). Also reported: the mean of per-document
  perplexities, bits per byte (``sum NLL / ln 2 / UTF-8 bytes``), byte perplexity and word perplexity
  (whitespace words, as lm-evaluation-harness), so that numbers from different tokenizers can be compared;
* a BOS token (``<|endoftext|>`` for the local BPE) is prepended so that every token of the text is scored
  (``add_bos``); without one the first token has no prediction and is not counted. No EOS is appended by
  default (``append_eos``);
* documents longer than the context use a **sliding window**: the first window scores tokens 1..W-1,
  then every window advances by ``stride`` tokens and scores only the tokens not scored yet, conditioning
  on the preceding ``W - stride`` or more tokens. Every token is scored exactly once. The default stride
  is ``W // 2`` (more context per token than disjoint windows, at about twice the compute for long
  documents); ``stride = W - 1`` gives disjoint windows with one token of overlap, like lm-eval's rolling
  log-likelihood. SBP's documents are at most 4,096 tokens (§3.4.1, L2264-2267), the pretraining context,
  so with W = 4,096 nearly every document is a single window.

:func:`continuation_logprobs` scores a continuation given a context (LAMBADA's last word, multiple-choice
answers), tokenizing as lm-evaluation-harness does (``context + continuation`` encoded together, the
continuation being the tokens after the context's encoding).
"""

from __future__ import annotations

import gzip
import importlib
import io
import json
import logging
import math
import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field

from csia.core.config.schema import StrictModel

log = logging.getLogger(__name__)

#: OpenWebText2: the thesis cites "OpenWebText2 from EleutherAI" without an id (L2287). Pipeline and data
#: release: github.com/EleutherAI/openwebtext2 (MIT; data as .jsonl.zst with a "text" field). The same
#: corpus is the ``pile_openwebtext2`` task of lm-evaluation-harness (dataset ``EleutherAI/pile``).
OPENWEBTEXT2_GITHUB = "EleutherAI/openwebtext2"
OPENWEBTEXT2_LM_EVAL_TASK = "pile_openwebtext2"
#: LAMBADA: Paperno et al. 2016 (L2288). lm-evaluation-harness task ``lambada_openai``, HF dataset
#: ``EleutherAI/lambada_openai`` (config ``default``, split ``test``) — DECISIONS §4.3.
LAMBADA_LM_EVAL_TASK = "lambada_openai"
LAMBADA_HF_ID = "EleutherAI/lambada_openai"


class PerplexityConfig(StrictModel):
    max_length: int | None = Field(default=None, gt=1)  # None: the model's context length
    stride: int | None = Field(default=None, gt=0)  # None: max_length // 2; must be < max_length
    batch_size: int = Field(default=8, gt=0)
    add_bos: bool = True
    append_eos: bool = False
    device: str = "cpu"


@dataclass(frozen=True)
class DocScore:
    nll: float  # nats, summed over scored tokens
    n_tokens: int  # scored tokens
    n_bytes: int
    n_words: int

    @property
    def perplexity(self) -> float:
        return math.exp(self.nll / self.n_tokens) if self.n_tokens else float("nan")


@dataclass
class PerplexityResult:
    token_perplexity: float  # headline (D-SBP-7)
    nll_per_token: float  # nats
    bits_per_token: float
    doc_mean_token_perplexity: float
    bits_per_byte: float
    byte_perplexity: float
    word_perplexity: float
    n_docs: int
    n_tokens: int
    n_bytes: int
    n_words: int
    normalisation: dict[str, Any]
    per_doc: list[DocScore] = field(default_factory=list, repr=False)

    def to_dict(self, *, include_docs: bool = False) -> dict[str, Any]:
        out = asdict(self)
        if not include_docs:
            out.pop("per_doc")
        return out


# --------------------------------------------------------------------------- model helpers
def model_context_length(model: Any) -> int:
    cfg = model.config
    for name in ("n_positions", "max_position_embeddings"):
        value = getattr(cfg, name, None)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError("cannot infer the model's context length; set max_length")


def _bos_id(tokenizer: Any) -> int | None:
    bos = getattr(tokenizer, "bos_token_id", None)
    return bos if bos is not None else getattr(tokenizer, "eos_token_id", None)


def _pad_id(tokenizer: Any) -> int:
    for name in ("pad_token_id", "eos_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            return int(value)
    return 0


def encode(tokenizer: Any, text: str) -> list[int]:
    ids: list[int] = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids


def plan_windows(n_ids: int, max_length: int, stride: int) -> list[tuple[int, int, int]]:
    """Sliding windows over a sequence of ``n_ids`` token ids as ``(start, end, first_target)``.

    The model reads ``ids[start:end]`` and the window scores targets ``first_target .. end-1`` (target t
    is predicted from the logits at position ``t - 1``). Targets 1..n_ids-1 are each scored exactly once.
    """
    if not 1 <= stride < max_length:
        raise ValueError(f"stride must be in [1, max_length - 1], got {stride} for max_length {max_length}")
    if n_ids < 2:
        return []
    end = min(max_length, n_ids)
    windows = [(0, end, 1)]
    while end < n_ids:
        new_end = min(end + stride, n_ids)
        windows.append((max(0, new_end - max_length), new_end, end))
        end = new_end
    return windows


@dataclass(frozen=True)
class _Window:
    doc: int
    ids: list[int]
    first_target: int  # relative to ids


@torch.no_grad()
def _score_windows(
    model: Any, windows: Sequence[_Window], *, batch_size: int, pad_id: int, device: str
) -> tuple[list[float], list[int], list[bool]]:
    """Per window: summed NLL (nats) of its targets, number of targets, and whether every target is the
    model's argmax (greedy match)."""
    nll = [0.0] * len(windows)
    count = [0] * len(windows)
    greedy = [True] * len(windows)
    order = sorted(range(len(windows)), key=lambda i: len(windows[i].ids))
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        for start in range(0, len(order), batch_size):
            batch = [windows[i] for i in order[start : start + batch_size]]
            width = max(len(w.ids) for w in batch)
            input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            attention = torch.zeros((len(batch), width), dtype=torch.long)
            labels = torch.full((len(batch), width), -100, dtype=torch.long)
            for row, w in enumerate(batch):
                ids = torch.tensor(w.ids, dtype=torch.long)
                input_ids[row, : len(w.ids)] = ids
                attention[row, : len(w.ids)] = 1
                labels[row, w.first_target : len(w.ids)] = ids[w.first_target :]
            logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits
            logits = logits[:, :-1].float()
            targets = labels[:, 1:].to(logits.device)
            token_nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none", ignore_index=-100
            ).view(targets.shape)
            mask = targets != -100
            match = (logits.argmax(-1) == targets) | ~mask
            for row in range(len(batch)):
                i = order[start + row]
                nll[i] = float(token_nll[row][mask[row]].sum())
                count[i] = int(mask[row].sum())
                greedy[i] = bool(match[row].all())
    finally:
        if was_training:
            model.train()
    return nll, count, greedy


def _words(text: str) -> int:
    return len(re.split(r"\s+", text.strip())) if text.strip() else 0


# --------------------------------------------------------------------------- perplexity
def evaluate_perplexity(
    model: Any, tokenizer: Any, texts: Sequence[str], cfg: PerplexityConfig | None = None
) -> PerplexityResult:
    """Corpus-level per-token perplexity of ``texts`` (plus per-byte and per-word normalisations)."""
    cfg = cfg or PerplexityConfig()
    max_length = cfg.max_length or model_context_length(model)
    stride = cfg.stride or max(1, max_length // 2)
    bos = _bos_id(tokenizer) if cfg.add_bos else None
    if cfg.add_bos and bos is None:
        log.warning("tokenizer has no BOS/EOS token: the first token of each text is not scored")
    eos = getattr(tokenizer, "eos_token_id", None) if cfg.append_eos else None
    windows: list[_Window] = []
    for d, text in enumerate(texts):
        ids = (
            ([bos] if bos is not None else []) + encode(tokenizer, text) + ([eos] if eos is not None else [])
        )
        for s, e, first in plan_windows(len(ids), max_length, stride):
            windows.append(_Window(d, ids[s:e], first - s))
    nll, count, _ = _score_windows(
        model, windows, batch_size=cfg.batch_size, pad_id=_pad_id(tokenizer), device=cfg.device
    )
    doc_nll = [0.0] * len(texts)
    doc_count = [0] * len(texts)
    for w, x, c in zip(windows, nll, count, strict=True):
        doc_nll[w.doc] += x
        doc_count[w.doc] += c
    per_doc = [
        DocScore(x, c, len(t.encode("utf-8")), _words(t))
        for x, c, t in zip(doc_nll, doc_count, texts, strict=True)
    ]
    total_nll = sum(doc_nll)
    n_tokens = sum(doc_count)
    n_bytes = sum(d.n_bytes for d in per_doc)
    n_words = sum(d.n_words for d in per_doc)
    if n_tokens == 0:
        raise ValueError("no token was scored (empty texts?)")
    bpb = total_nll / math.log(2) / n_bytes if n_bytes else float("nan")
    scored = [d.perplexity for d in per_doc if d.n_tokens]
    return PerplexityResult(
        token_perplexity=math.exp(total_nll / n_tokens),
        nll_per_token=total_nll / n_tokens,
        bits_per_token=total_nll / n_tokens / math.log(2),
        doc_mean_token_perplexity=sum(scored) / len(scored),
        bits_per_byte=bpb,
        byte_perplexity=2.0**bpb if n_bytes else float("nan"),
        word_perplexity=math.exp(total_nll / n_words) if n_words else float("nan"),
        n_docs=len(texts),
        n_tokens=n_tokens,
        n_bytes=n_bytes,
        n_words=n_words,
        normalisation={
            "headline": "token_perplexity = exp(sum NLL / scored tokens), corpus-level (DECISIONS D-SBP-7)",
            "tokenizer": type(tokenizer).__name__,
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "add_bos": bos is not None,
            "append_eos": eos is not None,
            "max_length": max_length,
            "stride": stride,
            "bits_per_byte": "sum NLL / ln 2 / UTF-8 bytes of the texts",
            "word_perplexity": "exp(sum NLL / whitespace-separated words)",
        },
        per_doc=per_doc,
    )


# --------------------------------------------------------------------------- continuations
@dataclass(frozen=True)
class ContinuationScore:
    logprob: float  # natural log, summed over the continuation's tokens
    n_tokens: int
    greedy: bool  # every continuation token is the model's argmax


def encode_pair(tokenizer: Any, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm-evaluation-harness ``_encode_pair``: trailing spaces of the context move to the continuation,
    ``context + continuation`` is encoded as a whole and the continuation is what follows the context's
    own encoding."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = encode(tokenizer, context + continuation)
    ctx = encode(tokenizer, context)
    return ctx, whole[len(ctx) :]


def continuation_logprobs(
    model: Any,
    tokenizer: Any,
    requests: Sequence[tuple[str, str]],
    *,
    add_bos: bool = True,
    max_length: int | None = None,
    batch_size: int = 8,
    device: str = "cpu",
) -> list[ContinuationScore]:
    """log p(continuation | context) for each ``(context, continuation)``; contexts that do not fit are
    truncated on the left."""
    max_length = max_length or model_context_length(model)
    bos = _bos_id(tokenizer) if add_bos else None
    windows: list[_Window] = []
    for i, (context, continuation) in enumerate(requests):
        ctx, cont = encode_pair(tokenizer, context, continuation)
        if not cont:
            raise ValueError(f"empty continuation for request {i}")
        ids = ([bos] if bos is not None else []) + ctx + cont
        if len(cont) >= max_length:
            raise ValueError(f"continuation of request {i} does not fit in {max_length} tokens")
        if len(ids) > max_length:
            ids = ids[-max_length:]
        if len(ids) == len(cont):
            raise ValueError(f"request {i} has no context token to condition on (set add_bos)")
        windows.append(_Window(i, ids, len(ids) - len(cont)))
    nll, count, greedy = _score_windows(
        model, windows, batch_size=batch_size, pad_id=_pad_id(tokenizer), device=device
    )
    return [ContinuationScore(-x, c, g) for x, c, g in zip(nll, count, greedy, strict=True)]


# --------------------------------------------------------------------------- LAMBADA
def lambada_split(text: str) -> tuple[str, str]:
    """lm-eval ``lambada_openai``: context = all words but the last, target = " " + last word."""
    words = text.split(" ")
    return " ".join(words[:-1]), " " + words[-1]


@dataclass(frozen=True)
class LambadaResult:
    perplexity: float
    accuracy: float
    n: int
    mode: str
    full_text: PerplexityResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "perplexity": self.perplexity,
            "accuracy": self.accuracy,
            "n": self.n,
            "mode": self.mode,
            "full_text": None if self.full_text is None else self.full_text.to_dict(),
        }


def evaluate_lambada(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    cfg: PerplexityConfig | None = None,
    *,
    mode: Literal["target_word", "full_text", "both"] = "target_word",
) -> LambadaResult:
    """LAMBADA perplexity (§3.4.1). The thesis does not say whether it is the perplexity of the passage or
    of the target word; default ``target_word`` = lm-eval ``lambada_openai``: ``exp(-mean_i log p(last
    word_i | passage_i))`` (per-example, not per-token) and last-word greedy accuracy. ``full_text`` is the
    per-token perplexity of the whole passages (:func:`evaluate_perplexity`)."""
    cfg = cfg or PerplexityConfig()
    full = evaluate_perplexity(model, tokenizer, texts, cfg) if mode in ("full_text", "both") else None
    if mode == "full_text":
        assert full is not None
        return LambadaResult(full.token_perplexity, float("nan"), len(texts), mode, full)
    scores = continuation_logprobs(
        model,
        tokenizer,
        [lambada_split(t) for t in texts],
        add_bos=cfg.add_bos,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        device=cfg.device,
    )
    mean_ll = sum(s.logprob for s in scores) / len(scores)
    acc = sum(s.greedy for s in scores) / len(scores)
    return LambadaResult(math.exp(-mean_ll), acc, len(texts), mode, full)


# --------------------------------------------------------------------------- loaders
def _iter_lines(path: Path) -> Iterator[str]:
    name = path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from fh
    elif name.endswith(".zst"):
        try:  # optional dependency (the official OpenWebText2 release is .jsonl.zst)
            zstandard: Any = importlib.import_module("zstandard")
        except ImportError as exc:  # pragma: no cover
            raise ImportError("reading .zst files needs the 'zstandard' package") from exc
        with path.open("rb") as raw:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
            yield from reader
    else:
        with path.open(encoding="utf-8") as fh:
            yield from fh


def load_text_documents(
    path: str | Path,
    *,
    text_field: str = "text",
    max_docs: int | None = None,
    seed: int = 0,
) -> list[str]:
    """Documents from a local file or directory: ``.jsonl``/``.jsonl.gz``/``.jsonl.zst`` (one JSON
    object per line, ``text_field``), ``.json`` (a list of objects or strings) or ``.txt`` (one document
    per non-empty line). A directory is read file by file in sorted order. With ``max_docs``, a uniform
    sample (seeded) is returned in file order."""
    p = Path(path)
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    docs: list[str] = []
    for f in files:
        name = f.name.lower()
        if name.endswith(".json"):
            data = json.loads(f.read_text(encoding="utf-8"))
            docs += [d if isinstance(d, str) else str(d[text_field]) for d in data]
        elif ".jsonl" in name:
            docs += [str(json.loads(line)[text_field]) for line in _iter_lines(f) if line.strip()]
        elif name.endswith((".txt", ".txt.gz")):
            docs += [line.rstrip("\n") for line in _iter_lines(f) if line.strip()]
    if max_docs is not None and max_docs < len(docs):
        keep = sorted(random.Random(seed).sample(range(len(docs)), max_docs))
        docs = [docs[i] for i in keep]
    return docs


def load_openwebtext2(path: str | Path, *, max_docs: int | None = None, seed: int = 0) -> list[str]:
    """A local copy of OpenWebText2 (``github.com/EleutherAI/openwebtext2``; field ``text``). The thesis
    does not define the held-out split; use documents not seen in training."""
    return load_text_documents(path, text_field="text", max_docs=max_docs, seed=seed)


def load_lambada(path: str | Path, *, max_docs: int | None = None, seed: int = 0) -> list[str]:
    """A local copy of LAMBADA (``EleutherAI/lambada_openai`` test split as JSONL with ``text``, or the
    original one-passage-per-line text file)."""
    return load_text_documents(path, text_field="text", max_docs=max_docs, seed=seed)


def synthetic_texts(n: int, seed: int, *, sentences_per_doc: int = 6) -> list[str]:
    """Small grammar-generated documents for ``smoke`` runs and tests (no download)."""
    from csia.core.demo import TinyCorpusConfig, synthetic_corpus

    return synthetic_corpus(TinyCorpusConfig(n_docs=n, sentences_per_doc=sentences_per_doc), seed=seed)
