"""Document embedders shared by every module (docs/ARCHITECTURE.md §3).

SBP embeds each document of D_pretrain as a 1,024-dimensional vector with Qwen3-Embedding-0.6B (App. B.1.1,
memoria.txt L4893-4894), normalised to the unit sphere, and compares documents by inner product (§3.3.2,
L2204-2207). The thesis computed those embeddings with vLLM (§3.7.1, L2763-2764).

* :class:`HashEmbedder`: deterministic hashing-trick bag of words, for ``smoke`` runs and tests (no model).
* :class:`TransformersEmbedder`: a local or hub decoder-only encoder with last-token or mean pooling. For
  Qwen3-Embedding it follows the official recipe: append ``[EOS]``, left padding, take the last-layer state
  at the final position, L2-normalise (Qwen3 Embedding paper, arXiv:2506.05176 §2 "Embedding Models";
  ``github.com/QwenLM/Qwen3-Embedding`` README "Transformers Usage", ``last_token_pool``).
* :class:`VLLMEmbedder`: vLLM ``task="embed"`` (README "vLLM Usage"). Optional (Linux + CUDA), imported
  lazily and not exercised on the CPU-only development machine.

Every embedder returns float32 rows of unit L2 norm (a row of zeros only for an input with no features,
e.g. an empty string under :class:`HashEmbedder`).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import Field

from csia.core.config.schema import StrictModel

FloatArray = npt.NDArray[np.float32]

# App. B.1.1 (L4893-4894): "1,024-dimensional vectors using Qwen3-Embedding-0.6B". The hub id is not in the
# thesis; Qwen/Qwen3-Embedding-0.6B is the id used by the official README (verification/sbp.md §g).
QWEN3_EMBEDDING_0_6B = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_EMBEDDING_DIM = 1024  # App. B.1.1, L4893-4894

PoolingKind = Literal["last_token", "mean"]
TorchDType = Literal["float32", "bfloat16", "float16"]


@runtime_checkable
class Embedder(Protocol):
    """Maps texts to an ``(n, dim)`` float32 matrix whose rows have unit L2 norm."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> FloatArray: ...


def l2_normalize(x: npt.ArrayLike, eps: float = 1e-12) -> FloatArray:
    """Row-wise L2 normalisation to float32; all-zero rows stay zero."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {a.shape}")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    out: FloatArray = (a / np.maximum(norms, np.float32(eps))).astype(np.float32, copy=False)
    return out


def detailed_instruct(instruction: str, text: str) -> str:
    """Query format of the official README (``get_detailed_instruct``): ``Instruct: …\\nQuery:…``."""
    return f"Instruct: {instruction}\nQuery:{text}"


# --------------------------------------------------------------------------- hashing (smoke/tests)
_WORD = re.compile(r"\w+", re.UNICODE)


class HashEmbedder:
    """Hashing-trick bag of words with sublinear term frequency ``1 + log(tf)`` and random signs.

    Deterministic across processes (blake2b, never Python's salted ``hash``). Documents that share
    vocabulary get a high inner product, which is all ``smoke`` pairing needs; it is not a semantic model.
    """

    def __init__(self, dim: int = 256, seed: int = 0) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self.seed = seed
        self._buckets: dict[str, tuple[int, float]] = {}

    @property
    def name(self) -> str:
        return f"hash-bow:d{self._dim}:s{self.seed}"

    @property
    def dim(self) -> int:
        return self._dim

    def _bucket(self, token: str) -> tuple[int, float]:
        hit = self._buckets.get(token)
        if hit is None:
            digest = hashlib.blake2b(f"{self.seed}\x1f{token}".encode(), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            hit = (h % self._dim, 1.0 if (h >> 63) & 1 else -1.0)
            if len(self._buckets) < 1_000_000:
                self._buckets[token] = hit
        return hit

    def embed(self, texts: Sequence[str]) -> FloatArray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token, tf in Counter(_WORD.findall(text.lower())).items():
                col, sign = self._bucket(token)
                out[row, col] += sign * (1.0 + math.log(tf))
        return l2_normalize(out)


# --------------------------------------------------------------------------- transformers
_TORCH_DTYPES = ("float32", "bfloat16", "float16")


class TransformersEmbedder:
    """Pooled last-layer states of a ``transformers`` model (``AutoModel``), L2-normalised.

    ``pooling="last_token"`` reproduces Qwen3-Embedding: the input ends with ``[EOS]`` and the embedding is
    the last-layer hidden state at that token (arXiv:2506.05176 §2); the tokenizer pads on the left and the
    state is read at the final position, falling back to the last attended position under right padding
    (README ``last_token_pool``). ``append_eos=None`` appends the EOS id only when the tokenizer does not
    already end its encodings with it; whether the hub tokenizer does so could not be checked from this
    machine (huggingface.co is unreachable, DECISIONS D-ENV-2), hence the detection.

    ``instruction`` prefixes every text in the README query format. The README and the paper leave
    documents without instruction, and SBP compares documents with documents, so the default is ``None``.
    ``output_dim`` keeps the first dimensions before normalising (Matryoshka support in the README table);
    ``None`` keeps the model width (1,024 for Qwen3-Embedding-0.6B, App. B.1.1).
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        pooling: PoolingKind = "last_token",
        max_length: int = 8192,
        batch_size: int = 16,
        device: str = "cpu",
        dtype: TorchDType = "float32",
        instruction: str | None = None,
        append_eos: bool | None = None,
        output_dim: int | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if pooling not in ("last_token", "mean"):
            raise ValueError(f"unknown pooling {pooling!r} (last_token | mean)")
        if dtype not in _TORCH_DTYPES:
            raise ValueError(f"unknown dtype {dtype!r}")
        if max_length < 2 or batch_size < 1:
            raise ValueError("max_length must be >= 2 and batch_size >= 1")
        self.model_name_or_path = model_name_or_path
        self.pooling: PoolingKind = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device
        self.instruction = instruction
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            model_name_or_path, padding_side="left", trust_remote_code=trust_remote_code
        )
        self._tokenizer.padding_side = (
            "left"  # README: AutoTokenizer.from_pretrained(..., padding_side='left')
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
        self._model: Any = AutoModel.from_pretrained(
            model_name_or_path, dtype=torch_dtype, trust_remote_code=trust_remote_code
        )
        self._model.to(device)
        self._model.eval()
        hidden = int(self._model.config.hidden_size)
        if output_dim is not None and not 0 < output_dim <= hidden:
            raise ValueError(f"output_dim must be in [1, {hidden}]")
        self._dim = output_dim or hidden
        self._truncate = output_dim
        if append_eos is None:  # append only when the tokenizer has an EOS and does not add it itself
            append_eos = self._encodings_end_with_eos() is False
        self.append_eos = append_eos
        if self.append_eos and self._tokenizer.eos_token_id is None:
            raise ValueError("append_eos=True but the tokenizer has no eos_token_id")

    @property
    def name(self) -> str:
        return f"transformers:{self.model_name_or_path}:{self.pooling}:d{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _encodings_end_with_eos(self) -> bool | None:
        """True if the tokenizer itself terminates encodings with EOS; None if it has no EOS token."""
        eos = self._tokenizer.eos_token_id
        if eos is None:
            return None
        ids = list(self._tokenizer("a", add_special_tokens=True)["input_ids"])
        return bool(ids) and int(ids[-1]) == int(eos)

    def _prepare(self, texts: Sequence[str]) -> dict[str, Any]:
        if self.instruction is not None:
            texts = [detailed_instruct(self.instruction, t) for t in texts]
        extra = 1 if self.append_eos else 0
        enc = self._tokenizer(list(texts), padding=False, truncation=True, max_length=self.max_length - extra)
        filler = self._tokenizer.eos_token_id
        if filler is None:
            filler = self._tokenizer.pad_token_id
        rows: list[list[int]] = []
        for ids in enc["input_ids"]:
            seq = [int(i) for i in ids]
            if self.append_eos:
                seq.append(int(self._tokenizer.eos_token_id))
            if not seq:  # empty text and no EOS appended: keep one token so pooling is defined
                seq = [int(filler)]
            rows.append(seq)
        batch = self._tokenizer.pad(
            {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]},
            padding=True,
            return_tensors="pt",
        )
        return {k: batch[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def _pool(self, hidden: Any, mask: Any) -> Any:
        import torch

        if self.pooling == "mean":
            m = mask.to(hidden.dtype).unsqueeze(-1)
            return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        # README last_token_pool: with left padding every row ends at the last position.
        if bool((mask[:, -1].sum() == mask.shape[0]).item()):
            return hidden[:, -1]
        lengths = mask.sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]

    def embed(self, texts: Sequence[str]) -> FloatArray:
        import torch

        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        if not texts:
            return out
        # Longest first, so each batch pads to similar lengths; rows are restored to input order.
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                inputs = self._prepare([texts[i] for i in idx])
                hidden = self._model(**inputs).last_hidden_state
                pooled = self._pool(hidden, inputs["attention_mask"]).float()
                if self._truncate is not None:
                    pooled = pooled[:, : self._truncate]
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out[idx] = pooled.cpu().numpy().astype(np.float32, copy=False)
        return out


# --------------------------------------------------------------------------- vLLM (optional)
class VLLMEmbedder:
    """vLLM pooling runner, as the thesis used for Qwen3-Embedding-0.6B (§3.7.1, L2763-2764).

    Follows the README "vLLM Usage" (``LLM(model=..., task="embed")``, ``llm.embed(texts)``,
    ``o.outputs.embedding``); newer vLLM releases replaced ``task`` with ``runner="pooling"``, which is
    tried when ``task`` is rejected. Rows are re-normalised here, so the result is unit-norm whatever the
    server-side pooler does. Not exercised on the development machine (no GPU, no vLLM on Windows).
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        max_length: int = 8192,
        instruction: str | None = None,
        output_dim: int | None = None,
        llm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:  # pragma: no cover - depends on the platform
            raise ImportError(
                "VLLMEmbedder needs vLLM (pip install 'csia[gpu]'; Linux with CUDA). "
                "Use kind='transformers' on CPU."
            ) from exc
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.instruction = instruction
        self._truncate = output_dim
        kwargs = dict(llm_kwargs or {})
        try:
            self._llm: Any = LLM(model=model_name_or_path, task="embed", **kwargs)
        except TypeError:  # pragma: no cover - vLLM version dependent
            self._llm = LLM(model=model_name_or_path, runner="pooling", **kwargs)
        self._dim = int(self.embed(["dimension probe"]).shape[1])

    @property
    def name(self) -> str:
        return f"vllm:{self.model_name_or_path}:d{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, getattr(self, "_dim", 0)), dtype=np.float32)
        prompts = [detailed_instruct(self.instruction, t) if self.instruction else t for t in texts]
        try:
            outputs = self._llm.embed(prompts, truncate_prompt_tokens=self.max_length, use_tqdm=False)
        except TypeError:  # pragma: no cover - vLLM version dependent
            outputs = self._llm.embed(prompts)
        vecs = np.asarray([o.outputs.embedding for o in outputs], dtype=np.float32)
        if self._truncate is not None:
            vecs = vecs[:, : self._truncate]
        return l2_normalize(vecs)


# --------------------------------------------------------------------------- config
class EmbedderConfig(StrictModel):
    """Which embedder to build. The default is the thesis embedder, Qwen3-Embedding-0.6B (App. B.1.1,
    L4893-4894), through ``transformers`` (the thesis used vLLM, §3.7.1); ``smoke`` configs set ``hash``."""

    kind: Literal["hash", "transformers", "vllm"] = "transformers"
    model: str = QWEN3_EMBEDDING_0_6B  # transformers / vllm: hub id or local directory
    dim: int = Field(default=256, gt=0)  # hash only
    seed: int = 0  # hash only
    pooling: PoolingKind = "last_token"  # arXiv:2506.05176 §2: hidden state of the appended [EOS]
    # README example value; the thesis does not state the input length or the truncation (verification §7.5).
    max_length: int = Field(default=8192, ge=2)
    batch_size: int = Field(default=16, gt=0)
    device: str = "cpu"
    dtype: TorchDType = "float32"
    instruction: str | None = None  # README/paper: documents are embedded without instruction
    append_eos: bool | None = None  # None: append EOS unless the tokenizer already does
    output_dim: int | None = Field(default=None, gt=0)  # None: model width (1,024, App. B.1.1)
    trust_remote_code: bool = False
    vllm_kwargs: dict[str, Any] = Field(default_factory=dict)


def build_embedder(cfg: EmbedderConfig) -> Embedder:
    if cfg.kind == "hash":
        return HashEmbedder(dim=cfg.dim, seed=cfg.seed)
    if cfg.kind == "transformers":
        return TransformersEmbedder(
            cfg.model,
            pooling=cfg.pooling,
            max_length=cfg.max_length,
            batch_size=cfg.batch_size,
            device=cfg.device,
            dtype=cfg.dtype,
            instruction=cfg.instruction,
            append_eos=cfg.append_eos,
            output_dim=cfg.output_dim,
            trust_remote_code=cfg.trust_remote_code,
        )
    return VLLMEmbedder(
        cfg.model,
        max_length=cfg.max_length,
        instruction=cfg.instruction,
        output_dim=cfg.output_dim,
        llm_kwargs=cfg.vllm_kwargs,
    )
