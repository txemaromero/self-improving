"""``--use-released-corpus``: load the EntiGraph corpus published by the authors instead of generating it.

Hugging Face dataset ``zitongyang/entigraph-quality-corpus`` (README of the official repository). Its
column layout could not be inspected from the development machine (DECISIONS D-ENV-2), so the text field
is configurable and a clear error lists the available columns when it is missing.
"""

from __future__ import annotations

from pathlib import Path

from csia.core.data import ShardedJsonlWriter

RELEASED_CORPUS = "zitongyang/entigraph-quality-corpus"


def materialize_released_corpus(
    out_dir: str | Path,
    *,
    hf_id: str = RELEASED_CORPUS,
    split: str = "train",
    text_field: str | None = None,
    max_records: int | None = None,
) -> tuple[str, int]:
    """Stream the released corpus into the csia sharded-JSONL format; returns (corpus_dir, n_records)."""
    from datasets import load_dataset

    ds = load_dataset(hf_id, split=split, streaming=True)
    corpus_dir = Path(out_dir) / "corpus"
    n = 0
    with ShardedJsonlWriter(corpus_dir, metadata={"method": "released", "hf_id": hf_id}) as w:
        for row in ds:
            field = text_field or next((k for k in ("entigraph", "text", "raw") if k in row), None)
            if field is None or field not in row:
                raise KeyError(
                    f"no text field in {hf_id}; columns are {sorted(row)}; set synth.released.text_field"
                )
            value = row[field]
            texts = value if isinstance(value, list) else [value]
            for t in texts:
                if isinstance(t, str) and t.strip():
                    w.write({"doc": row.get("uid", ""), "kind": "released", "text": t})
                    n += 1
            if max_records is not None and n >= max_records:
                break
    return str(corpus_dir), n
