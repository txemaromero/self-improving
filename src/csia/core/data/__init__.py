"""Data I/O: sharded JSONL, packed token files, progress ledger (docs/ARCHITECTURE.md §3.4)."""

from csia.core.data.jsonl import (
    Manifest,
    ManifestError,
    ShardedJsonlWriter,
    append_jsonl,
    read_jsonl,
    read_sharded_jsonl,
    write_jsonl,
)
from csia.core.data.ledger import ProgressLedger
from csia.core.data.packing import PackedDataset, PackStats, dtype_for_vocab, pack_documents

__all__ = [
    "Manifest",
    "ManifestError",
    "PackStats",
    "PackedDataset",
    "ProgressLedger",
    "ShardedJsonlWriter",
    "append_jsonl",
    "dtype_for_vocab",
    "pack_documents",
    "read_jsonl",
    "read_sharded_jsonl",
    "write_jsonl",
]
