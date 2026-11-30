from pathlib import Path

import numpy as np
import pytest

from csia.core.data import (
    ManifestError,
    PackedDataset,
    ProgressLedger,
    ShardedJsonlWriter,
    pack_documents,
    read_jsonl,
    read_sharded_jsonl,
    write_jsonl,
)
from csia.core.data.packing import dtype_for_vocab
from csia.core.storage import LocalStorage, get_storage


# ---------------------------------------------------------------- storage
def test_local_storage_roundtrip(tmp_path: Path) -> None:
    st = get_storage(tmp_path / "root")
    assert isinstance(st, LocalStorage)
    st.write_text("a/b/c.txt", "hola")
    assert st.exists("a/b/c.txt") and st.read_text("a/b/c.txt") == "hola"
    src = tmp_path / "local.bin"
    src.write_bytes(b"\x00\x01")
    st.put(src, "bins/x.bin")
    assert st.list() == ["a/b/c.txt", "bins/x.bin"]
    assert st.list("bins") == ["bins/x.bin"]
    out = st.get("bins/x.bin", tmp_path / "copy.bin")
    assert out.read_bytes() == b"\x00\x01"
    with st.open("new/file.txt", "w") as fh:
        fh.write("w")
    assert st.read_text("new/file.txt") == "w"
    st.delete("a")
    assert not st.exists("a/b/c.txt")
    assert st.uri("x/y").endswith("x/y")


@pytest.mark.parametrize("bad", ["../escape.txt", "/abs/path", "a/../../b"])
def test_storage_rejects_paths_outside_root(tmp_path: Path, bad: str) -> None:
    st = LocalStorage(tmp_path)
    with pytest.raises(ValueError):
        st.write_text(bad, "x")


# ---------------------------------------------------------------- sharded jsonl
@pytest.mark.parametrize("compress", [False, True])
def test_sharded_jsonl_roundtrip(tmp_path: Path, compress: bool) -> None:
    records = [{"i": i, "text": f"doc {i} — ñ"} for i in range(25)]
    with ShardedJsonlWriter(tmp_path / "ds", records_per_shard=10, compress=compress, metadata={"v": 1}) as w:
        w.write_many(records)
    manifest = w.manifest
    assert [s.records for s in manifest.shards] == [10, 10, 5]
    assert manifest.metadata == {"v": 1}
    assert list(read_sharded_jsonl(tmp_path / "ds")) == records


def test_sharded_jsonl_detects_corruption(tmp_path: Path) -> None:
    with ShardedJsonlWriter(tmp_path / "ds", records_per_shard=5) as w:
        w.write_many({"i": i} for i in range(7))
    shard = tmp_path / "ds" / "part-00000.jsonl"
    shard.write_text(shard.read_text() + '{"i": 99}\n')
    with pytest.raises(ManifestError, match="checksum"):
        list(read_sharded_jsonl(tmp_path / "ds"))
    with pytest.raises(ManifestError):
        ShardedJsonlWriter(tmp_path / "ds")  # refuses to overwrite a finished dataset


def test_single_file_jsonl(tmp_path: Path) -> None:
    assert write_jsonl(tmp_path / "x.jsonl", [{"a": 1}, {"a": 2}]) == 2
    assert list(read_jsonl(tmp_path / "x.jsonl")) == [{"a": 1}, {"a": 2}]


# ---------------------------------------------------------------- packing
def test_dtype_selection() -> None:
    assert dtype_for_vocab(50_000) == np.uint16
    assert dtype_for_vocab(65_536) == np.uint16
    assert dtype_for_vocab(65_537) == np.uint32


def test_pack_documents_keeps_boundaries(tmp_path: Path) -> None:
    docs = [[1, 2, 3], [4], [5, 6]]
    stats = pack_documents(docs, tmp_path / "p", vocab_size=100, eos_id=0)
    assert stats.n_docs == 3 and stats.n_tokens == 9
    ds = PackedDataset(tmp_path / "p")
    assert ds.doc(0).tolist() == [1, 2, 3, 0]
    assert ds.doc(1).tolist() == [4, 0]
    assert ds.doc_lengths().tolist() == [4, 2, 3]
    assert ds.num_blocks(4) == 2 and ds.block(1, 4).tolist() == [4, 0, 5, 6]
    assert [d.tolist() for d in ds.iter_docs()] == [[1, 2, 3, 0], [4, 0], [5, 6, 0]]


def test_pack_documents_rejects_out_of_vocab(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        pack_documents([[1, 200]], tmp_path / "p", vocab_size=100)


def test_pack_large_vocab_uses_uint32(tmp_path: Path) -> None:
    pack_documents([[70_000, 1]], tmp_path / "p", vocab_size=100_000)
    ds = PackedDataset(tmp_path / "p")
    assert ds.dtype == np.uint32 and ds.doc(0).tolist() == [70_000, 1]


# ---------------------------------------------------------------- ledger
def test_ledger_resume_semantics(tmp_path: Path) -> None:
    led = ProgressLedger(tmp_path / "l.sqlite")
    led.mark("pairs", "doc1:a|b", payload={"tokens": 10})
    led.mark("pairs", "doc1:a|c", status="failed")
    assert led.is_done("pairs", "doc1:a|b") and not led.is_done("pairs", "doc1:a|c")
    assert led.payload("pairs", "doc1:a|b") == {"tokens": 10}
    led.close()
    again = ProgressLedger(tmp_path / "l.sqlite")  # persists across processes
    assert dict(again.items("pairs")) == {"doc1:a|b": {"tokens": 10}}
    assert again.count("pairs", status=None) == 2
