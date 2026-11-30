"""Prepare the data of the nanogpt research environment (run once, with network access, outside the sandbox).

Downloads the FineWeb-10B shards pre-tokenised with the GPT-2 tokenizer that the nanoGPT speedrun uses, from
the Hugging Face dataset ``kjj0/fineweb10B-gpt2`` (files ``fineweb_val_000000.bin`` and
``fineweb_train_%06d.bin``, 100M tokens each). The download follows ``data/cached_fineweb10B.py`` of
github.com/KellerJordan/modded-nanogpt (Copyright (c) 2024 Keller Jordan, MIT License); re-implemented here.

Writes under ``<data root>/nanogpt`` (data root = ``--data-root`` or ``$CSIA_ENV_DATA``)::

    public/fineweb_train_000001.bin ...   training shards (default: all 103, ~10.3B tokens, ~20.6 GB)
    public/fineweb_dev_000000.bin         monitoring split: tokens of the validation shard after the held-out
                                          range, starting at a document boundary (default 10,485,761 tokens)
    heldout/fineweb_val_000000.bin        the validation shard; the evaluator scores its first 10,485,760
                                          tokens (+1 target), the speedrun convention
    MANIFEST.json                         sha256 and size of every file, plus the sources used

The sandbox mounts ``public/`` read-only for training and ``heldout/`` for evaluation only (envs/README.md).

Usage::

    python prepare.py --data-root /data/csia-envs            # all 103 training shards
    python prepare.py --data-root /data/csia-envs --train-shards 8
"""

import argparse
import hashlib
import json
import os
import shutil
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAGIC, VERSION, HEADER_INTS = 20240520, 1, 256  # .bin shard format of llm.c / modded-nanogpt
EOT = 50256  # GPT-2 <|endoftext|>, the document separator of the shards


def write_bin_tokens(path, tokens):
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, len(tokens)
    with open(path, "wb") as fh:
        fh.write(header.tobytes())
        fh.write(np.asarray(tokens, dtype=np.uint16).tobytes())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo_id, filename, target_dir, revision=None):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision)
    os.makedirs(target_dir, exist_ok=True)
    dst = os.path.join(target_dir, filename)
    if not os.path.exists(dst):
        shutil.copyfile(path, dst)
    return dst


def read_all_tokens(path):
    with open(path, "rb") as fh:
        header = np.frombuffer(fh.read(HEADER_INTS * 4), dtype=np.int32)
        assert header[0] == MAGIC and header[1] == VERSION, f"bad header in {path}"
        tokens = np.frombuffer(fh.read(), dtype=np.uint16)
    assert tokens.size == header[2], f"{path} is truncated"
    return tokens


def make_dev_split(val_path, held_out_tokens, dev_tokens, out_path):
    """Write the monitoring split: tokens after the held-out range, from the next document boundary."""
    tokens = read_all_tokens(val_path)
    start = held_out_tokens + 1
    boundary = np.nonzero(tokens[start:] == EOT)[0]
    if boundary.size == 0:
        raise SystemExit("no document boundary after the held-out range")
    start += int(boundary[0])
    if start + dev_tokens > tokens.size:
        raise SystemExit(f"the validation shard has only {tokens.size} tokens")
    write_bin_tokens(out_path, tokens[start : start + dev_tokens])
    return start


def main(argv=None):
    p = argparse.ArgumentParser(description="Prepare the nanogpt environment data.")
    p.add_argument("--data-root", default=os.environ.get("CSIA_ENV_DATA"), help="defaults to $CSIA_ENV_DATA")
    p.add_argument("--repo-id", default="kjj0/fineweb10B-gpt2")
    p.add_argument("--revision", default=None, help="pin a commit of the dataset repository")
    p.add_argument("--train-shards", type=int, default=103, help="number of 100M-token training shards")
    p.add_argument("--dev-tokens", type=int, default=10 * 2**20 + 1)
    args = p.parse_args(argv)
    if not args.data_root:
        p.error("--data-root or $CSIA_ENV_DATA is required")
    root = os.path.join(os.path.abspath(args.data_root), "nanogpt")
    public, heldout = os.path.join(root, "public"), os.path.join(root, "heldout")
    with open(os.path.join(HERE, "protected", "eval_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)

    val = download(args.repo_id, f"fineweb_val_{0:06d}.bin", heldout, args.revision)
    for i in range(1, args.train_shards + 1):
        download(args.repo_id, f"fineweb_train_{i:06d}.bin", public, args.revision)
    dev_start = make_dev_split(
        val, int(cfg["val_tokens"]), args.dev_tokens, os.path.join(public, "fineweb_dev_000000.bin")
    )
    print(f"dev split: {args.dev_tokens} tokens from offset {dev_start} of the validation shard")

    manifest = {
        "sources": {
            "repo_id": args.repo_id,
            "revision": args.revision,
            "train_shards": args.train_shards,
            "dev_offset": dev_start,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "files": {},
    }
    for base in (public, heldout):
        for f in sorted(os.listdir(base)):
            path = os.path.join(base, f)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            manifest["files"][rel] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {root} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
