"""Prepare the data of the grpo research environment (run once, with network access, outside the sandbox).

Writes under ``<data root>/grpo`` (data root = ``--data-root`` or ``$CSIA_ENV_DATA``)::

    public/Qwen2.5-Math-1.5B/   base model snapshot (Hugging Face ``Qwen/Qwen2.5-Math-1.5B``; thesis L6494)
    public/MATH/train.jsonl     MATH training split (7,500 problems)
    heldout/MATH/test.jsonl     MATH test split (5,000 problems): the "validation set" (DECISIONS D-RES-7)
    MANIFEST.json               sha256 and size of every file, plus the sources used

Each JSONL row has ``problem``, ``answer`` (content of the last ``\\boxed{}`` of the reference solution, as in
the thesis' baseline data, whose rows carry ``problem`` and ``answer``, L6610), ``solution``, ``level`` and
``type``. The sandbox mounts ``public/`` read-only for training and evaluation and ``heldout/`` for evaluation
only (envs/README.md).

MATH (Hendrycks et al., 2021; MIT licence) can be read from three sources:

* ``--math-source hf`` (default): the Hugging Face dataset ``--math-dataset`` (default
  ``EleutherAI/hendrycks_math``, one config per subject with ``train``/``test`` splits). The identifier could
  not be verified from the development machine (huggingface.co unreachable, DECISIONS D-ENV-2);
* ``--math-source tar --math-path MATH.tar``: the original release layout ``MATH/{train,test}/<subject>/*.json``;
* ``--math-source jsonl --math-path DIR``: ready-made ``DIR/train.jsonl`` and ``DIR/test.jsonl``.

Usage::

    python prepare.py --data-root /data/csia-envs
    python prepare.py --data-root /data/csia-envs --model-revision <commit> --math-source tar --math-path MATH.tar
"""

import argparse
import hashlib
import json
import os
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "protected"))
from _grader import last_boxed  # noqa: E402

SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
EXPECTED = {"train": 7500, "test": 5000}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def to_row(problem, solution, level="", type_=""):
    answer = last_boxed(solution)
    if answer is None:
        return None
    return {"problem": problem, "answer": answer.strip(), "solution": solution, "level": level, "type": type_}


def rows_from_hf(dataset_id, split, revision=None):
    from datasets import load_dataset

    rows = []
    for subject in SUBJECTS:
        ds = load_dataset(dataset_id, subject, split=split, revision=revision)
        for ex in ds:
            rows.append(to_row(ex["problem"], ex["solution"], ex.get("level", ""), ex.get("type", subject)))
    return rows


def rows_from_tar(path, split):
    rows = []
    with tarfile.open(path) as tar:
        members = sorted(
            (
                m
                for m in tar.getmembers()
                if m.isfile() and m.name.endswith(".json") and f"/{split}/" in m.name
            ),
            key=lambda m: m.name,
        )
        for m in members:
            ex = json.load(tar.extractfile(m))
            rows.append(to_row(ex["problem"], ex["solution"], ex.get("level", ""), ex.get("type", "")))
    return rows


def rows_from_jsonl(directory, split):
    rows = []
    with open(os.path.join(directory, f"{split}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ex = json.loads(line)
                if "answer" in ex and "solution" not in ex:
                    rows.append({"problem": ex["problem"], "answer": str(ex["answer"]), "solution": ""})
                else:
                    rows.append(
                        to_row(ex["problem"], ex["solution"], ex.get("level", ""), ex.get("type", ""))
                    )
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description="Prepare the grpo environment data.")
    p.add_argument("--data-root", default=os.environ.get("CSIA_ENV_DATA"), help="defaults to $CSIA_ENV_DATA")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument("--model-revision", default=None, help="pin a commit of the model repository")
    p.add_argument("--math-source", choices=("hf", "tar", "jsonl"), default="hf")
    p.add_argument("--math-dataset", default="EleutherAI/hendrycks_math")
    p.add_argument("--math-revision", default=None)
    p.add_argument("--math-path", default=None, help="MATH.tar (tar) or a directory with train/test.jsonl")
    p.add_argument("--skip-model", action="store_true")
    p.add_argument("--allow-size-mismatch", action="store_true")
    args = p.parse_args(argv)
    if not args.data_root:
        p.error("--data-root or $CSIA_ENV_DATA is required")
    root = os.path.join(os.path.abspath(args.data_root), "grpo")
    public, heldout = os.path.join(root, "public"), os.path.join(root, "heldout")
    sources = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if not args.skip_model:
        from huggingface_hub import snapshot_download

        model_dir = os.path.join(public, "Qwen2.5-Math-1.5B")
        snapshot_download(
            repo_id=args.model_id,
            revision=args.model_revision,
            local_dir=model_dir,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE*"],
        )
        sources["model"] = {"id": args.model_id, "revision": args.model_revision}

    for split in ("train", "test"):
        if args.math_source == "hf":
            rows = rows_from_hf(args.math_dataset, split, args.math_revision)
        elif args.math_source == "tar":
            rows = rows_from_tar(args.math_path, split)
        else:
            rows = rows_from_jsonl(args.math_path, split)
        missing = sum(r is None for r in rows)
        rows = [r for r in rows if r is not None]
        print(f"MATH {split}: {len(rows)} problems ({missing} without a boxed answer dropped)")
        if len(rows) != EXPECTED[split] and not args.allow_size_mismatch:
            raise SystemExit(f"MATH {split} has {len(rows)} problems, expected {EXPECTED[split]}")
        out = os.path.join(public if split == "train" else heldout, "MATH", f"{split}.jsonl")
        write_jsonl(out, rows)
    sources["math"] = {"source": args.math_source, "dataset": args.math_dataset, "path": args.math_path}

    manifest = {"sources": sources, "files": {}}
    for base in (public, heldout):
        for dirpath, _, files in os.walk(base):
            for f in sorted(files):
                path = os.path.join(dirpath, f)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if "/.cache/" in f"/{rel}":
                    continue
                manifest["files"][rel] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {root} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
