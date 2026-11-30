"""Training time to reach the target validation loss, measured only for the best nanogpt solution.

Thesis §4.2.1 (L2967–2969): "only measure and report the training time metric for the top solution in order
to directly compare it with the human experts' solutions on the original nanoGPT speedrun leaderboard"; the
top solution is rerun "on 8 H100s following the nanoGPT speedrun setup" (L3354–3357). Target 3.28 (L2957).
References (Table 4.1, L2886–2896): baseline 35.9 min, execution-guided search 19.7 min, best human 2.1 min.

Protocol (envs/README.md, decision N-6):
1. ``--phase train``: run the solution's ``run.sh`` with the 25-minute cap lifted (``TRAIN_TIME_LIMIT_S``,
   default 3600 s) and timed snapshots every ``SNAPSHOT_EVERY_S`` seconds of training time. Run this phase in
   a sandbox without the held-out shard.
2. ``--phase eval``: score snapshots with the protected token-by-token evaluator (``_evaluate.py``, same frozen
   hyperparameters as the search) by bisection over training time, assuming the validation loss decreases;
   the last snapshot is scored first. Reported: the training time of the first snapshot at or below the
   target, the bracketing snapshots and a linear interpolation between them.

Training time is the one measured by the solution's script (speedrun convention: validation excluded). The
wall-clock time between launch and each snapshot file, as observed here, is reported as an upper bound.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP_RE = re.compile(r"^step(\d{6})_t(\d{9})\.pt$")
REFERENCES_MIN = {"baseline": 35.9, "execution_guided_search": 19.7, "best_human_dec_2025": 2.1}


def list_snapshots(snapshot_dir):
    """``[(training_time_s, step, path, mtime)]`` sorted by training time."""
    out = []
    for name in os.listdir(snapshot_dir):
        m = SNAP_RE.match(name)
        if m:
            path = os.path.join(snapshot_dir, name)
            out.append((int(m.group(2)) / 1000.0, int(m.group(1)), path, os.path.getmtime(path)))
    return sorted(out)


def first_at_or_below(values_fn, n, target):
    """Smallest index i with values_fn(i) <= target, assuming a non-increasing sequence (``None`` if none).

    ``values_fn`` is called O(log n) times; the evaluated points are returned for the report."""
    cache = {}

    def value(i):
        if i not in cache:
            cache[i] = values_fn(i)
        return cache[i]

    if n == 0 or value(n - 1) > target:
        return None, cache
    lo, hi = -1, n - 1  # value(lo) > target (virtual), value(hi) <= target
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if value(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi, cache


def interpolate_crossing(t0, l0, t1, l1, target):
    if l0 == l1:
        return t1
    return t0 + (l0 - target) * (t1 - t0) / (l0 - l1)


def evaluate_weights(weights, model_config, code_dir, val_bin, out_json, nproc, config):
    cmd = [sys.executable, "-I"]
    if nproc > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}"]
    cmd += [
        os.path.join(HERE, "_evaluate.py"),
        "--config",
        config,
        "--code-dir",
        code_dir,
        "--weights",
        weights,
        "--model-config",
        model_config,
        "--val-bin",
        val_bin,
        "--out",
        out_json,
    ]
    subprocess.run(cmd, check=False)
    with open(out_json, encoding="utf-8") as fh:
        result = json.load(fh)
    if "val_loss" not in result:
        raise RuntimeError(f"evaluation of {weights} failed: {result.get('error')}")
    return float(result["val_loss"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phase", choices=("train", "eval", "both"), default="both")
    p.add_argument("--code-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--val-bin", help="held-out validation shard (eval phase)")
    p.add_argument("--target", type=float, default=3.28)
    p.add_argument("--snapshot-every-s", type=float, default=30.0)
    p.add_argument("--max-train-s", type=float, default=3600.0)
    p.add_argument("--nproc", type=int, default=None, help="GPUs for evaluation (default: all visible)")
    p.add_argument("--config", default=os.path.join(HERE, "eval_config.json"))
    p.add_argument("--out", default=None, help="result JSON (default: <work-dir>/time_to_target.json)")
    args = p.parse_args(argv)
    out_dir = os.path.join(args.work_dir, "output")
    snap_dir = os.path.join(out_dir, "snapshots")
    launch_file = os.path.join(args.work_dir, "launch_time.json")

    if args.phase in ("train", "both"):
        os.makedirs(out_dir, exist_ok=True)
        env = dict(os.environ)
        env.update(
            OUTPUT_DIR=out_dir,
            SNAPSHOT_EVERY_S=str(args.snapshot_every_s),
            TRAIN_TIME_LIMIT_S=str(args.max_train_s),
        )
        launch = time.time()
        with open(launch_file, "w", encoding="utf-8") as fh:
            json.dump({"launch_time": launch}, fh)
        subprocess.run(["bash", "run.sh"], cwd=args.code_dir, env=env, check=True)
        if args.phase == "train":
            return 0

    if not args.val_bin:
        p.error("--val-bin is required for the eval phase")
    import torch

    nproc = args.nproc or max(1, torch.cuda.device_count())
    with open(launch_file, encoding="utf-8") as fh:
        launch = json.load(fh)["launch_time"]
    snaps = list_snapshots(snap_dir)
    model_config = os.path.join(snap_dir, "model_config.json")
    tmp_json = os.path.join(args.work_dir, "eval_tmp.json")

    def loss_at(i):
        return evaluate_weights(
            snaps[i][2], model_config, args.code_dir, args.val_bin, tmp_json, nproc, args.config
        )

    idx, evaluated = first_at_or_below(loss_at, len(snaps), args.target)
    result = {
        "target": args.target,
        "reached": idx is not None,
        "snapshot_every_s": args.snapshot_every_s,
        "evaluated": [
            {"training_time_min": snaps[i][0] / 60, "step": snaps[i][1], "val_loss": loss}
            for i, loss in sorted(evaluated.items())
        ],
        "references_min": REFERENCES_MIN,
    }
    if idx is not None:
        t_hit = snaps[idx][0]
        result["training_time_to_target_min"] = t_hit / 60
        result["wall_time_to_target_min_upper_bound"] = (snaps[idx][3] - launch) / 60
        if idx > 0:
            prev = evaluated[idx - 1] if idx - 1 in evaluated else loss_at(idx - 1)
            t_prev = snaps[idx - 1][0]
            result["bracket_min"] = [t_prev / 60, t_hit / 60]
            result["interpolated_min"] = (
                interpolate_crossing(t_prev, prev, t_hit, evaluated[idx], args.target) / 60
            )
    out = args.out or os.path.join(args.work_dir, "time_to_target.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
