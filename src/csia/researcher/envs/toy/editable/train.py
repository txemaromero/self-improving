"""Train a small MLP classifier on the toy dataset and export it for the (protected) evaluator.

Data: data/train.npz with ``x`` (n, 10) float32 and ``y`` (n,) int64 in {0, 1, 2}.
Output: $OUTPUT_DIR/model.npz with the weights ``W0, b0, W1, b1, ...``, the hidden ``activation`` name and
the input standardisation ``mean``/``std``. The evaluator rebuilds the network from this file only.
"""

import argparse
import json
import os
import time

import numpy as np

ACTIVATIONS = ("tanh", "relu", "sigmoid", "gelu")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, nargs="+", default=[8])
    p.add_argument("--activation", default="sigmoid", choices=ACTIVATIONS)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def act(name, z):
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))


def act_grad(name, z):
    if name == "tanh":
        return 1.0 - np.tanh(z) ** 2
    if name == "relu":
        return (z > 0).astype(z.dtype)
    if name == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-z))
        return s * (1.0 - s)
    t = np.tanh(0.7978845608 * (z + 0.044715 * z**3))
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t**2) * 0.7978845608 * (1.0 + 3 * 0.044715 * z**2)


def init_params(sizes, rng):
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        w = rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=(fan_in, fan_out))
        params.append([w, np.zeros(fan_out)])
    return params


def forward(params, x, activation):
    zs, hs = [], [x]
    h = x
    for i, (w, b) in enumerate(params):
        z = h @ w + b
        zs.append(z)
        h = act(activation, z) if i < len(params) - 1 else z
        hs.append(h)
    return zs, hs


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    args = parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    data = np.load("data/train.npz")
    x, y = data["x"].astype(np.float64), data["y"]
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-8
    x = (x - mean) / std
    n_classes = int(y.max()) + 1
    params = init_params([x.shape[1], *args.hidden, n_classes], rng)
    onehot = np.eye(n_classes)[y]
    for epoch in range(args.epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), args.batch_size):
            idx = order[start : start + args.batch_size]
            zs, hs = forward(params, x[idx], args.activation)
            delta = (softmax(zs[-1]) - onehot[idx]) / len(idx)
            for i in range(len(params) - 1, -1, -1):
                w, b = params[i]
                gw = hs[i].T @ delta + args.weight_decay * w
                gb = delta.sum(axis=0)
                if i > 0:
                    delta = (delta @ w.T) * act_grad(args.activation, zs[i - 1])
                params[i][0] = w - args.lr * gw
                params[i][1] = b - args.lr * gb
        _, hs = forward(params, x, args.activation)
        acc = float((hs[-1].argmax(axis=1) == y).mean())
        print(json.dumps({"epoch": epoch, "train_accuracy": round(acc, 4)}), flush=True)
    out_dir = os.environ.get("OUTPUT_DIR", "output")
    os.makedirs(out_dir, exist_ok=True)
    arrays = {"activation": np.array(args.activation), "mean": mean, "std": std}
    for i, (w, b) in enumerate(params):
        arrays[f"W{i}"] = w
        arrays[f"b{i}"] = b
    np.savez(os.path.join(out_dir, "model.npz"), **arrays)
    print(json.dumps({"train_seconds": round(time.time() - t0, 2)}), flush=True)


if __name__ == "__main__":
    main()
