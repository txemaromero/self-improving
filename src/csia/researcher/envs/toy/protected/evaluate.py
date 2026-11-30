"""Protected evaluator of the toy environment: validation accuracy of the exported MLP.

The candidate only provides ``model.npz``; the network is rebuilt here, outside the candidate's code, and
scored on the protected validation set. Malformed files fail loudly (value = None).
"""

import argparse
import json

import numpy as np

ACTIVATIONS = ("tanh", "relu", "sigmoid", "gelu")
MAX_LAYERS = 16
MAX_WIDTH = 4096


def act(name, z):
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    model = np.load(args.model, allow_pickle=False)
    data = np.load(args.data, allow_pickle=False)
    activation = str(model["activation"])
    if activation not in ACTIVATIONS:
        raise ValueError(f"unsupported activation {activation!r}")
    n_layers = sum(1 for k in model.files if k.startswith("W"))
    if not 1 <= n_layers <= MAX_LAYERS:
        raise ValueError(f"bad number of layers: {n_layers}")
    x = (data["x"].astype(np.float64) - model["mean"]) / model["std"]
    h = x
    for i in range(n_layers):
        w, b = model[f"W{i}"].astype(np.float64), model[f"b{i}"].astype(np.float64)
        if w.ndim != 2 or w.shape[0] != h.shape[1] or w.shape[1] > MAX_WIDTH or b.shape != (w.shape[1],):
            raise ValueError(f"bad shape in layer {i}: {w.shape}, {b.shape}")
        z = h @ w + b
        h = act(activation, z) if i < n_layers - 1 else z
    n_classes = int(data["y"].max()) + 1
    if h.shape[1] != n_classes:
        raise ValueError(f"the network outputs {h.shape[1]} classes, expected {n_classes}")
    acc = float((h.argmax(axis=1) == data["y"]).mean())
    if not np.isfinite(acc):
        raise ValueError("non-finite accuracy")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"val_accuracy": acc, "n": int(len(x))}, fh)
    print(json.dumps({"val_accuracy": acc}))


if __name__ == "__main__":
    main()
