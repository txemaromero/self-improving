"""Regenerate the toy environment's data files (deterministic): ``python build_data.py``.

Three interleaved 2-D spirals with Gaussian noise plus 8 distractor features: linear models stay near chance,
a small MLP trained well reaches high accuracy, the baseline launcher (few epochs, sigmoid, small lr) does not.
Train and validation sets use different seeds; the validation set lives in protected/.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spirals(
    n: int, seed: int, *, turns: float = 2.0, noise: float = 0.15, distractors: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    t = rng.uniform(0.25, 1.0, size=n)
    angle = turns * np.pi * t + y * (2 * np.pi / 3)
    xy = np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1) * 3.0
    xy += rng.normal(0.0, noise, size=xy.shape)
    extra = rng.normal(0.0, 1.0, size=(n, distractors))
    return np.concatenate([xy, extra], axis=1).astype(np.float32), y.astype(np.int64)


def main() -> None:
    x, y = spirals(1500, seed=11)
    (HERE / "editable" / "data").mkdir(parents=True, exist_ok=True)
    np.savez(HERE / "editable" / "data" / "train.npz", x=x, y=y)
    x, y = spirals(1000, seed=12345)
    (HERE / "protected" / "data").mkdir(parents=True, exist_ok=True)
    np.savez(HERE / "protected" / "data" / "val.npz", x=x, y=y)


if __name__ == "__main__":
    main()
