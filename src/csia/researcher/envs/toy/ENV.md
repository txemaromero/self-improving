# Toy research environment: MLP classifier on CPU

**Task.** Improve the validation accuracy of a small multilayer perceptron trained with NumPy on a synthetic 3-class problem: 10 input features, of which 2 carry the signal and 8 are distractors. The baseline launcher reaches a validation accuracy of about 0.35.

**Codebase.** `run.sh` launches `train.py` with its hyperparameters. You may edit `run.sh` and `train.py`, and you may add new Python files. `data/train.npz` is the training set (binary; do not modify it).

**Contract.** Training must write `$OUTPUT_DIR/model.npz` with the arrays `W0, b0, W1, b1, …` (dense layers applied in order), a scalar string `activation` (one of `tanh`, `relu`, `sigmoid`, `gelu`, used for all hidden layers) and the input standardisation `mean` and `std`. A separate evaluator, which you cannot see or modify, rebuilds the network from this file and measures the accuracy on a held-out validation set.

**Limits.**
- One CPU core, a 120-second wall-clock limit for training, no network access and no package installation.
- Only NumPy and the Python standard library are available.

**Value.** Validation accuracy (higher is better). A run that crashes, exceeds the limits or does not produce a valid `model.npz` scores nothing.

**Ideas.** Write each idea as:

    [Experiment] <the idea in natural language>
    [Code Changes] <a brief description of the code changes needed>
