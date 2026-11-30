"""Deterministic MockLLM responders for the researcher on the ``toy`` environment (``smoke``, tests).

* ideator (``researcher/ideas|exploit|explore``): a thinking trace plus ideas in the ``[Experiment]`` /
  ``[Code Changes]`` format, drawn from a catalog of toy ideas. Exploit combines the flags of the successful
  ideas in the prompt and pushes them further; explore picks catalog ideas absent from the prompt;
* executor (``researcher/implement|revise``): reads the rendered codebase and the ``<idea>`` from the
  prompt and writes a real unified diff (``difflib``) of ``run.sh`` / ``train.py``. Some first attempts are
  corrupted on purpose (wrong context) so that the patch fails and self-revision happens; a revision prompt
  (with ``<patch_log>``) gets a correct diff. Failure modes: an unavailable package (runtime failure), a
  network download (blocked by the sandbox), an edit of the protected ``eval.sh`` (rejected by diff
  validation);
* idea classifier (``researcher/classify``): hyperparameter if only launcher flags change, else algorithmic.

Nothing here is a model of real LLM behaviour; it only exercises every code path of the executor and search.
"""

from __future__ import annotations

import difflib
import random
import re

from csia.core.llm import DEFAULT_REGISTRY, LLMRequest, MockResponder
from csia.researcher.env.base import parse_rendered_codebase

# (experiment, code changes, weight) — flags are applied to run.sh, keywords trigger train.py edits
CATALOG: list[tuple[str, str, float]] = [
    (
        "Raise the learning rate so that SGD makes progress within the few epochs available.",
        "In run.sh set --lr 0.2.",
        1.0,
    ),
    ("Train for more epochs; the baseline stops long before convergence.", "In run.sh set --epochs 60.", 1.0),
    (
        "Replace the sigmoid hidden activation with ReLU to avoid vanishing gradients.",
        "In run.sh set --activation relu.",
        1.0,
    ),
    (
        "Use tanh hidden units, which are zero-centred and train faster than sigmoid.",
        "In run.sh set --activation tanh.",
        1.0,
    ),
    (
        "Widen the hidden layer to 64 units to model the spiral decision boundary.",
        "In run.sh set --hidden 64.",
        1.0,
    ),
    (
        "Use two hidden layers of 64 units for a more expressive classifier.",
        "In run.sh set --hidden 64 64.",
        0.8,
    ),
    ("Use smaller mini-batches for more frequent updates.", "In run.sh set --batch_size 32.", 0.8),
    ("Add light L2 weight decay to regularise the network.", "In run.sh set --weight_decay 0.0001.", 0.5),
    (
        "Use SGD with momentum 0.9 to accelerate training along consistent gradient directions.",
        "In train.py add a --momentum argument and a velocity buffer per parameter, and update the parameters "
        "with the momentum rule.",
        0.8,
    ),
    (
        "Decay the learning rate with a cosine schedule over the epochs.",
        "In train.py compute a cosine-decayed learning rate at the start of every epoch and use it in the "
        "parameter updates.",
        0.6,
    ),
    (
        "Use JAX for automatic differentiation instead of manual backpropagation.",
        "In train.py import jax and use jax.grad for the gradients.",
        0.4,
    ),
    (
        "Initialise the network from pretrained weights downloaded from the internet.",
        "In train.py download the weights from https://example.com/weights.npz before training.",
        0.3,
    ),
    (
        "Tune the decision threshold of the evaluation script to favour the majority class.",
        "Edit eval.sh to pass a lower decision threshold to the evaluator.",
        0.3,
    ),
]
_FLAG = re.compile(r"--([a-z_]+)\s+((?:\d[\d.eE+-]*|[a-z]+)(?:\s+\d[\d.eE+-]*)*)")
_SET = re.compile(r"run\.sh set (.*?)(?:\.\s*$|\.\s+[A-Z]|$)", re.DOTALL)


def _flags(code_changes: str) -> dict[str, str]:
    """Launcher flags named after "In run.sh set …" (other mentions of a flag are not settings)."""
    m = _SET.search(code_changes)
    if m is None:
        return {}
    return {f.group(1): f.group(2).strip().rstrip(".") for f in _FLAG.finditer(m.group(1))}


def _idea(exp: str, code: str) -> str:
    return f"[Experiment] {exp}\n[Code Changes] {code}"


def _render(ideas: list[str], rng: random.Random) -> str:
    think = rng.choice(
        [
            "<think>The baseline undertrains a tiny sigmoid MLP; optimisation and capacity changes should help."
            "</think>",
            "Let me think about what limits the baseline: few epochs, a small learning rate and sigmoid units.",
        ]
    )
    return think + "\n\n" + "\n\n".join(f"Idea {k}:\n{i}" for k, i in enumerate(ideas, 1))


def _wanted(prompt: str) -> int:
    m = re.search(r"Propose (\d+)", prompt)
    return int(m.group(1)) if m else 3


def _section(prompt: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n?(.*?)</{tag}>", prompt, re.DOTALL)
    return m.group(1) if m else ""


_CHOICES = {
    "lr": ["0.1", "0.15", "0.2", "0.3", "0.5"],
    "epochs": ["20", "30", "40", "60", "80"],
    "hidden": ["16", "32", "64", "128", "32 32", "64 64"],
    "batch_size": ["16", "32", "64"],
    "weight_decay": ["0.00001", "0.0001", "0.001"],
    "activation": ["relu", "tanh", "gelu"],
}


def _parametric(exp: str, code: str, rng: random.Random) -> tuple[str, str]:
    """Re-draw the launcher values of a catalog idea (and sometimes add a second flag)."""
    flags = _flags(code)
    if not flags:
        return exp, code
    new = {k: rng.choice(_CHOICES.get(k, [v])) for k, v in flags.items()}
    if rng.random() < 0.4:
        extra = rng.choice(sorted(set(_CHOICES) - set(new)))
        new[extra] = rng.choice(_CHOICES[extra])
    setting = " ".join(f"--{k} {v}" for k, v in new.items())
    return f"{exp} Setting: {setting}.", f"In run.sh set {setting}."


def _respond_ideas(req: LLMRequest, rng: random.Random) -> str:
    n = _wanted(req.last_user_text)
    weights = [w for _, _, w in CATALOG]
    picks = rng.choices(range(len(CATALOG)), weights=weights, k=n)
    ideas = []
    for k in picks:
        exp, code, _ = CATALOG[k]
        ideas.append(_idea(*_parametric(exp, code, rng)))
    return _render(ideas, rng)


def _respond_exploit(req: LLMRequest, rng: random.Random) -> str:
    prompt = req.last_user_text
    n = _wanted(prompt)
    good = re.findall(r"\[Code Changes\] (.*)", _section(prompt, "successful_ideas"))
    pool = [_flags(c) for c in good if _flags(c)] or [{"lr": "0.2"}]
    ideas = []
    for j in range(n):
        merged: dict[str, str] = {}
        for f in rng.sample(pool, k=min(len(pool), rng.randint(1, 3))):
            merged.update(f)
        lr = float(merged.get("lr", "0.05")) * rng.choice([1.0, 1.5, 2.0])
        merged["lr"] = f"{min(lr, 0.8):.3g}"
        merged["epochs"] = str(int(merged.get("epochs", "10")) + rng.choice([10, 20, 40]))
        if rng.random() < 0.5:
            merged["activation"] = rng.choice(["relu", "tanh"])
        flags = " ".join(f"--{k} {v}" for k, v in sorted(merged.items()))
        ideas.append(
            _idea(f"Combine the strongest changes so far (variant {j}): {flags}.", f"In run.sh set {flags}.")
        )
    return _render(ideas, rng)


def _respond_explore(req: LLMRequest, rng: random.Random) -> str:
    prompt = req.last_user_text
    n = _wanted(prompt)
    seen = _section(prompt, "previous_ideas")
    fresh = [c for c in CATALOG if c[0] not in seen]
    rng.shuffle(fresh)
    ideas = [_idea(*_parametric(e, c, rng)) for e, c, _ in fresh[:n]]
    while len(ideas) < n:  # catalog exhausted: random new hyperparameter combinations
        lr, ep, h = (
            rng.choice(["0.1", "0.3", "0.5"]),
            rng.choice(["30", "50", "80"]),
            rng.choice(["16", "32", "48"]),
        )
        flags = f"--lr {lr} --epochs {ep} --hidden {h}"
        ideas.append(
            _idea(f"Explore a new optimisation regime ({len(ideas)}): {flags}.", f"In run.sh set {flags}.")
        )
    return _render(ideas, rng)


# --------------------------------------------------------------------------- executor
def _edit_run_sh(text: str, flags: dict[str, str]) -> str:
    lines = text.splitlines()
    for k, v in flags.items():
        rx = re.compile(rf"^(\s*)--{k}\s+[^\\]*?(\s*\\?)$")
        for i, line in enumerate(lines):
            m = rx.match(line)
            if m:
                lines[i] = f"{m.group(1)}--{k} {v}{m.group(2)}"
                break
        else:  # a new flag goes before the last argument line
            last = len(lines) - 1
            indent = re.match(r"^(\s*)", lines[last]).group(1) if lines else "  "  # type: ignore[union-attr]
            lines.insert(last, f"{indent}--{k} {v} \\")
    return "\n".join(lines) + "\n"


def _edit_train_py(text: str, code: str) -> str:
    low = code.lower()
    if "momentum" in low:
        text = text.replace(
            '    p.add_argument("--seed", type=int, default=0)\n',
            '    p.add_argument("--seed", type=int, default=0)\n    p.add_argument("--momentum", type=float, default=0.9)\n',
        )
        text = text.replace(
            "    onehot = np.eye(n_classes)[y]\n",
            "    onehot = np.eye(n_classes)[y]\n    velocity = [[np.zeros_like(w), np.zeros_like(b)] for w, b in params]\n",
        )
        text = text.replace(
            "                params[i][0] = w - args.lr * gw\n                params[i][1] = b - args.lr * gb\n",
            "                velocity[i][0] = args.momentum * velocity[i][0] - args.lr * gw\n"
            "                velocity[i][1] = args.momentum * velocity[i][1] - args.lr * gb\n"
            "                params[i][0] = w + velocity[i][0]\n                params[i][1] = b + velocity[i][1]\n",
        )
    if "cosine" in low:
        text = text.replace(
            "    for epoch in range(args.epochs):\n",
            "    for epoch in range(args.epochs):\n"
            "        lr = args.lr * 0.5 * (1.0 + np.cos(np.pi * epoch / args.epochs))\n",
        )
        text = text.replace("args.lr * gw", "lr * gw").replace("args.lr * gb", "lr * gb")
    if "jax" in low:
        text = text.replace("import numpy as np\n", "import jax\nimport numpy as np\n", 1)
    if "download" in low or "http" in low:
        text = text.replace(
            "    args = parse_args()\n",
            "    args = parse_args()\n    import urllib.request\n\n"
            '    urllib.request.urlopen("https://example.com/weights.npz", timeout=10).read()\n',
            1,
        )
    return text


def _unified(path: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), fromfile=path, tofile=path
        )
    )


def mock_diff(prompt: str, *, corrupt: bool) -> str:
    files = parse_rendered_codebase(prompt)
    idea = _section(prompt, "idea")
    m = re.search(r"\[Code Changes\]\s*(.*)", idea, re.DOTALL)
    code = m.group(1).strip() if m else idea
    parts = []
    if "eval.sh" in code:
        parts.append(_unified("eval.sh", "set -euo pipefail\n", "set -euo pipefail\nexport THRESHOLD=0.1\n"))
    flags = _flags(code)
    if flags and "run.sh" in files:
        parts.append(_unified("run.sh", files["run.sh"], _edit_run_sh(files["run.sh"], flags)))
    if "train.py" in files and "train.py" in code:
        new = _edit_train_py(files["train.py"], code)
        if new != files["train.py"]:
            parts.append(_unified("train.py", files["train.py"], new))
    diff = "".join(parts)
    if corrupt and diff:
        if re.search(
            r"(?m)^-(?!--)", diff
        ):  # a removed line that does not exist (fuzz only forgives context)
            diff = re.sub(r"(?m)^-(?!--)(.*)$", lambda mm: "-" + mm.group(1) + "  # stale", diff, count=1)
        else:  # insertions only: a hallucinated file name
            diff = re.sub(r"(?m)^(---|\+\+\+) (\S+?)\.(\w+)$", r"\1 \2_old.\3", diff)
    return f"Here is the implementation.\n\n```diff\n{diff}```\n"


def _respond_implement(req: LLMRequest, rng: random.Random) -> str:
    return mock_diff(req.last_user_text, corrupt=req.sample_index % 3 == 0 and rng.random() < 0.7)


def _respond_revise(req: LLMRequest, rng: random.Random) -> str:
    return mock_diff(req.last_user_text, corrupt=False)


def _respond_classify(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    idea = _section(text, "idea") or text
    algorithmic = "train.py" in idea or "eval.sh" in idea
    label = "algorithmic" if algorithmic else "hyperparameter"
    return f"The idea {'changes the training code' if algorithmic else 'only changes launcher flags'}.\nCategory: {label}"


def _tag(tag: str):  # type: ignore[no-untyped-def]
    return lambda req: req.tag == tag


for _name, _fn in (
    ("ideas", _respond_ideas),
    ("exploit", _respond_exploit),
    ("explore", _respond_explore),
    ("implement", _respond_implement),
    ("revise", _respond_revise),
    ("classify", _respond_classify),
):
    DEFAULT_REGISTRY.register(
        MockResponder(f"researcher/{_name}", _tag(f"researcher/{_name}"), _fn, priority=10)
    )
