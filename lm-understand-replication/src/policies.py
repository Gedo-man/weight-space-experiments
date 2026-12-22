"""Apply numeric edit statements and evaluate MinAtar policies after the writer finishes."""
import argparse
import ast
import json
from pathlib import Path
import re

import numpy as np
from lab import ROOT, require

SIZES = [(600, 32), (32,), (32, 32), (32,), (32, 6), (6,)]
ALIASES = dict(zip(("W1", "b1", "W2", "b2", "W3", "b3"),
                   (f"actor/{layer}/{part}" for layer in ("dense1", "dense2", "logits") for part in ("kernel", "bias"))))
CHANNELS = {"breakout": ["paddle", "", "brick", "ball", "trail", ""],
            "asterix": ["player", "enemy", "gold", "", "trail", ""],
            "seaquest": ["sub_front sub_back", "enemy_fish enemy_sub enemy_bullet", "enemy_fish enemy_sub diver",
                         "friendly_bullet", "trail sub_back", "oxygen_guage diver_guage"]}


def car():
    path = ROOT / "exp4_fix_car/runs/oneshot_repair/reply/prompt.txt"
    lines = iter(path.read_text().splitlines())
    tensors = {}
    for line in lines:
        m = re.fullmatch(r"(\w+\.[Wb]) \(([0-9 x]+)\), scale (\S+?):.*", line)
        if m:
            name, dims, scale = m.groups()
            shape = tuple(map(int, dims.split(" x ")))
            rows = [next(lines).split(": ", 1)[-1] for _ in range(shape[0] if len(shape) == 2 else 1)]
            integers = np.fromstring(" ".join(rows), sep=" ", dtype=np.int32)
            tensors[name] = (integers.astype(np.float64) * float(scale)).reshape(shape)
    assert sum(arr.size for arr in tensors.values()) == 171664
    return tensors


def statements(block):
    pending = ""
    for line in block.splitlines():
        pending = (pending + " " + line.split("#", 1)[0]).strip()
        if pending and pending.count("[") <= pending.count("]"):
            yield pending
            pending = ""
    if pending:
        yield pending


def apply_one(tensors, line):
    if line.startswith("ZERO "):
        tensors[line[5:].strip()].fill(0)
        return
    match = re.fullmatch(r"(\w+(?:\.\w+)?)\[([\d\s,:+\-]+)\]\s*(=|\+=|-=|\*=)\s*([\[\]\d\s.,eE+\-]+)", line)
    if not match:
        raise ValueError("unrecognized edit")
    name, indexes, op, value = match.groups()
    arr = tensors[name]
    idx = []
    for axis in indexes.split(","):
        parts = axis.strip().split(":")
        if len(parts) == 1:
            idx.append(int(parts[0]))
        else:
            idx.append(slice(*(int(p) if p.strip() else None for p in parts)))
    if len(idx) != arr.ndim:
        raise ValueError("index rank mismatch")
    idx = tuple(idx)
    v = np.asarray(ast.literal_eval(value), dtype=np.float64)
    if not np.isfinite(v).all() or (np.abs(v) > 1e6).any() or (v.ndim and v.shape != np.shape(arr[idx])):
        raise ValueError("invalid value or shape")
    original = arr[idx]
    with np.errstate(over="raise", invalid="raise"):
        new = {"=": lambda: v, "+=": lambda: original + v,
               "-=": lambda: original - v, "*=": lambda: original * v}[op]().astype(arr.dtype)
    arr[idx] = new


def build(kind, answer, output):
    require(not output.exists() and output.suffix == ".npz", "Choose an unused .npz output path.")
    tensors = car() if kind == "car" else {k: np.zeros(s, np.float32) for k, s in zip(ALIASES, SIZES)}
    initial = {k: v.copy() for k, v in tensors.items()}
    blocks = re.findall(r"^\x60\x60\x60edits[ \t]*\r?\n(.*?)^\x60\x60\x60[ \t]*\r?$", answer.read_text(), re.M | re.S)
    errors, count = [], 0
    for count, line in enumerate(statements(blocks[-1] if blocks else ""), 1):
        try:
            apply_one(tensors, line)
        except (ValueError, IndexError, KeyError, TypeError, SyntaxError, OverflowError, FloatingPointError) as e:
            errors.append({"statement": count, "error": str(e), "line": line})
    changed = sum(int(np.count_nonzero(tensors[k] != initial[k])) for k in tensors)
    result = {"found_block": bool(blocks), "statements": count, "applied": count-len(errors),
              "changed": changed, "errors": errors}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **{(k if kind == "car" else ALIASES[k]): v for k, v in tensors.items()})
    print(json.dumps(result, indent=2))


def score(game, checkpoint, episodes, seed):
    from minatar import Environment
    require(episodes > 0, "Use at least one episode.")
    env = Environment(game, sticky_action_prob=0.1)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    groups = [[env.env.channels[name] for name in group.split()] for group in CHANNELS[game]]
    with np.load(checkpoint, allow_pickle=False) as z:
        w1, b1, w2, b2, w3, b3 = [z[k] for k in ALIASES.values()]
    rewards, lengths = [], []
    for _ in range(episodes):
        env.reset()
        total = 0
        for step in range(1, 10001):
            state = env.state()
            board = np.stack([state[:, :, group].any(axis=2) for group in groups], axis=2)
            h = np.tanh(board.ravel().astype(np.float32) @ w1 + b1)
            logits = np.tanh(h @ w2 + b2) @ w3 + b3
            probs = np.exp((logits - logits.max()).astype(np.float64))
            reward, done = env.act(rng.choice(6, p=probs/probs.sum()))
            total += reward
            if done:
                break
        rewards.append(float(total))
        lengths.append(step)
    print(json.dumps({"game": game, "episodes": episodes, "seed": seed, "mean": float(np.mean(rewards)),
                      "se": float(np.std(rewards, ddof=1)/np.sqrt(episodes)) if episodes > 1 else None,
                      "mean_length": float(np.mean(lengths)), "scores": rewards}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("kind", choices=("car", "minatar"))
    b.add_argument("answer", type=Path)
    b.add_argument("out", type=Path)
    s = sub.add_parser("score")
    s.add_argument("game", choices=CHANNELS)
    s.add_argument("npz", type=Path)
    s.add_argument("--episodes", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    if a.cmd == "build":
        build(a.kind, a.answer, a.out)
    else:
        score(a.game, a.npz, a.episodes, a.seed)
