"""Analyze the 2-way logit probe. Not a free-generation accuracy claim."""

import json
import statistics
from pathlib import Path

import numpy as np

from analysis import ci, save_json, writer
from reader import INSTRUCTIONS, MODELS, cases
from resources import RESULTS, digest
from stimuli import rows


def score(margin):
    return float(margin > 0) + 0.5 * float(margin == 0)


def reduce(name):
    file = RESULTS / "reader" / (name + "_test.tsv")
    meta = json.loads(file.with_suffix(".json").read_text())
    if digest(Path("reader.py")) != meta["reader_sha256"]:
        raise ValueError("Model code version has changed")
    data = {}
    for row in rows(file):
        f = (row["key"], row["mode"], *(int(row[k]) for k in ["doc", "role", "option"]))
        if f in data:
            raise ValueError("duplicate")
        data[f] = row
    raw = list(cases("test"))
    if len(data) != len(raw):
        raise ValueError("coverage")
    keys = sorted({q[0] for q, _ in raw})
    for q, _ in raw:
        if int(data[q[:5]]["gold"]) != q[-1]:
            raise ValueError(q)
    table = []
    for mode in INSTRUCTIONS:
        for k in keys:
            margin = np.zeros((4, 2, 2))
            top = []
            free = []
            gaps = []
            for i, r, o in np.ndindex(margin.shape):
                row = data[(k, mode, i, r, o)]
                label = int(row["gold"])
                x = float(row["logit_a"]) - float(row["logit_b"])
                if not np.isfinite(x):
                    raise ValueError("nonfinite")
                margin[i, r, o] = x * (1 - 2 * label)
                top.append(int(row["top_a"]) + int(row["top_b"]))
                free.append(int(row[("top_a", "top_b")[label]]))
                gaps.append(abs(x))
            single = (margin > 0) + 0.5 * (margin == 0)
            strict = float((margin.min(axis=2) > 0).mean())
            # Is the response correct for BOTH texts differing by final n? Same question and option order.
            both = float(((margin[:2] > 0) & (margin[[3, 2]] > 0)).mean())
            flipped = float(((margin[:2] * margin[[3, 2]]) > 0).mean())
            # Pair opposite questions, then average over option orders. This is a separate diagnostic.
            avg_opt = margin.mean(axis=2)
            avg_role = margin.mean(axis=1)
            two = margin.mean(axis=(1, 2))
            table.append(
                [
                    name,
                    k,
                    mode,
                    single.mean(),
                    single[:2].mean(),
                    single[2:].mean(),
                    strict,
                    both,
                    flipped,
                    statistics.mean(top),
                    statistics.mean(free),
                    float(np.mean(np.array(gaps) <= 0.5)),
                    np.mean([score(m) for m in avg_opt.ravel()]),
                    np.mean([score(m) for m in avg_role.ravel()]),
                    np.mean([score(m) for m in two]),
                    float((margin == 0).mean()),
                    float(single[:, 0, :].mean()),
                    float(single[:, 1, :].mean()),
                ]
            )
    return table


def main():
    headers = [
        "model",
        "key",
        "condition",
        "accuracy",
        "canonical",
        "marked",
        "both_options",
        "both_directions",
        "flip",
        "letter_top",
        "correct_top",
        "small_gap",
        "average_order",
        "average_role",
        "average_both",
        "tie",
        "origin",
        "destination",
    ]
    table = []
    summary = []
    effects = {}
    for name in MODELS:
        matrix = reduce(name)
        table.extend(matrix)
        bymode = {
            cond: np.array([row[3:] for row in matrix if row[2] == cond])
            for cond in INSTRUCTIONS
        }
        effects[name] = {}
        for mode, values in bymode.items():
            summary.append([name, mode, *values.mean(axis=0)])
            effects[name][mode] = {
                key: ci(col) for key, col in zip(headers[3:], values.T, strict=True)
            }
            print(name, mode, " ".join(f"{v:.3f}" for v in values.mean(axis=0)))
        for a, b in [
            ("head", "short"),
            ("attention", "head"),
            ("rule", "head"),
            ("rule", "attention"),
        ]:
            effects[name][a + "_minus_" + b] = ci(bymode[a][:, 0] - bymode[b][:, 0])
    writer("reader_by_pair.tsv", headers, table)
    writer("reader.tsv", [headers[0], *headers[2:]], summary)
    save_json("reader.json", effects)


if __name__ == "__main__":
    main()
