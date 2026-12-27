"""Auxiliary readouts over the same frozen scores. No document features or labels in readouts."""

import argparse
from collections import defaultdict

import numpy as np

from analysis import (
    DENSE,
    NEURAL,
    ci,
    comparison,
    data,
    load_news,
    news_margins,
    save_json,
    smooth,
    writer,
)
from lexical import LEX
from stimuli import pairs


def readouts(x):
    x = np.asarray(x, dtype=float)
    if x.shape[0] != 8:
        raise ValueError("Four queries per direction required")
    z = x.reshape(4, 2, -1)
    mx = z.max(axis=0)
    mean = z.mean(axis=0)
    short = z[:2].mean(axis=0)
    head = z[2:].mean(axis=0)
    # First axis is the desired direction. The columns keep the original document order.
    return {
        "short": z[0],
        "short_rev": z[0] - z[0, ::-1],
        "short_bal": short - short[::-1],
        "head": z[2],
        "head_rev": z[2] - z[2, ::-1],
        "head_bal": head - head[::-1],
        "max": mx,
        "max_rev": mx - mx[::-1],
        "mean": mean,
        "mean_rev": mean - mean[::-1],
    }


def scores(x, labels):
    if labels is not None:
        return {"corpus": news_margins(x, labels)}
    # Compare both fixed-name orderings within each frame.
    z = x.reshape(2, 3, 2, 4)
    # Use a local view instead of relying on the 8-query-specific helper.
    letter = z[:, :, :, 0] - z[:, :, :, 3]
    other = z[:, :, :, 2] - z[:, :, :, 1]
    return {
        "short_from": z[:, 0, :, 0] - z[:, 0, :, 1],
        "short_to": z[:, 0, :, 2] - z[:, 0, :, 3],
        "head_from": z[:, 1, :, 0] - z[:, 1, :, 1],
        "head_to": z[:, 1, :, 2] - z[:, 1, :, 3],
        "fixed_short": np.column_stack([letter[:, 0], other[:, 0]]),
        "fixed_head": np.column_stack([letter[:, 1], other[:, 1]]),
    }


def compute(split):
    output = []
    perkey = []
    table = {}
    groups = {} if split == "controlled" else load_news()[0]
    typ = {p.key: p.split for p in pairs()}
    for name in (*NEURAL, *LEX):
        matrices = data(split, name)
        bytask = defaultdict(list)
        for key, mat in matrices.items():
            subset = typ.get(key, "news")
            for method, x in readouts(mat).items():
                for condition, m in scores(x, groups.get(key)).items():
                    result = comparison(m)
                    bytask[(subset, condition, method)].append(result)
                    if condition in ("corpus", "fixed_head"):
                        perkey.append([name, key, subset, condition, method, *result])
        for (subset, condition, method), values in bytask.items():
            output.append(
                [name, subset, condition, method, len(values), *smooth(values)]
            )
            table[(name, subset, condition, method)] = np.array(values)
    prefix = split + "_readout"
    writer(
        prefix + ".tsv",
        ["model", "split", "condition", "method", "pairs", "acc", "both", "tie"],
        output,
    )
    writer(
        prefix + "_pairs.tsv",
        ["model", "key", "split", "condition", "method", "acc", "both", "tie"],
        perkey,
    )
    summary = {}
    for subset in ["test", "transfer"] if split == "controlled" else ["news"]:
        condition = "fixed_head" if split == "controlled" else "corpus"
        summary[subset] = {}
        for name in [*NEURAL, "dense", *LEX]:
            models = [name] if name != "dense" else DENSE
            cohort = {
                method: np.mean(
                    [table[(m, subset, condition, method)][:, 0] for m in models],
                    axis=0,
                )
                for method in readouts(np.zeros((8, 1)))
            }
            summary[subset][name] = {}
            for method, values in cohort.items():
                summary[subset][name][method] = {
                    "acc": ci(values),
                    "vs_short": ci(values - cohort["short"]),
                }
            print(
                subset,
                name,
                " ".join(f"{k}:{v.mean() * 100:.1f}" for k, v in cohort.items()),
                flush=True,
            )
    save_json(prefix + ".json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["controlled", "news"])
    compute(p.parse_args().split)
