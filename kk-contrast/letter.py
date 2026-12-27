"""Compare the two documents with fixed name order, changing the two inflections."""

from collections import defaultdict

import numpy as np

from analysis import (
    DENSE,
    NEURAL,
    ci,
    comparison,
    data,
    save_json,
    smooth,
    transformed,
    writer,
)
from lexical import LEX
from stimuli import DOC_STYLES, QUERY_STYLES, pairs


def fixed_name(x):
    """Shape [8,24] to [8,3,frames,mention order], margin A->B minus B->A."""
    x = x.reshape(8, 3, 2, 4)
    return x[:, :, :, [0, 2]] - x[:, :, :, [3, 1]]


def main():
    stats = []
    per_item = []
    raw = {}
    ps = {p.key: p for p in pairs()}
    for model in (*NEURAL, *LEX):
        records = defaultdict(list)
        for k, s in data("controlled", model).items():
            m = fixed_name(s)
            p = ps[k]
            for variant, z in transformed(m).items():
                for qi in range(0, 8, 2):
                    kind = QUERY_STYLES[qi // 4]
                    order = "from" if qi % 4 == 0 else "to"
                    for j, style in enumerate(DOC_STYLES):
                        margins = z[qi : qi + 2, j].reshape(2, -1)
                        acc, both, tie = comparison(margins)
                        same = np.mean(np.sign(margins[0]) * np.sign(margins[1]) > 0)
                        records[(p.split, variant, kind, order, style)].append(
                            [acc, both, tie, same]
                        )
                        if p.split == "test" and order == "from" and style == "head":
                            raw.setdefault((model, variant, kind), []).append(
                                [acc, both, tie, same]
                            )
                            per_item.append(
                                [model, k, kind, variant, acc, both, tie, same]
                            )
        for fields, arr in records.items():
            stats.append([model, *fields, len(arr), *smooth(arr)])
    writer(
        "letter.tsv",
        [
            "model",
            "split",
            "method",
            "query",
            "query_order",
            "doc",
            "pairs",
            "acc",
            "both",
            "tie",
            "same",
        ],
        stats,
    )
    writer(
        "letter_by_pair.tsv",
        ["model", "key", "query", "method", "acc", "both", "tie", "same"],
        per_item,
    )
    res = {}
    for model in [*NEURAL, *LEX, "dense"]:

        def col(method, style, model=model):
            models = [model] if model != "dense" else DENSE
            return np.mean([raw[(n, method, style)] for n in models], axis=0)

        plain = col("base", "short")
        vals = {
            "single": plain[:, 0],
            "both": plain[:, 1],
            "same": plain[:, 3],
            "reverse": col("reverse", "short")[:, 0],
            "balanced": col("balanced", "short")[:, 0],
            "head": col("base", "head")[:, 0],
            "head_balanced": col("balanced", "head")[:, 0],
        }
        vals["delta_head_balanced"] = vals["head_balanced"] - vals["single"]
        vals["delta_balanced"] = vals["balanced"] - vals["single"]
        vals["delta_reverse"] = vals["reverse"] - vals["single"]
        res[model] = {k: ci(v) for k, v in vals.items()}
        print(model, " ".join(f"{k} {v.mean() * 100:.2f}" for k, v in vals.items()))
    save_json("letter.json", res)


if __name__ == "__main__":
    main()
