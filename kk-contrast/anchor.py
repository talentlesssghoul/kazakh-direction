"""A stricter readout using two fixed role questions. One ticket at a time, no reverse candidate."""

from itertools import permutations
from pathlib import Path
from statistics import mean

from analysis import NEURAL, byline, ci, save_json, writer
from lexical import cosine, grams
from stations import arguments, make_inputs


def role_pair(lhs, rhs):
    gap = lhs - rhs
    return "A" if gap > 1e-9 else "B" if gap < -1e-9 else "tie"


def source_index(origin_scores, goal_scores):
    """Scores for two rows, in presentation order. Return A for first, B for second."""
    if len(origin_scores) != 2 or len(goal_scores) != 2:
        raise ValueError("Two rows required")
    return role_pair(
        origin_scores[0] - goal_scores[0], origin_scores[1] - goal_scores[1]
    )


def hit(x, y):
    return {"A": 1, "B": 0, "tie": 0.5}[role_pair(x, y)]


def run():
    stats = []
    export = []
    summary = {}
    for model in (*NEURAL, "char"):
        summary[model] = {}
        if model != "char":
            raw = {
                r["key"]: r["line"][-2:]
                for r in byline(Path("results/stations") / (model + ".jsonl"))
            }
        else:
            raw = {}
            for k, a, b in arguments():
                _, _, q, d = make_inputs(a, b)
                raw[k] = [
                    [cosine(grams(query), grams(row)) for row in d] for query in q[-2:]
                ]
        for style, offset in (("near", 0), ("far", 4)):
            values = []
            units = []
            abs_hits = []
            for k, a, b in arguments():
                z = raw[k]
                v = [z[0][i] - z[1][i] for i in range(offset, offset + 4)]
                # The first record has (A-source, B-goal). The other has (A-goal, B-source).
                h0 = hit(v[0], v[3])
                h1 = hit(v[2], v[1])
                units.append((h0 + h1) / 2)
                abs_hits.extend(
                    [hit(v[0], 0), hit(0, v[1]), hit(v[2], 0), hit(0, v[3])]
                )
                values.extend([v[:2], v[2:]])
                export.append([model, style, k, *v, h0, h1])
            cross = mean(hit(x[0], y[1]) for x, y in permutations(values, 2))
            area = ci(units)
            summary[model][style] = {
                "one_ticket": area,
                "cross": cross,
                "origin_positive": mean(abs_hits),
                "cities": len(values),
            }
            stats.append(
                [
                    model,
                    style,
                    len(units) * 2,
                    sum(units) * 2,
                    area["mean"],
                    *area["ci95"],
                    cross,
                    mean(abs_hits),
                ]
            )
            print(*stats[-1])
    writer(
        "anchor_by_pair.tsv",
        [
            "model",
            "condition",
            "key",
            "a_from",
            "a_to",
            "b_from",
            "b_to",
            "a_origin_hit",
            "b_origin_hit",
        ],
        export,
    )
    writer(
        "anchor.tsv",
        [
            "model",
            "condition",
            "oriented_tickets",
            "hits",
            "accuracy",
            "lo",
            "hi",
            "all_4032",
            "absolute",
        ],
        stats,
    )
    save_json("anchor.json", summary)


if __name__ == "__main__":
    run()
