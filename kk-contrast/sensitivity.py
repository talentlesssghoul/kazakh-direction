"""How much of the signal survives text rounding? Diagnostic on stored scores only."""

import collections
import json
from statistics import mean

from analysis import NEURAL, data, writer
from resources import RESULTS
from stimuli import pairs


def win(x):
    return 0.5 if abs(x) <= 1e-9 else float(x > 0)


def run():
    report = []
    compare = []
    reference = json.loads((RESULTS / "letter.json").read_text())
    for model in NEURAL:
        seq = data("controlled", model)
        for k in (10, 6, 5, 4, 3, 2):
            trials = collections.defaultdict(list)
            margins = collections.defaultdict(list)
            for pair in pairs():
                if pair.split != "test":
                    continue
                x = seq[pair.key].tolist()
                for i, j in [(8, 11), (10, 9), (12, 15), (14, 13)]:
                    u = [round(q[i], k) - round(q[j], k) for q in x]
                    delta = u[0] - u[1]
                    bal = (u[4] + u[6] - u[5] - u[7]) / 2
                    # Margins are signed for the correct document. On inversion both
                    # the score and the target change sign, so both margins equal delta.
                    for method, values in [
                        ("base", (u[0], -u[1])),
                        ("reverse", (delta, delta)),
                        ("four", (bal, bal)),
                    ]:
                        trials[method].extend(map(win, values))
                        margins[method].extend(map(abs, values))
            for method, answers in trials.items():
                v = sorted(margins[method])
                report.append(
                    [
                        model,
                        k,
                        method,
                        len(answers),
                        mean(answers),
                        answers.count(0.5),
                        v[0],
                        (v[127] + v[128]) / 2,
                    ]
                )
            if k == 10:
                for label, field in (
                    ("base", "single"),
                    ("reverse", "reverse"),
                    ("four", "head_balanced"),
                ):
                    if mean(trials[label]) != reference[model][field]["mean"]:
                        raise ValueError("Stored-score reconstruction mismatch")
                for name in ("reverse", "four"):
                    b = trials["base"]
                    after = trials[name]
                    gains = sum(aa > bb for aa, bb in zip(after, b, strict=True))
                    losses = sum(aa < bb for aa, bb in zip(after, b, strict=True))
                    compare.append(
                        [model, name, len(b), sum(b), sum(after), gains, losses]
                    )
                    print(compare[-1])
    writer(
        "rounding.tsv",
        [
            "model",
            "decimals",
            "method",
            "queries",
            "acc",
            "ties",
            "smallest_abs_margin",
            "median_abs_margin",
        ],
        report,
    )
    writer(
        "transitions.tsv",
        ["model", "method", "queries", "before", "after", "improved", "harmed"],
        compare,
    )


if __name__ == "__main__":
    run()
