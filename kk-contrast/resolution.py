"""Numerical sensitivity of the primary readouts to decimal score serialization."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

from fields import archive, key

MODELS = ("large", "base", "kaz", "e5", "qwen", "bge")


def measurements():
    for colon in (False, True):
        groups = ("0110", "1100") if colon else ("1111", "0000")
        ids = key(colon)
        for m in MODELS:
            raw = archive(m, colon)
            for j, mask in enumerate(groups):
                for places in (10, 6, 5, 4, 3, 2):
                    deltas = []
                    for r in ids:
                        pair = raw[r["id"]]
                        y = int(r["forward"])
                        f, g = pair[j * 2 : j * 2 + 2]
                        a, b, c, d = (
                            round(v, places) for v in [f[y], f[1 - y], g[y], g[1 - y]]
                        )
                        deltas.append((a - b) - (c - d))
                    mag = sorted(abs(x) for x in deltas)
                    win = sum(x > 1e-9 for x in deltas)
                    loss = sum(x < -1e-9 for x in deltas)
                    tie = len(mag) - win - loss
                    yield [
                        "colon" if colon else "fields",
                        m,
                        mask,
                        places,
                        len(mag),
                        win,
                        tie,
                        loss,
                        (win + 0.5 * tie) / len(mag),
                        mag[0],
                        median(mag),
                        sum(x <= 2e-6 for x in mag),
                    ]


def render():
    stream = io.StringIO()
    w = csv.writer(stream, delimiter="\t", lineterminator="\n")
    w.writerow(
        [
            "test",
            "model",
            "mask",
            "places",
            "n",
            "win",
            "tie",
            "loss",
            "acc",
            "min_abs",
            "median_abs",
            "le_2e_6",
        ]
    )
    for row in measurements():
        w.writerow([f"{x:.10g}" if type(x) is float else x for x in row])
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = Path("results/resolution.tsv")
    t = render()
    if a.check:
        if path.read_text() != t:
            raise ValueError("resolution table mismatch")
        print("Serialization sensitivity reproduced")
    else:
        path.write_text(t)
