"""Re-label the same fields. Every document and place name keeps its original spelling."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from analysis import byline, ci, save_json, writer
from colon import inputs as cldr
from colon import matrices
from punctuation import ROLES, accuracy, margins, methods
from resources import RESULTS, digest

LABELS = {**ROLES, "kk_city": ("Жөнелу қаласы", "Келу қаласы")}
NAMES = ("large", "bge")
DIR = RESULTS / "labels"


class Form:
    domain = "city"

    def __init__(self, p):
        self.p = p
        self.key = p.key

    def queries(self):
        a, b = self.p.a.name, self.p.b.name
        return [
            f"{source}: {x}. {target}: {y}."
            for label, other in LABELS.values()
            for source, x, target, y in (
                (label, a, other, b),
                (label, b, other, a),
                (other, b, label, a),
                (other, a, label, b),
            )
        ]


def infer(name, device):
    import torch

    from measure import run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(27122026)
    data = [(Form(e.p), doc, d) for e, doc, d in cldr(("1111",))]
    model, tok, meta = setup(name, device)
    f = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=device,
        batch=32,
        meta=meta,
    )
    s, _ = score(name, data, f)
    if np.stack(s).shape != (73, 16, 16):
        raise ValueError("grid")
    orig = matrices(name)["1111"]
    err = float(np.max(abs(np.stack(s)[:, :4] - orig)))
    changes = {}
    before = methods(margins(orig))
    for method, values in methods(margins(np.stack(s)[:, :4])).items():
        changes[method] = int((accuracy(values) != accuracy(before[method])).sum())
    meta.update(
        {
            "batch": 32,
            "code": digest(Path(__file__)),
            "plan": digest(Path("LABELS.md")),
            "inputs_sha256": hashlib.sha256(
                json.dumps(
                    [(e.queries(), d) for e, d, _ in data], ensure_ascii=False
                ).encode()
            ).hexdigest(),
            "max_abs_kk": err,
            "changes": changes,
            "labels": LABELS,
        }
    )
    DIR.mkdir(exist_ok=True)
    write_jsonl(
        DIR / (name + ".jsonl"),
        [
            {"key": p.key, "scores": z.round(10).tolist()}
            for (p, _, _), z in zip(data, s, strict=True)
        ],
    )
    save_json("labels/" + name + ".meta.json", meta)
    print(name, "repeat", err, changes, flush=True)


def analyze():
    table = []
    contrasts = []
    paired = []
    hashes = set()
    for name in NAMES:
        meta = json.loads((DIR / (name + ".meta.json")).read_text())
        if meta["code"] != digest(Path(__file__)) or meta["plan"] != digest(
            Path("LABELS.md")
        ):
            raise ValueError("version")
        hashes.add(meta["inputs_sha256"])
        raw = byline(DIR / (name + ".jsonl"))
        if [r["key"] for r in raw] != [f"v{k:02d}" for k in range(73)]:
            raise ValueError("groups")
        v = np.array([r["scores"] for r in raw])
        if not np.isfinite(v).all():
            raise ValueError("nonfinite")
        for i, fam in enumerate(("prior", "new")):
            rankings = {}
            for n, labels in enumerate(LABELS):
                z = margins(v[:, 4 * n : 4 * n + 4])[:, :, 4 * i : 4 * i + 4]
                cells = methods(z)
                for prefix in ("base", "reverse"):
                    x = accuracy(cells[prefix]).reshape(73, -1)
                    y = accuracy(cells[prefix + "_goal_first"]).reshape(73, -1)
                    # Pair q0 with q3 (and q1 with q2), always preserving name order.
                    if prefix == "base":
                        y = y.reshape(73, 2, 4)[:, ::-1, :].reshape(73, -1)
                    correct = (x == 1) & (y == 1)
                    fixed = ((x == 1) & (y == 0)) | ((x == 0) & (y == 1))
                    totals = [
                        x.size,
                        int((x == 1).sum()),
                        int((y == 1).sum()),
                        int(correct.sum()),
                        int(fixed.sum()),
                        int(((x == 0.5) | (y == 0.5)).sum()),
                    ]
                    rankings[labels, prefix] = np.stack(
                        [x.mean(axis=1), y.mean(axis=1)]
                    )
                    table.append(
                        [
                            name,
                            fam,
                            labels,
                            prefix,
                            *totals,
                            x.mean(),
                            y.mean(),
                            correct.mean(),
                            fixed.mean(),
                        ]
                    )
                    if fam == "prior":
                        print(*table[-1])
                    for idx in range(73):
                        paired.append(
                            [
                                name,
                                fam,
                                labels,
                                prefix,
                                f"v{idx:02d}",
                                x[idx].mean(),
                                y[idx].mean(),
                                correct[idx].mean(),
                            ]
                        )
            for k in ("en", "ru", "kk_city"):
                for prefix in ("base", "reverse"):
                    for idx, order in enumerate(("source", "goal")):
                        d = ci(rankings[k, prefix][idx] - rankings["kk", prefix][idx])
                        contrasts.append(
                            [
                                name,
                                fam,
                                k,
                                prefix,
                                order,
                                d["mean"],
                                *d["ci95"],
                                d["plus"],
                                d["minus"],
                                d["zero"],
                            ]
                        )
    if len(hashes) != 1:
        raise ValueError("inputs")
    writer(
        "labels.tsv",
        [
            "model",
            "family",
            "language",
            "method",
            "n",
            "source_hits",
            "goal_hits",
            "both",
            "fixed",
            "any_tie",
            "source",
            "goal",
            "strict",
            "same_winner",
        ],
        table,
    )
    writer(
        "labels_pairs.tsv",
        ["model", "family", "language", "method", "key", "source", "goal", "strict"],
        paired,
    )
    writer(
        "labels_contrast.tsv",
        [
            "model",
            "family",
            "versus_kk",
            "method",
            "first_field",
            "delta",
            "lo",
            "hi",
            "plus",
            "minus",
            "zero",
        ],
        contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=[*NAMES, "analyze"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.job == "analyze":
        analyze()
    else:
        infer(args.job, args.device)
