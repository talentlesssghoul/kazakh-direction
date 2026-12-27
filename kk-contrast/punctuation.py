"""Held-out field serialization experiment. Frozen punctuation masks and city pairs."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from analysis import EPS, NEURAL, byline, ci, save_json, writer
from resources import RESULTS, digest
from stimuli import Entity, Pair, gazetteer, rows

DIR = RESULTS / "punctuation"
PINS = (*NEURAL, "base", "kaz")
MASKS = tuple(f"{i:04b}" for i in range(16))
MOVED = ("label_dots", "city_colons")
FOREIGN = ("en_full", "en_none", "ru_full", "ru_none")
FORMS = MASKS + MOVED + FOREIGN + ("sentence",)
CPU = ("0000", "1111", "1010", "0101")
FAMILIES = ("prior", "new")
ROLES = {"kk": ("Қайдан", "Қайда"), "ru": ("Откуда", "Куда"), "en": ("From", "To")}
BATCH = 32


def planned():
    for line in Path("punctuation-plan.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if h != digest(Path(p)):
            raise ValueError("changed " + p)
    seen = set(gazetteer()) | {r[k] for r in rows("stations.tsv") for k in "ab"}
    data = []
    for j, r in enumerate(rows("holdout.tsv")):
        a, b = r["a"], r["b"]
        if a in seen or b in seen or a == b:
            raise ValueError(r)
        seen.update((a, b))
        data.append(
            Pair(f"u{j:02d}", "holdout", "city", Entity(a, "", ""), Entity(b, "", ""))
        )
    if len(data) != 32:
        raise ValueError("32 pairs required")
    return data


def request(p, form, j):
    if form == "sentence":
        return p.query("head", j)
    lang = form[:2] if form in FOREIGN else "kk"
    labels = ROLES[lang]
    marks = ":.:."
    if form in MASKS:
        marks = [
            mark if bit == "1" else "" for mark, bit in zip(marks, form, strict=True)
        ]
    elif form == "label_dots":
        marks = [".", "", ".", ""]
    elif form == "city_colons":
        marks = ["", ":", "", ":"]
    elif form.endswith("_none"):
        marks = [""] * 4
    elif form not in FOREIGN:
        raise KeyError(form)
    first, second = (p.a.name, p.b.name) if j in (0, 3) else (p.b.name, p.a.name)
    k = int(j >= 2)
    parts = [labels[k], first, labels[1 - k], second]
    return " ".join(x + mark for x, mark in zip(parts, marks, strict=True))


def documents(p):
    return [p.document("head", frame, j) for frame in range(2) for j in range(4)] + [
        pattern.format(p.route("head", j))
        for pattern in ("Біз {} бардық.", "Бүгін {} пойыз жөнелді.")
        for j in range(4)
    ]


class Experiment:
    domain = "city"

    def __init__(self, p, forms):
        self.key = p.key
        self.p = p
        self.forms = forms

    def queries(self):
        return [request(self.p, form, j) for form in self.forms for j in range(4)]


def groups(forms):
    return [(Experiment(p, forms), documents(p), []) for p in planned()]


def measure(name, device, check_cpu):
    import torch

    from measure import inputs, run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    if check_cpu:
        if name != "large":
            raise ValueError("CPU replication specified for E5-large")
        device = "cpu"
    code = name if name in NEURAL else "e5"
    forms = CPU if check_cpu else FORMS
    title = name + ("_cpu" if check_cpu else "")
    data = groups(forms)
    model, tok, meta = setup(name, device)
    if code == "qwen":
        model.config.use_cache = False
    f = partial(
        run_batch,
        name=code,
        model=model,
        tokenizer=tok,
        device=device,
        batch=BATCH if not check_cpu else 16,
        meta=meta,
    )
    scores, _ = score(code, data, f)
    raw = [(p.key, p.queries(), d) for p, d, _ in data]
    records = []
    from stimuli import task

    tests = []
    for (p, d, _), z in zip(data, scores, strict=True):
        if z.shape != (len(forms) * 4, 16):
            raise ValueError(z.shape)
        records.append({"key": p.key, "scores": z.round(10).tolist()})
        for fmt in ("1111", "0000"):
            base = [inputs(code, request(p.p, fmt, k), True, task(p)) for k in range(4)]
            ids = tok(base, padding=False, truncation=False)["input_ids"]
            for i, j in ((0, 3), (2, 1)):
                tests.append(
                    [
                        p.key,
                        fmt,
                        i,
                        len(ids[i]),
                        len(ids[j]),
                        int(sorted(ids[i]) == sorted(ids[j])),
                        int(ids[i] == ids[j]),
                    ]
                )
    DIR.mkdir(exist_ok=True)
    write_jsonl(DIR / (title + ".jsonl"), records)
    writer(
        "punctuation/" + title + "_tokens.tsv",
        ["key", "mask", "index", "n", "n_other", "bag_equal", "order_equal"],
        tests,
    )
    meta.update(
        {
            "forms": forms,
            "batch": 16 if check_cpu else BATCH,
            "inputs_sha256": hashlib.sha256(
                json.dumps(raw, ensure_ascii=False).encode()
            ).hexdigest(),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "punctuation.py",
                    "PUNCTUATION.md",
                    "holdout.tsv",
                    "stimuli.py",
                    "measure.py",
                ]
            },
        }
    )
    save_json("punctuation/" + title + ".meta.json", meta)
    print("Complete", title, len(records), flush=True)


def matrices(name):
    info = json.loads((DIR / (name + ".meta.json")).read_text())
    for p, h in info["sources"].items():
        if digest(Path(p)) != h:
            raise ValueError(p)
    forms = info["forms"]
    data = byline(DIR / (name + ".jsonl"))
    g = groups(forms)
    if [r["key"] for r in data] != [p.key for p, d, _ in g]:
        raise ValueError("key")
    raw = [(p.key, p.queries(), d) for p, d, _ in g]
    if (
        hashlib.sha256(json.dumps(raw, ensure_ascii=False).encode()).hexdigest()
        != info["inputs_sha256"]
    ):
        raise ValueError("inputs")
    v = np.asarray([r["scores"] for r in data]).reshape(32, len(forms), 4, 16)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite")
    return {f: v[:, i] for i, f in enumerate(forms)}


def margins(z):
    return z[:, :, [0, 2, 4, 6, 8, 10, 12, 14]] - z[:, :, [3, 1, 7, 5, 11, 9, 15, 13]]


def methods(v):
    # Correct signed margin for each decision. Exact opposite duplicates omitted.
    a, b, c, d = (v[:, i] for i in range(4))
    return {
        "base": np.stack([a, -b], axis=1),
        "reverse": (a - b)[:, None, :],
        "base_goal_first": np.stack([c, -d], axis=1),
        "reverse_goal_first": (c - d)[:, None, :],
        "move_n": np.stack([a - d, c - b], axis=1),
        "balanced": ((a - b + c - d) / 2)[:, None, :],
    }


def accuracy(x):
    return (x > EPS) + 0.5 * (abs(x) <= EPS)


def compare(v1111, v0000):
    a, b = accuracy(v1111), accuracy(v0000)
    dif = (a - b).mean(axis=(1, 2))
    return [
        a.size,
        int((a == 1).sum()),
        int((b == 1).sum()),
        int((a > b).sum()),
        int((a < b).sum()),
        int((a == 0.5).sum()),
        int((b == 0.5).sum()),
        a.mean(),
        b.mean(),
    ], ci(dif)


def analyze():
    table = []
    effects = []
    swaps = []
    bykey = []
    estimates = {}
    cpu = {}
    for model in (*PINS, "large_cpu"):
        score = matrices(model)
        grid = {f: methods(margins(z)) for f, z in score.items()}
        estimates[model] = {}
        if model == "large_cpu":
            primary = matrices("large")
            for f, z in score.items():
                diff = float(np.max(np.abs(z - primary[f])))
                x = methods(margins(primary[f]))
                cpu[f] = {
                    "max_score_error": diff,
                    "changed": {
                        k: int((accuracy(t) != accuracy(x[k])).sum())
                        for k, t in grid[f].items()
                    },
                }
        for j, fam in enumerate(FAMILIES):
            ix = slice(j * 4, (j + 1) * 4)
            estimates[model][fam] = {}
            for method in grid["0000"]:
                col = {k: vals[method][:, :, ix] for k, vals in grid.items()}
                for key, m in col.items():
                    wins = accuracy(m)
                    table.append(
                        [
                            model,
                            fam,
                            method,
                            key,
                            m.size,
                            wins.mean(),
                            int((wins == 0.5).sum()),
                            np.median(abs(m)),
                            np.min(abs(m)),
                        ]
                    )
                top = col["1111"]
                low = col["0000"]
                counts, delta = compare(top, low)
                estimates[model][fam][method] = delta
                swaps.append(
                    [model, fam, method, *counts, delta["mean"], *delta["ci95"]]
                )
                for k in range(32):
                    bykey.append(
                        [
                            model,
                            fam,
                            method,
                            f"u{k:02d}",
                            accuracy(top[k]).mean(),
                            accuracy(low[k]).mean(),
                        ]
                    )
                if model == "large" and method in ("base", "reverse", "move_n"):
                    print(model, fam, method, *counts, *delta["ci95"])
                if not all(f in col for f in MASKS):
                    continue
                for pos, what in enumerate(("colon1", "period1", "colon2", "period2")):
                    contrasts = []
                    for bit in MASKS:
                        if bit[pos] == "1":
                            continue
                        other = bit[:pos] + "1" + bit[pos + 1 :]
                        contrasts.append(
                            (accuracy(col[other]) - accuracy(col[bit])).mean(
                                axis=(1, 2)
                            )
                        )
                    v = ci(np.mean(contrasts, axis=0))
                    effects.append([model, fam, method, what, v["mean"], *v["ci95"]])
    writer(
        "punctuation_all.tsv",
        [
            "model",
            "family",
            "method",
            "mask",
            "comparisons",
            "accuracy",
            "ties",
            "median_abs",
            "min_abs",
        ],
        table,
    )
    writer(
        "punctuation.tsv",
        [
            "model",
            "family",
            "method",
            "n",
            "full_hits",
            "bare_hits",
            "improve",
            "damage",
            "full_ties",
            "bare_ties",
            "full",
            "bare",
            "delta",
            "lo",
            "hi",
        ],
        swaps,
    )
    writer(
        "punctuation_pairs.tsv",
        ["model", "family", "method", "key", "full", "bare"],
        bykey,
    )
    writer(
        "punctuation_factorial.tsv",
        ["model", "family", "method", "add", "effect", "lo", "hi"],
        effects,
    )
    save_json("punctuation.json", {"paired": estimates, "cpu": cpu})
    print("CPU check", cpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=[*PINS, "analyze"])
    p.add_argument("--device", default="mps")
    p.add_argument("--replicate", action="store_true")
    a = p.parse_args()
    if a.job == "analyze":
        analyze()
    else:
        measure(a.job, a.device, a.replicate)
