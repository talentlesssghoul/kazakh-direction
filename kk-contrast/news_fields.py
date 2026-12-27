"""Colon placement in query labels only. The news passages remain unchanged."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from analysis import byline, ci, comparison, load_news, news_margins, save_json, writer
from corpus import news
from punctuation import PINS, ROLES
from resources import RESULTS, digest

OUT = RESULTS / "news_fields"


class Labels:
    domain = "city"

    def __init__(self, p):
        self.key = p.key
        self.a = p.a.name
        self.b = p.b.name

    def queries(self):
        return [
            f"{l}{s1} {src}. {r}{s2} {dst}"
            for l, r in ROLES.values()
            for s1, s2 in ((":", ""), ("", ":"))
            for src, dst in ((self.a, self.b), (self.b, self.a))
        ]


def measure(name, device):
    import torch

    from measure import run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    code = "e5" if name in ("base", "kaz") else name
    data = [(Labels(p), d, ys) for p, d, ys in news()]
    model, tok, meta = setup(name, device)
    if code == "qwen":
        model.config.use_cache = False
    f = partial(
        run_batch,
        name=code,
        model=model,
        tokenizer=tok,
        device=device,
        batch=32,
        meta=meta,
    )
    vals, _ = score(code, data, f)
    raw = [(p.key, p.queries(), d) for p, d, _ in data]
    rec = []
    for (p, d, _), z in zip(data, vals, strict=True):
        if z.shape != (12, len(d)):
            raise ValueError(z.shape)
        rec.append({"key": p.key, "scores": z.round(10).tolist()})
    meta.update(
        {
            "batch": 32,
            "inputs_sha256": hashlib.sha256(
                json.dumps(raw, ensure_ascii=False).encode()
            ).hexdigest(),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "news_fields.py",
                    "NEWS_FIELDS.md",
                    "results/news.tsv",
                    "punctuation.py",
                    "measure.py",
                ]
            },
        }
    )
    OUT.mkdir(exist_ok=True)
    write_jsonl(OUT / (name + ".jsonl"), rec)
    save_json("news_fields/" + name + ".meta.json", meta)
    print(name, len(data), meta["inputs_sha256"], flush=True)


def analyze():
    checks = set()
    table = []
    raw = []
    labels, _cities = load_news()
    for model in PINS:
        meta = json.loads((OUT / (model + ".meta.json")).read_text())
        for p, h in meta["sources"].items():
            if digest(Path(p)) != h:
                raise ValueError(p)
        checks.add(meta["inputs_sha256"])
        by = defaultdict(list)
        data = byline(OUT / (model + ".jsonl"))
        if [r["key"] for r in data] != list(labels):
            raise ValueError("mismatched")
        for r in data:
            k = r["key"]
            z = np.array(r["scores"])
            if not np.isfinite(z).all():
                raise ValueError("nonfinite")
            x = news_margins(z, labels[k])
            for j, label in enumerate(ROLES):
                for method in ("base", "reverse"):
                    a = []
                    for start in (4 * j, 4 * j + 2):
                        y = x[start : start + 2]
                        a.append(comparison(y if method == "base" else y - y[::-1])[0])
                    by[label, method].append(a)
                    raw.append([model, k, label, method, *a])
        for (lang, method), vals in by.items():
            arr = np.array(vals)
            d = ci(arr[:, 1] - arr[:, 0])
            table.append(
                [
                    model,
                    lang,
                    method,
                    len(arr),
                    *arr.mean(axis=0),
                    d["mean"],
                    *d["ci95"],
                ]
            )
            if model == "large":
                print(*table[-1])
    if len(checks) != 1:
        raise ValueError("inputs")
    writer(
        "news_fields.tsv",
        ["model", "labels", "method", "n", "before", "after", "delta", "lo", "hi"],
        table,
    )
    writer(
        "news_fields_pairs.tsv",
        ["model", "key", "labels", "method", "before", "after"],
        raw,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=[*PINS, "analyze"])
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.job == "analyze":
        analyze()
    else:
        measure(a.job, a.device)
