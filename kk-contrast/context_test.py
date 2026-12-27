"""Field queries on original news and on a separate set of matched rewrites."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from analysis import DENSE, byline, ci, load_news, news_margins, save_json, writer
from corpus import MATCH, news
from punctuation import PINS, Experiment, accuracy, methods
from resources import RESULTS, digest
from stimuli import rows

DIR = RESULTS / "context"
FIELDS = ("1111", "0000")
METHODS = ("base", "reverse", "move_n", "balanced")
TYPES = ("original", "short", "head")


def make_data():
    for line in Path("context-plan.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if digest(Path(p)) != h:
            raise ValueError(p)
    for p, docs, directions in news():
        generated = []
        for text, side in zip(docs, directions, strict=True):
            a, b = list(MATCH.finditer(text))
            if text[a.end() : b.start()] != " ":
                raise ValueError("span")
            before, after = text[: a.start()], text[b.end() :]
            # Forward and backward in this order, original name order in both cases.
            cols = (0, 3) if side == 0 else (2, 1)
            variants = [text]
            for kind in TYPES[1:]:
                variants.extend(before + p.route(kind, k) + after for k in cols)
            if sorted(variants[3]) != sorted(variants[4]):
                raise ValueError("character mismatch")
            if len({variants[1], variants[2], variants[3], variants[4]}) != 4:
                raise ValueError("coincident documents")
            generated.extend(variants)
        yield Experiment(p, FIELDS), generated, directions


def measure(name, device):
    import torch

    from measure import run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    code = "e5" if name in ("base", "kaz") else name
    data = list(make_data())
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
    scores, _ = score(code, data, f)
    raw = [(p.key, p.queries(), d) for p, d, _ in data]
    records = []
    for (p, d, _), z in zip(data, scores, strict=True):
        if z.shape != (8, len(d)):
            raise ValueError(z.shape)
        records.append({"key": p.key, "scores": z.round(10).tolist()})
    DIR.mkdir(exist_ok=True)
    write_jsonl(DIR / (name + ".jsonl"), records)
    meta.update(
        {
            "batch": 32,
            "inputs_sha256": hashlib.sha256(
                json.dumps(raw, ensure_ascii=False).encode()
            ).hexdigest(),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "context_test.py",
                    "CONTEXT.md",
                    "results/news.tsv",
                    "corpus.py",
                    "punctuation.py",
                    "stimuli.py",
                    "measure.py",
                ]
            },
        }
    )
    save_json("context/" + name + ".meta.json", meta)
    print(name, len(records), meta["inputs_sha256"], flush=True)


def combine_alias(city, stats):
    grouped = defaultdict(list)
    for k, v in stats.items():
        alias = tuple(sorted("Астана" if n == "Нұр-Сұлтан" else n for n in city[k]))
        grouped[alias].append(v)
    return np.array([np.mean(v, axis=0) for v in grouped.values()])


def analyze():
    labels, cities = load_news()
    tab = []
    src = []
    effects = {}
    inputs = set()
    for name in PINS:
        info = json.loads((DIR / (name + ".meta.json")).read_text())
        for p, h in info["sources"].items():
            if digest(Path(p)) != h:
                raise ValueError(p)
        inputs.add(info["inputs_sha256"])
        data = byline(DIR / (name + ".jsonl"))
        if [r["key"] for r in data] != list(labels):
            raise ValueError("mismatched")
        metrics = defaultdict(list)
        for r in data:
            k = r["key"]
            y = labels[k]
            z = np.asarray(r["scores"]).reshape(8, len(y), 5)
            if not np.isfinite(z).all():
                raise ValueError("nonfinite")
            for form, margins in [
                ("original", news_margins(z[:, :, 0], y)),
                ("short", z[:, :, 1] - z[:, :, 2]),
                ("head", z[:, :, 3] - z[:, :, 4]),
            ]:
                scores = methods(margins.reshape(2, 4, -1))
                for m in METHODS:
                    a = accuracy(scores[m])
                    if form == "original":
                        values = a.mean(axis=(1, 2))
                    else:
                        # First average within a source direction, then weight both halves equally.
                        values = np.mean(
                            [
                                a[:, :, np.array(y) == i].mean(axis=(1, 2))
                                for i in (0, 1)
                            ],
                            axis=0,
                        )
                    metrics[(form, m)].append(values)
                    src.append([name, k, form, m, *values])
        effects[name] = {}
        for m in METHODS:
            diff = {}
            for form in TYPES:
                a = np.array(metrics[form, m])
                diff[form] = a[:, 0] - a[:, 1]
                d = ci(diff[form])
                tab.append(
                    [name, form, m, len(a), *a.mean(axis=0), d["mean"], *d["ci95"]]
                )
            effects[name][m] = ci(diff["head"] - diff["short"])
    if len(inputs) != 1:
        raise ValueError("input hash")
    news_counts = Counter(
        (r["style"], r["dataset"]) for r in rows(RESULTS / "news.tsv")
    )
    original = {}
    for name in DENSE:
        original[name] = {
            r["key"]: np.array([float(r["base"]), float(r["reverse"])])
            for r in rows(RESULTS / "news_by_pair.tsv")
            if r["model"] == name
        }
    pooled = {k: np.mean([original[name][k] for name in DENSE], axis=0) for k in labels}
    alias = combine_alias(cities, pooled)
    report = {
        "original_names": len(cities),
        "merged_names": len(alias),
        "base": float(alias[:, 0].mean()),
        "reverse": float(alias[:, 1].mean()),
        "H2": ci(alias[:, 1] - alias[:, 0]),
        "counts": {"/".join(k): v for k, v in news_counts.items()},
    }
    save_json("context.json", {"interaction": effects, "aliases": report})
    writer(
        "context.tsv",
        ["model", "data", "method", "pairs", "full", "bare", "effect", "lo", "hi"],
        tab,
    )
    writer("context_pairs.tsv", ["model", "key", "data", "method", "full", "bare"], src)
    print("E5-large interaction", effects["large"]["reverse"])
    print("Alias sensitivity", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=[*PINS, "analyze", "check"])
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.job == "analyze":
        analyze()
    elif a.job == "check":
        data = list(make_data())
        print("inputs", len(data), sum(len(docs) for _, docs, _ in data))
    else:
        measure(a.job, a.device)
