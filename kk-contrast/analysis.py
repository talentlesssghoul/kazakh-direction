"""Rebuild all statistical tables from the portable per-query score matrices."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from lexical import LEX
from resources import RESULTS, digest
from stimuli import DOC_STYLES, QUERY_STYLES, pairs, rows

DENSE = ("e5", "large", "qwen")
NEURAL = (*DENSE, "bge")
METHODS = ("base", "reverse", "avg", "role", "balanced")
EPS = 1e-9
SEED = 27122026


def byline(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def data(split, model):
    path = RESULTS / split / (model + ".jsonl")
    raw = byline(path)
    scores = {r["key"]: np.asarray(r["scores"], dtype=np.float64) for r in raw}
    if len(scores) != len(raw):
        raise ValueError(path)
    for key, x in scores.items():
        if x.shape[0] != 8 or not np.isfinite(x).all():
            raise ValueError(key)
    return scores


def transformed(x):
    i = np.arange(8)
    x = np.asarray(x, dtype=np.float64)
    rev = x - x[i ^ 1]
    return {
        "base": x,
        "reverse": rev,
        "avg": (x + x[i ^ 2]) / 2,
        "role": x - x[i ^ 3],
        "balanced": (rev + rev[i ^ 2]) / 2,
    }


def acc(margin):
    return ((margin > EPS).astype(float) + 0.5 * (np.abs(margin) <= EPS)).mean()


def comparison(x):
    # x is [query=forward,reverse] x (all possible forward/reverse document pairs).
    m = x.reshape(2, -1).copy()
    m[1] *= -1
    return (
        float(acc(m)),
        float(np.mean(np.all(m > EPS, axis=0))),
        float(np.mean(np.abs(m) <= EPS)),
    )


def ci(vec):
    arr = np.array(vec, dtype=float)
    if len(arr) == 0:
        return None
    rng = np.random.default_rng(SEED)
    sample = arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(axis=1)
    lo975, lo, hi, hi975 = np.quantile(sample, [0.0125, 0.025, 0.975, 0.9875])
    npos = int(sum(arr > EPS))
    nneg = int(sum(arr < -EPS))
    n = npos + nneg
    p = (
        min(1, 2 * sum(math.comb(n, k) for k in range(min(npos, nneg) + 1)) / (2**n))
        if n
        else 1
    )
    return {
        "n": len(arr),
        "mean": float(arr.mean()),
        "ci95": [float(lo), float(hi)],
        "ci975": [float(lo975), float(hi975)],
        "plus": npos,
        "minus": nneg,
        "zero": len(arr) - n,
        "sign_p": p,
    }


def writer(name, headers, values):
    with (RESULTS / name).open("w", newline="") as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(headers)
        for row in values:
            w.writerow([f"{i:.9g}" if isinstance(i, float) else i for i in row])


def save_json(file, item):
    (RESULTS / file).write_text(
        json.dumps(item, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def combined(permodel):
    return np.mean([permodel[k] for k in DENSE], axis=0)


def smooth(values):
    return np.mean(np.array(values), axis=0).tolist()


def analyze_controlled(models):
    all_pairs = {p.key: p for p in pairs()}
    groups = {"test": [], "transfer": [], "demo": []}
    for k, p in all_pairs.items():
        groups[p.split].append(k)
    all_stats = []
    item_table = []
    delta = {}
    for model in models:
        raw = data("controlled", model)
        if set(raw) != set(all_pairs):
            raise ValueError("Key mismatch")
        records = defaultdict(list)
        tests = []
        for k, p in all_pairs.items():
            x = raw[k].reshape(8, 3, 2, 2, 2)
            # Index the two directions LAST, then average over the two frames.
            base = x[:, :, :, :, 0] - x[:, :, :, :, 1]
            cells = np.zeros((3, 2))
            for method, xm in transformed(base).items():
                for qi in range(0, 8, 2):
                    qs = QUERY_STYLES[qi // 4]
                    qo = "from" if qi % 4 == 0 else "to"
                    for j, style in enumerate(DOC_STYLES):
                        for m, order in enumerate(("from", "to")):
                            a, b, t = comparison(xm[qi : qi + 2, j, :, m])
                            records[(p.split, method, qs, qo, style, order)].append(
                                [a, b, t]
                            )
                            if method == "base" and qi == 0:
                                cells[j, m] = a
            short, head, long = cells[:, 0] - cells[:, 1]
            item_table.append(
                [
                    model,
                    k,
                    p.split,
                    p.a.name,
                    p.b.name,
                    *cells.flat,
                    head - short,
                    head - long,
                ]
            )
            if p.split == "test":
                tests.append(
                    [head - short, head - long, short, head, long, *cells.flat]
                )
        delta[model] = np.asarray(tests)
        for fields, items in records.items():
            all_stats.append([model, *fields, len(items), *smooth(items)])
    writer(
        "controlled.tsv",
        [
            "model",
            "split",
            "method",
            "query",
            "query_order",
            "doc",
            "doc_order",
            "pairs",
            "acc",
            "both",
            "tie",
        ],
        all_stats,
    )
    writer(
        "by_pair.tsv",
        [
            "model",
            "key",
            "split",
            "a",
            "b",
            "short_from",
            "short_to",
            "head_from",
            "head_to",
            "long_from",
            "long_to",
            "H1",
            "v_length",
        ],
        item_table,
    )
    delta["dense"] = combined(delta)
    report = {}
    for name, x in delta.items():
        report[name] = {
            key: ci(v)
            for key, v in zip(
                ["H1", "v_length", "O_short", "O_head", "O_long"], x.T[:5], strict=True
            )
        }
        report[name]["cells"] = x[:, 5:].mean(axis=0).tolist()
        report[name]["kz"] = ci(x[:16, 0])
        report[name]["other"] = ci(x[16:, 0])
        test_keys = groups["test"]
        same = [i for i, k in enumerate(test_keys) if same_suffix(all_pairs[k])]
        report[name]["same_suffix"] = ci(x[same, 0])
    save_json("h1.json", report)
    return report


def same_suffix(p):
    def tails(e):
        return (e.source[len(e.name) :], e.target[len(e.name) :])

    return tails(p.a) == tails(p.b)


def load_news():
    groups = defaultdict(list)
    cities = {}
    for r in rows(RESULTS / "news.tsv"):
        groups[r["key"]].append(int(r["direction"]))
        cities[r["key"]] = tuple(sorted([r["src"], r["dst"]]))
    for k, ys in groups.items():
        if set(ys) != {0, 1}:
            raise ValueError(k)
    return groups, cities


def news_margins(x, labels):
    ys = np.asarray(labels)
    return (x[:, ys == 0, None] - x[:, None, ys == 1]).reshape(len(x), -1)


def analyze_news(models):
    groups, cities = load_news()
    names = Counter(s for a, b in cities.values() for s in (a, b))
    hubs = [s for s, _ in names.most_common(3)]
    all_stats = []
    item_table = []
    results = {}
    for model in models:
        raw = data("news", model)
        if set(raw) != set(groups):
            raise ValueError(model)
        records = defaultdict(list)
        values = []
        for key, ys in groups.items():
            margins = news_margins(raw[key], ys)
            model_cells = {}
            for method, xm in transformed(margins).items():
                scores = []
                for qi in range(0, 8, 2):
                    qs = QUERY_STYLES[qi // 4]
                    qo = "from" if qi % 4 == 0 else "to"
                    a, b, t = comparison(xm[qi : qi + 2])
                    records[(method, qs, qo)].append([a, b, t])
                    if qo == "from":
                        scores.append(a)
                model_cells[method] = np.array(scores)
            base, rev = model_cells["base"], model_cells["reverse"]
            arr = [
                (rev - base).mean(),
                base.mean(),
                rev.mean(),
                *base,
                *rev,
                *(model_cells[k].mean() for k in METHODS[2:]),
            ]
            item_table.append(
                [model, key, *cities[key], ys.count(0), ys.count(1), *arr]
            )
            values.append(arr)
        results[model] = np.asarray(values)
        for fields, items in records.items():
            all_stats.append([model, *fields, len(items), *smooth(items)])
    writer(
        "news_methods.tsv",
        ["model", "method", "query", "query_order", "pairs", "acc", "both", "tie"],
        all_stats,
    )
    writer(
        "news_by_pair.tsv",
        [
            "model",
            "key",
            "a",
            "b",
            "n0",
            "n1",
            "H2",
            "base",
            "reverse",
            "s_base",
            "h_base",
            "s_reverse",
            "h_reverse",
            "avg",
            "role",
            "balanced",
        ],
        item_table,
    )
    results["dense"] = combined(results)
    report = {}
    for name, x in results.items():
        report[name] = {
            key: ci(v)
            for key, v in zip(
                [
                    "H2",
                    "base",
                    "reverse",
                    "s_base",
                    "h_base",
                    "s_reverse",
                    "h_reverse",
                    "avg",
                    "role",
                    "balanced",
                ],
                x.T,
                strict=True,
            )
        }
        for exclusions in [
            *[hubs[i : i + 1] for i in range(len(hubs))],
            hubs[:2],
            hubs,
        ]:
            keep = [
                i for i, k in enumerate(groups) if set(cities[k]).isdisjoint(exclusions)
            ]
            report[name]["without_" + "+".join(exclusions)] = ci(x[keep, 0])
    save_json("h2.json", report)
    return report


def pool(split):
    out = []
    for name in DENSE:
        rec = defaultdict(lambda: defaultdict(list))
        for k, style, frame, order, q, method, total, topic, hit, r in byline(
            RESULTS / split / (name + ".pool.jsonl")
        ):
            rec[(style, order, QUERY_STYLES[q // 4], method, total)][k].append(
                [topic, hit, 1 / r]
            )
        for fields, bygroup in rec.items():
            out.append(
                [
                    name,
                    *fields,
                    len(bygroup),
                    *smooth([smooth(items) for items in bygroup.values()]),
                ]
            )
    writer(
        split + "_pool.tsv",
        [
            "model",
            "doc",
            "doc_order",
            "query",
            "method",
            "docs",
            "groups",
            "topic",
            "top1",
            "mrr",
        ],
        out,
    )


def verify_sources(split):
    inputs = set()
    for model in NEURAL:
        meta = json.loads((RESULTS / split / (model + ".meta.json")).read_text())
        inputs.add(meta["input_sha256"])
        for path, sha in meta["sources"].items():
            if digest(Path(path)) != sha:
                raise ValueError("Source mismatch " + path)
    if len(inputs) != 1:
        raise ValueError("Inputs differ between models")
    print("Verified", split, inputs.pop())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["controlled", "news", "all"])
    args = parser.parse_args()
    for section, func, metric in [
        ("controlled", analyze_controlled, "H1"),
        ("news", analyze_news, "H2"),
    ]:
        if args.split in ("all", section):
            verify_sources(section)
            summary = func((*NEURAL, *LEX))
            pool(section)
            print(metric, summary["dense"][metric])
            for m in summary:
                print(
                    m,
                    [
                        round(v * 100, 2)
                        for v in (
                            summary[m].get("cells")
                            or [
                                summary[m]["base"]["mean"],
                                summary[m]["reverse"]["mean"],
                            ]
                        )
                    ],
                )
