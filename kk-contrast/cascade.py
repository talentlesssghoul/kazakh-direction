"""Rerank only the first two hits with a cross-encoder. Reuse all exact prior scores."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analysis import DENSE, byline, ci, save_json, writer
from resources import RESULTS, digest


def pool_records(split):
    return {
        name: byline(RESULTS / (split + "_search") / (name + ".jsonl"))
        for name in DENSE
    }


def missing_pairs(records):
    return sorted(
        {
            (r["key"], r["qi"], other, index)
            for rec in records.values()
            for r in rec
            for other, index, _ in r["top8"][:2]
            if r["key"] != other
        }
    )


def new_scores(args, need):
    import torch

    from measure import load_groups, run_batch, setup

    split = args.split
    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    groups = {p.key: (p.queries(), docs) for p, docs, _ in load_groups(split)}
    items = [(groups[k][0][q], groups[other][1][j]) for k, q, other, j in need]
    model, tok, meta = setup("bge", args.device)
    meta["batch"] = 32
    out = run_batch(
        items,
        name="bge",
        model=model,
        tokenizer=tok,
        device=args.device,
        batch=32,
        meta=meta,
    )
    meta["items_sha256"] = hashlib.sha256(
        json.dumps(items, ensure_ascii=False).encode()
    ).hexdigest()
    meta["source"] = digest(Path("cascade.py"))
    extra = [
        [k, q, other, j, round(float(v[0]), 10)]
        for (k, q, other, j), v in zip(need, out, strict=True)
    ]
    save_json(split + "_cascade.json", {"meta": meta, "extra": extra})
    return extra


def run(args):
    split = args.split
    rec = pool_records(split)
    need = missing_pairs(rec)
    print(split, "extra comparisons", len(need), flush=True)
    bge = {r["key"]: r["scores"] for r in byline(RESULTS / split / "bge.jsonl")}
    path = RESULTS / (split + "_cascade.json")
    extras = []
    if need:
        if args.infer:
            extras = new_scores(args, need)
        else:
            extras = json.loads(path.read_text())["extra"]
    if [tuple(v[:4]) for v in extras] != need:
        raise ValueError("Missing comparisons")
    special = {tuple(row[:4]): row[-1] for row in extras}
    table = []
    summary = {}
    info = {}
    for name in DENSE:
        d = defaultdict(lambda: defaultdict(list))
        for entry in rec[name]:
            key, q = entry["key"], entry["qi"]
            top = entry["top8"][:2]
            s = [
                bge[key][q][j] if key == doc else special[(key, q, doc, j)]
                for doc, j, _ in top
            ]
            # Tie breaking is fixed to the initial ranking.
            chosen = int(s[1] > s[0])
            y = [int(key == target and label == q % 2) for target, _, label in top]
            d[entry["style"], q // 4][key].append(
                (y[0], max(y), y[chosen], int(s[0] == s[1]))
            )
        for (style, q), groups in d.items():
            info[name, style, q] = {
                k: [mean(col) for col in zip(*v, strict=True)]
                for k, v in groups.items()
            }
    for name in (*DENSE, "dense"):
        for style, q in sorted({key[1:] for key in info}):
            models = DENSE if name == "dense" else (name,)
            k0 = sorted(info[models[0], style, q])
            vals = [
                [mean(info[m, style, q][k][i] for m in models) for k in k0]
                for i in range(4)
            ]
            delta = ci([y - x for x, y in zip(vals[0], vals[2], strict=True)])
            table.append(
                [
                    name,
                    style,
                    q,
                    len(k0),
                    *[mean(v) for v in vals],
                    delta["mean"],
                    *delta["ci95"],
                ]
            )
            if name == "dense":
                summary[f"{style}_{q}"] = delta
                print(
                    style,
                    q,
                    "base, within two, reranked, ties",
                    *[round(mean(v), 5) for v in vals],
                    flush=True,
                )
    writer(
        split + "_cascade.tsv",
        [
            "model",
            "style",
            "query",
            "n",
            "base",
            "top2_oracle",
            "bge_on_two",
            "tie",
            "delta",
            "lo",
            "hi",
        ],
        table,
    )
    save_json(split + "_cascade_ci.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["controlled", "news"])
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--device", default="mps")
    run(ap.parse_args())
