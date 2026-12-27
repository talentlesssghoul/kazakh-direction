"""Do retrieval and counterfactual reranking without using document labels to select candidates."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from analysis import DENSE, ci, save_json, writer
from resources import RESULTS, digest
from stimuli import DOC_STYLES

CUTOFFS = (2, 4, 8)
PLANS = (
    "base",
    "global_reverse",
    "global_balanced",
    *[
        op + str(n)
        for n in CUTOFFS
        for op in ("reverse", "balanced", "reverse_head", "balanced_head")
    ],
)


def orderings(s, qi):
    # Neither route identifiers nor relevance judgments participate in this function.
    ranked = np.argsort(-s[qi], kind="stable")
    inv = s[qi] - s[qi ^ 1]
    bal = (inv + s[qi ^ 2] - s[qi ^ 3]) / 2
    matched = qi | 4
    ih = s[matched] - s[matched ^ 1]
    bh = (ih + s[matched ^ 2] - s[matched ^ 3]) / 2
    result = {
        "base": ranked[0],
        "global_reverse": int(inv.argmax()),
        "global_balanced": int(bal.argmax()),
    }
    for n in CUTOFFS:
        top = ranked[:n]
        for name, arr in (
            ("reverse", inv),
            ("balanced", bal),
            ("reverse_head", ih),
            ("balanced_head", bh),
        ):
            result[name + str(n)] = int(top[np.argmax(arr[top])])
    return result, ranked


def run(args):
    import torch

    from measure import load_groups, run_batch, score, setup, write_jsonl

    torch.manual_seed(27122026)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    groups = load_groups(args.split)
    news = args.split == "news"
    name = args.name
    model, tok, meta = setup(name, args.device)
    if name == "qwen":
        model.config.use_cache = False
    forward = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=args.device,
        batch=32,
        meta=meta,
    )
    matrices, vec = score(name, groups, forward)
    original = [
        json.loads(r)
        for r in (RESULTS / args.split / (name + ".jsonl")).read_text().splitlines()
    ]
    # Cross-check the repeated extraction of all embeddings on the full set.
    largest = 0
    for i, (r, s) in enumerate(zip(original, matrices, strict=True)):
        if r["key"] != groups[i][0].key:
            raise ValueError("Order changed")
        largest = max(largest, float(np.abs(s - np.asarray(r["scores"])).max()))
    print("Repeat forward maximum score difference", largest, flush=True)
    if largest > 1e-4:
        raise ValueError("Unexpected drift in scores")
    ids = [
        i for i, g in enumerate(groups) if g[0].split == ("news" if news else "test")
    ]
    conditions = (
        [("news", 0, 0)]
        if news
        else [(s, f, o) for s in DOC_STYLES for f in range(2) for o in range(2)]
    )
    records = []
    for style, frame, order in conditions:
        start = 0 if news else DOC_STYLES.index(style) * 8 + frame * 4 + order * 2
        di = []
        index = []
        for i in ids:
            p, _, ys = groups[i]
            columns = range(len(ys)) if news else [start, start + 1]
            for j in columns:
                di.append(vec[i][1][j])
                index.append((p.key, j, ys[j]))
        docs = np.vstack(di)
        for i in ids:
            s = vec[i][0] @ docs.T
            for qi in [0, 1, 4, 5] if news else [0, 1]:
                q = groups[i][0].key
                winners, order_idx = orderings(s, qi)
                if any(
                    np.sum(np.isclose(s[qi, b], s[qi], rtol=0, atol=1e-9)) > 1
                    for b in order_idx[:8]
                ):
                    print("Possible tie", name, q, qi, flush=True)
                picks = [index[winners[m]] for m in PLANS]
                labels = [list(index[j]) for j in order_idx[:8]]
                keep = sorted({*order_idx[:8], *winners.values()})
                record = {
                    "key": q,
                    "style": style,
                    "frame": frame,
                    "order": order,
                    "qi": qi,
                    "selected": picks,
                    "top8": labels,
                    "candidate_scores": [
                        [index[j], s[:, j].round(10).tolist()] for j in keep
                    ],
                }
                records.append(record)
    prefix = f"{args.split}_search/{name}"
    (RESULTS / (args.split + "_search")).mkdir(exist_ok=True)
    write_jsonl(RESULTS / (prefix + ".jsonl"), records)
    meta.update(
        {
            "source": digest(Path("pool.py")),
            "max_diff": largest,
            "candidates": len(index),
            "plans": PLANS,
            "n": len(records),
        }
    )
    save_json(prefix + ".meta.json", meta)


def verify_record(r):
    labels, mats = zip(*r["candidate_scores"], strict=True)
    ss = np.array(mats).T
    wins, rank = orderings(ss, r["qi"])
    if [labels[j] for j in rank[:8]] != r["top8"] or [
        labels[wins[k]] for k in PLANS
    ] != r["selected"]:
        raise ValueError("Inconsistent reranking")


def analyze(split):
    records = []
    table = {}
    for model in DENSE:
        items = defaultdict(lambda: defaultdict(list))
        for line in (
            (RESULTS / (split + "_search") / (model + ".jsonl"))
            .read_text()
            .splitlines()
        ):
            r = json.loads(line)
            verify_record(r)
            key, qi = r["key"], r["qi"]
            for i, (p, _, answer) in enumerate(r["selected"]):
                hit = int(p == key and answer == qi % 2)
                items[(r["style"], qi // 4, PLANS[i])][key].append([p == key, hit])
        for fields, bykey in items.items():
            table[(model, *fields)] = np.array(
                [np.mean(v, axis=0) for v in bykey.values()]
            )
    out = {}
    for style in ["news"] if split == "news" else DOC_STYLES:
        for qstyle in [0, 1] if split == "news" else [0]:
            for model in (*DENSE, "dense"):
                names = DENSE if model == "dense" else (model,)
                raw = {
                    plan: np.mean(
                        [table[(name, style, qstyle, plan)] for name in names], axis=0
                    )
                    for plan in PLANS
                }
                for plan, val in raw.items():
                    diff = ci(val[:, 1] - raw["base"][:, 1])
                    records.append(
                        [
                            style,
                            qstyle,
                            model,
                            plan,
                            len(val),
                            *val.mean(axis=0).tolist(),
                            diff["mean"],
                            *diff["ci95"],
                        ]
                    )
                if model == "dense":
                    out[style + "_" + str(qstyle)] = {
                        n: ci(v[:, 1]) for n, v in raw.items()
                    }
                    print(
                        style,
                        qstyle,
                        " ".join(
                            f"{n} {v[:, 1].mean() * 100:.2f}" for n, v in raw.items()
                        ),
                        flush=True,
                    )
    writer(
        split + "_search.tsv",
        [
            "doc",
            "qstyle",
            "model",
            "method",
            "pairs",
            "topic",
            "top1",
            "delta",
            "lo",
            "hi",
        ],
        records,
    )
    save_json(split + "_search.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["controlled", "news"])
    p.add_argument("name", choices=[*DENSE, "analyze"])
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.name == "analyze":
        analyze(a.split)
    else:
        run(a)
