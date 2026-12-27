"""Secondary out-of-sample checkpoint comparison, fixed after observing the earlier grids."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from analysis import byline, ci, comparison, load_news, news_margins, save_json, writer
from formats import inputs_for, items
from resources import ASSETS, RESULTS, digest, fetch
from stations import arguments, gram_baseline, make_inputs, predict, show_fields
from stimuli import pairs

PINS = {
    "base": (
        "intfloat/multilingual-e5-base",
        "d128750597153bb5987e10b1c3493a34e5a4502a",
        "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7",
    ),
    "kaz": (
        "Nurlykhan/kazembed-v5",
        "5c701d72143a00979b450aeef2c63b93fa1811d4",
        "0579b07073d7da806177eaa5abe6a3be9fdb94d1c1a620313bc78ddeab247e34",
    ),
}
ROOT = RESULTS / "kaz_pair"


def examples():
    for p in items():
        _forms, q, d = inputs_for(p)
        yield "format_" + p.split, p.key, q, d
    for p in pairs():
        if p.split == "transfer":
            yield "language", p.key, p.queries(), p.documents()[8:16]
    for key, a, b in arguments():
        q, d, u, v = make_inputs(a, b)
        yield "whole", key, q, d
        yield "line", key, u, v
    from corpus import news

    for p, doc, _ in news():
        yield "news", p.key, p.queries(), doc


def measure(name, device):
    import torch

    from measure import inputs, run_batch, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    model, tok, meta = setup(name, device)
    run = partial(
        run_batch,
        name="e5",
        model=model,
        tokenizer=tok,
        device=device,
        batch=32,
        meta=meta,
    )
    tasks = list(examples())
    all_text = list(
        dict.fromkeys(
            inputs("e5", t, query, None)
            for _, _, q, d in tasks
            for query, ts in ((True, q), (False, d))
            for t in ts
        )
    )
    pos = {t: i for i, t in enumerate(all_text)}
    meta["text_sha256"] = hashlib.sha256(
        json.dumps(tasks, ensure_ascii=False).encode()
    ).hexdigest()
    ids = tok(all_text, padding=False, truncation=False)["input_ids"]
    meta["ids_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    meta["batch"] = 32
    meta["source"] = digest(Path("kaz_pair.py"))
    print(name, "tokenization", meta["ids_sha256"], flush=True)
    vec = run(all_text)
    records = []
    for kind, k, q, d in tasks:
        a = vec[[pos[inputs("e5", t, True, None)] for t in q]]
        b = vec[[pos[inputs("e5", t, False, None)] for t in d]]
        records.append({"type": kind, "key": k, "scores": (a @ b.T).round(10).tolist()})
    ROOT.mkdir(exist_ok=True)
    write_jsonl(ROOT / (name + ".jsonl"), records)
    save_json("kaz_pair/" + name + ".meta.json", meta)
    print("Scored", name, len(records), flush=True)


def analyze():
    groups, _ = load_news()
    bykey = {p.key: p for p in items()}
    stats = {}
    out = []
    for name in PINS:
        d = defaultdict(dict)
        for r in byline(ROOT / (name + ".jsonl")):
            d[r["type"]][r["key"]] = np.array(r["scores"])
        for typ in ("format_test", "format_new", "language"):
            src = d[typ]
            for k, m in src.items():
                for label, iq in (
                    [(f, i * 2) for i, f in enumerate(inputs_for(bykey[k])[0])]
                    if typ != "language"
                    else [("short", 0), ("expanded", 4)]
                ):
                    scores = m[iq : iq + 2]
                    margin = scores[:, [0, 2, 4, 6]] - scores[:, [3, 1, 7, 5]]
                    for method, x in [
                        ("base", margin),
                        ("reverse", margin - margin[::-1]),
                    ]:
                        aa, both, tie = comparison(x)
                        out.append([name, typ, k, label, method, aa, both, tie])
        for k, a, b in arguments():
            _, docs, _, fields = make_inputs(a, b)
            pred = predict(
                d["whole"][k],
                d["line"][k],
                show_fields(a, b, docs, fields),
                gram_baseline(docs, a),
            )
            for method, x in pred.items():
                for start, layout in [(0, "near"), (4, "far")]:
                    margin = x[:, [start, start + 2]] - x[:, [start + 3, start + 1]]
                    out.append([name, "ticket", k, layout, method, *comparison(margin)])
        for k, labels in groups.items():
            z = news_margins(d["news"][k], labels)
            for method, m in [("base", z), ("reverse", z - z[np.arange(8) ^ 1])]:
                a1 = comparison(m[:2])
                a2 = comparison(m[4:6])
                out.append([name, "news", k, "short", method, *a1])
                out.append([name, "news", k, "expanded", method, *a2])
                out.append(
                    [name, "news", k, "average", method, *np.mean([a1, a2], axis=0)]
                )
    meta = [json.loads((ROOT / (n + ".meta.json")).read_text()) for n in PINS]
    if len({m["text_sha256"] for m in meta}) != 1:
        raise ValueError("Different input strings")
    equal_ids = len({m["ids_sha256"] for m in meta}) == 1
    print("Identical encoded inputs", equal_ids)
    writer(
        "kaz_pairs.tsv",
        ["model", "test", "key", "query", "method", "accuracy", "both", "tie"],
        out,
    )
    for name, typ, k, q, m, a, b, t in out:
        stats.setdefault((typ, q, m), {}).setdefault(name, {})[k] = a
    rows = []
    for (typ, q, m), v in sorted(stats.items()):
        keys = sorted(v["base"])
        if keys != sorted(v["kaz"]):
            raise ValueError("Unmatched group")
        raw = np.array([v["base"][k] for k in keys])
        tuned = np.array([v["kaz"][k] for k in keys])
        delta = ci(tuned - raw)
        row = [
            typ,
            q,
            m,
            len(keys),
            raw.mean(),
            tuned.mean(),
            delta["mean"],
            *delta["ci95"],
        ]
        rows.append(row)
        if (typ, q, m) in [
            ("format_test", "short", "base"),
            ("format_new", "fields", "base"),
            ("ticket", "far", "whole"),
            ("ticket", "far", "line_reverse"),
            ("news", "average", "base"),
            ("news", "average", "reverse"),
        ]:
            print(*row)
    writer(
        "kaz_summary.tsv",
        ["test", "query", "method", "n", "base", "kaz", "delta", "lo", "hi"],
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["fetch", "analyze", *PINS])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.job == "fetch":
        ASSETS.update(PINS)
        for checkpoint in PINS:
            fetch(checkpoint)
    elif args.job == "analyze":
        analyze()
    else:
        measure(args.job, args.device)
