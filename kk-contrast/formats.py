"""Change only the query format, leaving both one-letter documents untouched."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from analysis import DENSE, NEURAL, byline, ci, save_json, writer
from lexical import TOKEN, cosine, grams
from resources import RESULTS, digest
from stimuli import TASK, Entity, Pair, pairs, rows

FORMS = ("expanded", "fields", "stripped", "shared_end", "ru", "en", "arrow")
BASES = ("char_clean", "char_raw", "char_word")
ROOT = RESULTS / "formats"


def items():
    for p in pairs():
        if p.split == "test":
            yield p
    for i, row in enumerate(rows("stations.tsv")):
        a, b = (Entity(row[k], "", "") for k in ("a", "b"))
        yield Pair(f"s{i:02d}", "new", "city", a, b)


def inputs_for(p):
    a, b = p.a.name, p.b.name
    formats = FORMS + (("short",) if p.split == "test" else ())
    q = []
    for name in formats:
        for i, (src, dst) in enumerate([(a, b), (b, a)]):
            if name in ("expanded", "short"):
                s = p.query("head" if name == "expanded" else "short", i)
            else:
                template = {
                    "fields": "Қайдан: {}. Қайда: {}.",
                    "stripped": "Қайдан {} Қайда {}",
                    "shared_end": "Шығу қаласы: {}. Бару қаласы: {}.",
                    "ru": "Откуда: {}. Куда: {}.",
                    "en": "From: {}. To: {}.",
                    "arrow": "{} → {}",
                }[name]
                s = template.format(src, dst)
            q.append(s)
    docs = [p.document("head", f, j) for f in range(2) for j in range(4)]
    return formats, q, docs


def pieces(text):
    t = text.lower()
    return Counter(t[i : i + n] for n in (3, 4, 5) for i in range(len(t) - n + 1))


def inside(text):
    v = Counter()
    for w in TOKEN.findall(text.lower()):
        v.update(pieces(w))
    return v


def lexical():
    for label, method in zip(BASES, (grams, pieces, inside), strict=True):
        vals = []
        for p in items():
            forms, q, d = inputs_for(p)
            fq = list(map(method, q))
            fd = list(map(method, d))
            s = [[round(cosine(a, b), 10) for b in fd] for a in fq]
            vals.append({"key": p.key, "forms": forms, "scores": s})
        save(label, vals)


def save(name, records):
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / (name + ".jsonl")).open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")


def measure(args):
    import torch

    from measure import inputs, run_batch, setup

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(27122026)
    name = args.job
    joint = name == "bge"
    model, tok, meta = setup(name, args.device)
    if name == "qwen":
        model.config.use_cache = False
    run = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=args.device,
        batch=32,
        meta=meta,
    )
    records = []
    all_text = []
    generated = []
    for p in items():
        forms, qs, docs = inputs_for(p)
        generated.append((p.key, forms, qs, docs))
        if joint:
            all_text.extend((q, d) for q in qs for d in docs)
        else:
            all_text.extend(inputs(name, q, True, TASK) for q in qs)
            all_text.extend(inputs(name, d, False, TASK) for d in docs)
    # Score every pair once and restore stimulus order after batching.
    unique = list(dict.fromkeys(all_text))
    pos = {v: j for j, v in enumerate(unique)}
    v = run(unique)[[pos[x] for x in all_text]]
    ix = 0
    drift = 0
    old = {
        r["key"]: np.asarray(r["scores"])
        for r in byline(RESULTS / "controlled" / (name + ".jsonl"))
    }
    for k, forms, qs, docs in generated:
        a, b = len(qs), len(docs)
        if joint:
            scores = v[ix : ix + a * b].reshape(a, b)
            ix += a * b
        else:
            scores = v[ix : ix + a] @ v[ix + a : ix + a + b].T
            ix += a + b
        if k in old:
            drift = max(
                drift,
                float(
                    np.max(np.abs(old[k][[4, 5, 0, 1], 8:16] - scores[[0, 1, -2, -1]]))
                ),
            )
        records.append({"key": k, "forms": forms, "scores": scores.round(10).tolist()})
    if ix != len(v) or drift > 1e-3:
        raise ValueError((ix, len(v), drift))
    meta["batch"] = 32
    meta["input_sha256"] = hashlib.sha256(
        json.dumps(generated, ensure_ascii=False).encode()
    ).hexdigest()
    meta["sources"] = {
        k: digest(Path(k))
        for k in (
            "formats.py",
            "FORMAT.md",
            "stations.tsv",
            "stimuli.py",
            "cities.tsv",
            "measure.py",
        )
    }
    meta["replication_max_abs"] = drift
    save(name, records)
    save_json("formats/" + name + ".meta.json", meta)
    print(name, "groups", len(records), "score check", drift, flush=True)


def analyze(models):
    summaries = []
    table = []
    grouped = {}
    prints = []
    ps = list(items())
    for name in models:
        values = defaultdict(list)
        for p, r in zip(ps, byline(ROOT / (name + ".jsonl")), strict=True):
            forms, q, d = inputs_for(p)
            if tuple(r["forms"]) != forms or p.key != r["key"]:
                raise ValueError("Wrong order")
            x = np.array(r["scores"])
            if x.shape != (len(q), len(d)) or not np.isfinite(x).all():
                raise ValueError("Wrong scores")
            margins = x[:, [0, 2, 4, 6]] - x[:, [3, 1, 7, 5]]
            for i, f in enumerate(forms):
                a, b = margins[2 * i : 2 * i + 2]
                for method, m in [
                    ("base", np.stack((a, -b))),
                    ("reverse", np.stack((a - b, a - b))),
                ]:
                    tie = np.abs(m) <= 1e-9
                    vals = [
                        np.mean((m > 1e-9) + 0.5 * tie),
                        np.mean(np.all(m > 1e-9, axis=0)),
                        np.mean(tie),
                        np.mean(np.all(m < -1e-9, axis=0)),
                    ]
                    values[p.split, f, method].append(vals)
                    table.append([p.key, name, p.split, f, method, *vals])
        for fields, z in values.items():
            grouped[(name, *fields)] = np.asarray(z)
            summaries.append([name, *fields, *np.mean(z, axis=0)])
    complete = "bge" in models
    if complete:
        for split, labels in [("test", FORMS + ("short",)), ("new", FORMS)]:
            for f in labels:
                for label in ("base", "reverse"):
                    arr = np.mean([grouped[n, split, f, label] for n in DENSE], axis=0)
                    grouped["dense", split, f, label] = arr
                    summaries.append(["dense", split, f, label, *arr.mean(axis=0)])
    out = {}
    for name in [*models, *(["dense"] if complete else [])]:
        out[name] = {}
        for split in ("test", "new"):
            out[name][split] = {}
            for mode in ("base", "reverse"):
                v = grouped[name, split, "expanded", mode][:, 0]
                u = grouped[name, split, "fields", mode][:, 0]
                out[name][split][mode] = {
                    "expanded": ci(v),
                    "fields": ci(u),
                    "drop": ci(v - u),
                }
                prints.append(
                    (
                        name,
                        split,
                        mode,
                        round(v.mean() * 100, 2),
                        round(u.mean() * 100, 2),
                    )
                )
    if complete:
        metas = [json.loads((ROOT / (n + ".meta.json")).read_text()) for n in NEURAL]
        if len({m["input_sha256"] for m in metas}) != 1:
            raise ValueError("Mismatch")
        for m in metas:
            if any(digest(Path(k)) != v for k, v in m["sources"].items()):
                raise ValueError("Changed sources")
    for values in prints:
        if values[1] == "new":
            print(*values)
    writer(
        "formats_by_pair.tsv",
        [
            "key",
            "model",
            "split",
            "format",
            "method",
            "acc",
            "both",
            "ties",
            "both_wrong",
        ],
        table,
    )
    writer(
        "formats.tsv",
        ["model", "split", "format", "method", "acc", "both", "ties", "both_wrong"],
        summaries,
    )
    save_json("formats.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=[*NEURAL, "lexical", "analyze"])
    parser.add_argument("--device", default="mps")
    arg = parser.parse_args()
    if arg.job == "lexical":
        lexical()
        analyze(BASES)
    elif arg.job == "analyze":
        analyze((*BASES, *NEURAL))
    else:
        measure(arg)
