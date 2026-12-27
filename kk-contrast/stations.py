"""An independent, n-gram-controlled test of line-by-line vs whole-ticket ranking."""

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from analysis import DENSE, NEURAL, ci, comparison, save_json, writer
from resources import RESULTS, digest
from stimuli import TASK, pairs, rows

DIR = RESULTS / "stations"
TAIL = "жолаушылар залы тәулік бойы ашық"
NOUN = "орталық теміржол вокзалы"
CONDITIONS = ("near", "far")
METHODS = (
    "whole",
    "whole_reverse",
    "whole_balanced",
    "line",
    "line_reverse",
    "whole_matched",
    "whole_matched_reverse",
    "whole_matched_balanced",
    "line_matched",
    "line_matched_reverse",
    "anonymous",
    "anonymous_reverse",
    "grammar",
)


def arguments():
    seen = {e.name for p in pairs() for e in (p.a, p.b)}
    data = []
    for i, row in enumerate(rows("stations.tsv")):
        a, b = row["a"], row["b"]
        if a in seen or b in seen or a == b:
            raise ValueError(row)
        seen.update([a, b])
        data.append((f"s{i:02d}", a, b))
    if len(data) != 32:
        raise ValueError(len(data))
    return data


def slot(city, role, style):
    src = "н" if role == 0 else ""
    if style == "near":
        return city + " қаласына" + src
    return city + " қаласының орталық теміржол вокзалына" + src


def field(city, role, style):
    detail = (NOUN + ", " if style == "near" else "") + TAIL
    text = slot(city, role, style) + " (" + detail + ")"
    if len(text.split()) != 10:
        raise ValueError(text)
    return text


def ticket(a, b, style, j):
    # [AB forward, BA reverse, BA forward, AB reverse]
    lines = [field(a, j % 2, style), field(b, 1 - j % 2, style)]
    if j in (1, 2):
        lines.reverse()
    return "Пойыз билеті\n" + "\n".join(lines)


def whole(a, b, style, j):
    fields = [slot(a, j % 2, style), slot(b, 1 - j % 2, style)]
    if j in (1, 2):
        fields.reverse()
    return " ".join(fields) + " қалай жетуге болады?"


def ngrams(seq, n):
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def matched_to(a, b):
    if len(a) != len(b):
        return 0
    for n in range(1, len(a) + 1):
        if ngrams(a, n) != ngrams(b, n):
            return n - 1
    raise ValueError("Inputs are identical")


def documents(a, b, style):
    return [ticket(a, b, style, j) for j in range(4)]


def prove():
    bounds = []
    for k, a, b in arguments():
        for style in CONDITIONS:
            docs = documents(a, b, style)
            for j in range(2):
                x, y = docs[j], docs[j ^ 3]
                xw = tuple(re.findall(r"\w+", x.casefold()))
                yw = tuple(re.findall(r"\w+", y.casefold()))
                plain = matched_to(x, y)
                clean = matched_to(" ".join(xw), " ".join(yw))
                words = matched_to(xw, yw)
                raw_words = matched_to(x.split(), y.split())
                if min(plain, clean) < (10 if style == "near" else 32):
                    raise ValueError("Character shortcut")
                if min(words, raw_words) < (1 if style == "near" else 4):
                    raise ValueError("Word shortcut")
                if x.replace(
                    slot((a, b)[j], 0, style), slot((a, b)[j], 1, style)
                ) != y.replace(slot((b, a)[j], 0, style), slot((b, a)[j], 1, style)):
                    raise ValueError("Not a relocation of final н")
                bounds.append([k, style, j, plain, clean, raw_words, words])
    writer(
        "invariants.tsv",
        ["key", "style", "order", "raw_char", "clean_char", "raw_word", "clean_word"],
        bounds,
    )
    for style in CONDITIONS:
        print(
            style,
            "minimum n-gram match",
            np.min([r[3:] for r in bounds if r[1] == style], axis=0),
            flush=True,
        )


def make_inputs(a, b):
    # 8 full queries, 8 full tickets, 10 line queries, 8 individual lines.
    q = [whole(a, b, s, j) for s in CONDITIONS for j in range(4)]
    d = [t for s in CONDITIONS for t in documents(a, b, s)]
    u = [slot(c, r, s) for s in CONDITIONS for c in (a, b) for r in range(2)] + [
        "Қай қаладан?",
        "Қай қалаға?",
    ]
    v = [field(c, r, s) for s in CONDITIONS for c in (a, b) for r in range(2)]
    return q, d, u, v


def field_id(text, city, fields):
    # Only the city at start of line is used. The role is never inspected here.
    (selected,) = [
        item for item in text.splitlines()[1:] if item.startswith(city + " ")
    ]
    return fields.index(selected)


def show_fields(a, b, docs, v):
    return [[field_id(t, c, v) for c in (a, b)] for t in docs]


def gram_baseline(docs, city):
    scores = []
    for t in docs:
        (l,) = [r for r in t.splitlines() if r.startswith(city + " ")]
        scores.append(int(l.split(" (")[0].endswith("н")))
    z = np.array(scores, dtype=float)
    return np.stack([z, 1 - z])


def predict(s, t, locations, rule):
    # s = whole-text scores [8,8]; t = scores of single queries and lines [10,8].
    result = {}
    loc = np.asarray(locations)

    def put(name, x):
        result[name] = np.array(x)
        result[name + "_reverse"] = x - x[::-1]

    for start, label in [(0, ""), (4, "_matched")]:
        z = s[start : start + 4]
        put("whole" + label, z[:2])
        result["whole" + label + "_balanced"] = (
            z[:2] - z[1::-1] + z[2:] - z[3:1:-1]
        ) / 2
        # query row [A_from,A_to,B_from,B_to]; document fields selected by literal name
        left, right = loc.T
        scores = np.stack(
            [(t[start + i, left] + t[start + 2 + 1 - i, right]) / 2 for i in (0, 1)]
        )
        put("line" + label, scores)
    put(
        "anonymous",
        np.stack([(t[8 + i, loc[:, 0]] + t[9 - i, loc[:, 1]]) / 2 for i in (0, 1)]),
    )
    result["grammar"] = rule
    if set(result) != set(METHODS):
        raise ValueError(set(result) ^ set(METHODS))
    return result


def fit(name, device, batch):
    import torch

    from measure import inputs, run_batch, setup, write_jsonl

    torch.manual_seed(27122026)
    torch.set_num_threads(4)
    model, tok, meta = setup(name, device)
    if name == "qwen":
        model.config.use_cache = False
    run = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=device,
        batch=batch,
        meta=meta,
    )
    data = []
    all_in = []
    checks = []
    for k, a, b in arguments():
        q, d, u, v = make_inputs(a, b)
        data.append((k, a, b, q, d, u, v))
        for start in (0, 4):
            for j in (0, 1):
                left, right = (d[start + n] for n in [j, j ^ 3])
                if name == "bge":
                    x = tok(q[0], left)["input_ids"]
                    y = tok(q[0], right)["input_ids"]
                else:
                    x = tok(inputs(name, left, False, None))["input_ids"]
                    y = tok(inputs(name, right, False, None))["input_ids"]
                checks.append(
                    [k, CONDITIONS[start // 4], j, matched_to(x, y), len(x), len(y)]
                )
        if name == "bge":
            all_in.extend(
                [(r, c) for qs, ds in [(q, d), (u, v)] for r in qs for c in ds]
            )
        else:
            all_in.extend(
                inputs(name, x, i % 2 == 0, TASK)
                for i, strings in enumerate((q, d, u, v))
                for x in strings
            )
    unique = list(dict.fromkeys(all_in))
    idx = {v: i for i, v in enumerate(unique)}
    vals = run(unique)[[idx[x] for x in all_in]].reshape(
        len(data), -1, 1 if name == "bge" else model.config.hidden_size
    )
    out = []
    for (k, a, b, q, d, u, v), x in zip(data, vals, strict=True):
        if name == "bge":
            s = x[:64].reshape(8, 8)
            t = x[64:].reshape(10, 8)
        else:
            s = x[:8] @ x[8:16].T
            t = x[16:26] @ x[26:].T
        out.append(
            {"key": k, "whole": s.round(10).tolist(), "line": t.round(10).tolist()}
        )
    DIR.mkdir(parents=True, exist_ok=True)
    meta["batch"] = batch
    meta["sources"] = {
        n: digest(Path(n))
        for n in ("stations.tsv", "STATIONS.md", "stations.py", "measure.py")
    }
    meta["inputs_sha256"] = hashlib.sha256(
        json.dumps(data, ensure_ascii=False).encode()
    ).hexdigest()
    write_jsonl(DIR / (name + ".jsonl"), out)
    save_json("stations/" + name + ".meta.json", meta)
    writer(
        "stations/" + name + ".tokens.tsv",
        ["key", "style", "order", "equal_through_k", "length_a", "length_b"],
        checks,
    )
    print(name, "OK", len(data), meta["inputs_sha256"], flush=True)


def analyze():
    per_item = []
    metrics = {}
    fingerprints = set()
    data = arguments()
    for model in NEURAL:
        meta = json.loads((DIR / (model + ".meta.json")).read_text())
        for file, h in meta["sources"].items():
            if digest(Path(file)) != h:
                raise ValueError(file)
        fingerprints.add(meta["inputs_sha256"])
        raw = [
            json.loads(r) for r in (DIR / (model + ".jsonl")).read_text().splitlines()
        ]
        for (k, a, b), r in zip(data, raw, strict=True):
            if r["key"] != k:
                raise ValueError(k)
            _, d, _, v = make_inputs(a, b)
            locations = show_fields(a, b, d, v)
            pred = predict(
                np.array(r["whole"]),
                np.array(r["line"]),
                locations,
                gram_baseline(d, a),
            )
            for method, x in pred.items():
                for start, style in zip((0, 4), CONDITIONS, strict=True):
                    m = x[:, [start, start + 2]] - x[:, [start + 3, start + 1]]
                    a1, both, tie = comparison(m)
                    per_item.append([k, model, style, method, a1, both, tie])
                    metrics.setdefault((model, style, method), []).append(a1)
    if len(fingerprints) != 1:
        raise ValueError("Stimulus mismatch")
    writer(
        "stations_by_pair.tsv",
        ["key", "model", "shape", "method", "accuracy", "both", "tie"],
        per_item,
    )
    summary = {}
    report = []
    for model in (*NEURAL, "dense"):
        summary[model] = {}
        models = DENSE if model == "dense" else (model,)
        for style in CONDITIONS:
            vals = {
                name: np.mean([metrics[(m, style, name)] for m in models], axis=0)
                for name in METHODS
            }
            summary[model][style] = {name: ci(arr) for name, arr in vals.items()}
            for name in METHODS:
                report.append([model, style, name, vals[name].mean()])
            for ctrl in ("whole", "whole_reverse", "line", "whole_balanced"):
                summary[model][style]["delta_vs_" + ctrl] = ci(
                    vals["line_reverse"] - vals[ctrl]
                )
            print(
                model,
                style,
                " ".join(f"{n} {v.mean() * 100:.1f}" for n, v in vals.items()),
            )
    writer("station_scores.tsv", ["model", "shape", "method", "accuracy"], report)
    print(summary["dense"]["far"]["delta_vs_whole"])
    save_json("stations.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["prove", "analyze", *NEURAL])
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    if args.job == "prove":
        prove()
    elif args.job == "analyze":
        analyze()
    else:
        fit(args.job, args.device, args.batch)
