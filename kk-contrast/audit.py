"""Independent scalar verification. Python 3.11+ stdlib, no imports from the experiment."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("results")
DENSE = ("e5", "large", "qwen")
NEURAL = (*DENSE, "bge")
mean = statistics.mean


def equal(a, b, where="", tol=1e-8):
    if not math.isclose(a, b, abs_tol=tol, rel_tol=0):
        raise AssertionError(f"{where}: {a} != {b}")


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def obj(path):
    return json.loads((ROOT / path).read_text())


def stream(path):
    return [json.loads(s) for s in (ROOT / path).read_text().splitlines()]


def win(v, eps=1e-9):
    return 1 if v > eps else 0 if v < -eps else 0.5


def test_keys():
    return [
        f"c{i:02d}" for i, x in enumerate(rows("cities.tsv")) if x["split"] == "test"
    ]


def controlled():
    test = test_keys()
    if len(test) != 32:
        raise ValueError("wrong split")
    h1 = obj("h1.json")
    letters = obj("letter.json")
    counts = rows(ROOT / "tokens.tsv")
    headline = {}
    for model in NEURAL:
        scores = {r["key"]: r["scores"] for r in stream(f"controlled/{model}.jsonl")}
        h = []
        ls = []
        perf = []
        tied = []
        for key in test:
            x = scores[key]
            if len(x) != 8 or any(len(o) != 24 for o in x):
                raise AssertionError("bad shape")
            for style, order in itertools.product((0, 1), repeat=2):
                vals = []
                for frame, query in itertools.product((0, 1), repeat=2):
                    correct = 8 * style + 4 * frame + 2 * order + query
                    vals.append(win(x[query][correct] - x[query][correct ^ 1]))
                perf.append((style, order, mean(vals)))
            cells = [r[-1] for r in perf[-4:]]
            h.append((cells[2] - cells[3]) - (cells[0] - cells[1]))
            # The long form attached to the city noun. Both marks have fixed city order.
            for offset in (8, 12):
                for d0, d1 in ((offset, offset + 3), (offset + 2, offset + 1)):
                    margins = [q[d0] - q[d1] for q in x]
                    tie = abs(margins[0]) <= 1e-9 or abs(margins[1]) <= 1e-9
                    tied.append(tie)
                    one = win(margins[0]) + win(-margins[1])
                    rev = win(margins[0] - margins[1])
                    contrast = (margins[4] + margins[6] - margins[5] - margins[7]) / 2
                    ls.append(
                        [
                            one / 2,
                            rev,
                            win(contrast),
                            float(one == 2),
                            float(one == 1 and not tie),
                        ]
                    )
        label = ["single", "reverse", "head_balanced", "both", "same"]
        for m, values in zip(label, zip(*ls, strict=True), strict=True):
            equal(mean(values), letters[model][m]["mean"], model + " " + m)
        equal(mean(h), h1[model]["H1"]["mean"], "H1")
        equal(len(ls), 128)
        stats = [
            r
            for r in counts
            if r["model"] == model and r["split"] == "test" and r["style"] == "head"
        ]
        if (
            len(stats) != 1
            or not all(
                stats[0][a] == "128"
                for a in ("pairs", "multiset_match", "length_match")
            )
            or stats[0]["sequence_match"] != "0"
        ):
            raise AssertionError("token multiset")
        headline[model] = [mean(v) for v in zip(*ls, strict=True)]
        print(
            model,
            "single, reverse, four, both, same",
            *[round(v * 100, 3) for v in headline[model]],
            "ties",
            sum(tied),
        )
    for m, v in zip(
        label, zip(*(headline[t] for t in DENSE), strict=True), strict=True
    ):
        equal(mean(v), letters["dense"][m]["mean"], m)
    print("H1 and one-letter comparison verified")


def search(split):
    for name in DENSE:
        base = stream(f"{split}/{name}.pool.jsonl")
        run = stream(f"{split}_search/{name}.jsonl")
        if len(base) != len(run) * 2:
            raise AssertionError("pool size")
        for b, record in enumerate(run):
            q = record["qi"]
            for mode in (0, 1):
                k, s, f, o, i, method, _, hit0, hit1, _rank = base[2 * b + mode]
                identity = (
                    record["key"],
                    record["style"],
                    record["frame"],
                    record["order"],
                    q,
                )
                if identity != (k, s, f, o, i) or method != ("base", "reverse")[mode]:
                    raise AssertionError("mispaired search")
                j, _n, d = record["selected"][mode]
                equal(hit0, int(k == j))
                equal(hit1, int(k == j and i % 2 == d))
            # Re-rank first two results without knowing their labels.
            cand = record["candidate_scores"]
            ranked = sorted(cand, key=lambda item: item[1][q], reverse=True)[:2]
            ix = 4 + (q % 2)

            def val(u, ix=ix):
                return (u[1][ix] + u[1][ix + 2] - u[1][ix ^ 1] - u[1][(ix ^ 1) + 2]) / 2

            pick = max(ranked, key=val)[0]
            if pick != record["selected"][6]:
                raise AssertionError("incorrect top-2")
    print(split, "repeated retrieval and top-2 verified")


def news():
    groups = defaultdict(list)
    extract = rows(ROOT / "news.tsv")
    for k in ("hash", "uid"):
        if len({r[k] for r in extract}) != len(extract):
            raise AssertionError("duplicate " + k)
    for r in extract:
        if int(r["direction"]) != int(r["src"] > r["dst"]):
            raise AssertionError("label order")
        groups[r["key"]].append(int(r["direction"]))
    h = obj("h2.json")
    for name in NEURAL:
        values = []
        for r in stream(f"news/{name}.jsonl"):
            g = groups[r["key"]]
            alternatives = []
            for i, j in itertools.product(range(len(g)), repeat=2):
                if (g[i], g[j]) != (0, 1):
                    continue
                for q in (0, 4):
                    a, b = r["scores"][q : q + 2]
                    fwd = a[i] - a[j]
                    back = b[j] - b[i]
                    alternatives.append([(win(fwd) + win(back)) / 2, win(fwd + back)])
            values.append([mean(v) for v in zip(*alternatives, strict=True)])
        if len(values) != len(groups):
            raise AssertionError("missing group")
        for method, v in zip(
            ("base", "reverse"), zip(*values, strict=True), strict=True
        ):
            equal(mean(v), h[name][method]["mean"], name + " " + method)
    print("H2 verified on", len(groups), "groups", len(extract), "unique documents")


def stations():
    summary = obj("stations.json")
    names = rows("stations.tsv")
    if len({v for r in names for v in r.values()}) != 64:
        raise AssertionError("test city overlap")
    if any(
        int(r["clean_char"]) < 32 or int(r["clean_word"]) < 4
        for r in rows(ROOT / "invariants.tsv")
        if r["style"] == "far"
    ):
        raise AssertionError("surface leakage")
    for name in NEURAL:
        out = []
        for r in stream("stations/" + name + ".jsonl"):
            whole = r["whole"]
            line = r["line"]

            def scorefield(i, j, x=line):
                return x[i][j] - x[i ^ 1][j]

            # The far ticket contains lines A-source (col 4) and B-goal (col 7)
            # vs A-goal (col 5) and B-source (col 6). The line procedure ignores order.
            m = (
                scorefield(0, 4)
                + scorefield(3, 7)
                - scorefield(0, 5)
                - scorefield(3, 6)
            ) / 2
            both = []
            for j, k in [(4, 7), (6, 5)]:
                both.extend(
                    [win(whole[0][j] - whole[0][k]), win(whole[1][k] - whole[1][j])]
                )
            out.append([mean(both), win(m)])
        for method, v in zip(
            ("whole", "line_reverse"), zip(*out, strict=True), strict=True
        ):
            equal(mean(v), summary[name]["far"][method]["mean"], name + " " + method)
    print("Station experiment verified")


def format_control():
    import re
    from collections import Counter

    def encode(text, clean):
        s = text.lower()
        if clean:
            s = " ".join(re.findall(r"[^\W\d_]+", s))
        freq = Counter(
            sub
            for n in [3, 4, 5]
            for sub in zip(*(s[k:] for k in range(n)), strict=False)
        )
        norm = math.sqrt(sum(x * x for x in freq.values()))
        return {k: x / norm for k, x in freq.items()}

    def cos(q, d):
        return sum(c * d.get(k, 0) for k, c in q.items())

    records = rows(ROOT / "formats.tsv")
    for raw, field in [(False, False), (False, True), (True, True)]:
        hits = []
        base = []
        for row in rows("stations.tsv"):
            for a, b in [(row["a"], row["b"]), (row["b"], row["a"])]:
                template = (
                    "Қайдан: {}. Қайда: {}."
                    if field
                    else "{} қаласынан {} қаласына қалай жетуге болады?"
                )
                q = encode(template.format(a, b), not raw)
                r = encode(template.format(b, a), not raw)
                for t in ["Жолаушы {} келді.", "Ол {} жолға шықты."]:
                    for pair in [
                        (f"{a} қаласынан {b} қаласына", f"{a} қаласына {b} қаласынан"),
                        (f"{b} қаласына {a} қаласынан", f"{b} қаласынан {a} қаласына"),
                    ]:
                        d0, d1 = (encode(t.format(x), not raw) for x in pair)
                        base.append(win(cos(q, d0) - cos(q, d1)))
                        hits.append(
                            win(cos(q, d0) + cos(r, d1) - cos(q, d1) - cos(r, d0))
                        )
        for label, pred in [("reverse", hits), ("base", base)]:
            (meta,) = [
                a
                for a in records
                if a["model"] == ("char_raw" if raw else "char_clean")
                and a["split"] == "new"
                and a["format"] == ("fields" if field else "expanded")
                and a["method"] == label
            ]
            equal(len(pred), 256)
            equal(mean(pred), float(meta["acc"]))
            equal(pred.count(0.5) / len(pred), float(meta["ties"]))
        print(
            "fields" if field else "question",
            "verbatim" if raw else "clean",
            Counter(hits),
        )


def anchors():
    meta = obj("anchor.json")
    for name in NEURAL:
        whole = []
        single = []
        all_source = []
        all_goal = []
        for r in stream("stations/" + name + ".jsonl"):
            v = r["whole"]
            w = r["line"]
            for i, j in ((4, 7), (5, 6)):
                whole.append((v[0][i] - v[0][j]) * (v[1][i] - v[1][j]) > 0)
            for i, j in ((4, 7), (6, 5)):
                single.append(win((w[8][i] + w[9][j]) - (w[9][i] + w[8][j])))
            all_source.extend([w[8][i] - w[9][i] for i in [4, 6]])
            all_goal.extend([w[8][i] - w[9][i] for i in [5, 7]])
        equal(sum(whole), 64, "all 64 decisions unchanged")
        cross = [
            win(all_source[i] - all_goal[j])
            for i in range(64)
            for j in range(64)
            if i != j
        ]
        equal(mean(single), meta[name]["far"]["one_ticket"]["mean"])
        equal(mean(cross), meta[name]["far"]["cross"])
        print(
            name,
            sum(whole),
            "unchanged",
            sum(single),
            "/ 64 on one ticket",
            sum(cross),
            "/",
            len(cross),
            "recombinations",
        )


def specialized():
    names = ("base", "kaz")
    table = rows(ROOT / "kaz_summary.tsv")
    models = [obj("kaz_pair/" + name + ".meta.json") for name in names]
    if len({m["text_sha256"] for m in models}) != 1:
        raise ValueError("Different model inputs")
    groups = defaultdict(list)
    for row in rows(ROOT / "news.tsv"):
        groups[row["key"]].append(int(row["direction"]))
    for name in names:
        raw = stream(f"kaz_pair/{name}.jsonl")
        vals = defaultdict(list)
        for r in raw:
            z = r["scores"]
            if r["type"] == "whole":
                for l, ri in ((4, 7), (6, 5)):
                    vals["ticket", "far", "whole"].append(
                        (win(z[0][l] - z[0][ri]) + win(z[1][ri] - z[1][l])) / 2
                    )
            if r["type"] == "format_test":
                for l, ri in ((0, 3), (2, 1), (4, 7), (6, 5)):
                    vals["format_test", "short", "base"].extend(
                        (win(z[-2][l] - z[-2][ri]), win(z[-1][ri] - z[-1][l]))
                    )
            if r["type"] == "news":
                labels = groups[r["key"]]
                base = []
                rev = []
                for i, j in itertools.product(range(len(labels)), repeat=2):
                    if (labels[i], labels[j]) != (0, 1):
                        continue
                    for g in (0, 4):
                        f = z[g][i] - z[g][j]
                        b = z[g + 1][j] - z[g + 1][i]
                        base.extend((win(f), win(b)))
                        rev.append(win(f + b))
                vals["news", "average", "base"].append(mean(base))
                vals["news", "average", "reverse"].append(mean(rev))
        if len(vals) != 4:
            raise ValueError("Missing specialized groups")
        for spec, v in vals.items():
            (r,) = [
                row
                for row in table
                if (row["test"], row["query"], row["method"]) == spec
            ]
            equal(mean(v), float(r[name]), str(spec))
    print(
        "Specialized checkpoint verified. Inputs tokenized identically",
        models[0]["ids_sha256"] == models[1]["ids_sha256"],
    )


def formats_neural():
    table = rows(ROOT / "formats.tsv")
    for name in NEURAL:
        for part in ("new", "test"):
            data = stream(f"formats/{name}.jsonl")
            for form in ("fields", "expanded", "stripped"):
                v = []
                for row in data:
                    if row["key"].startswith("s") != (part == "new"):
                        continue
                    j = 2 * row["forms"].index(form)
                    f, r = row["scores"][j : j + 2]
                    for a, b in ((0, 3), (2, 1), (4, 7), (6, 5)):
                        v.append(win(f[a] - f[b] + r[b] - r[a]))
                (target,) = [
                    t
                    for t in table
                    if t["model"] == name
                    and t["split"] == part
                    and t["format"] == form
                    and t["method"] == "reverse"
                ]
                equal(len(v), 128)
                equal(mean(v), float(target["acc"]))
    print("Neural query format comparisons verified")


def reader():
    for row in rows(ROOT / "reader.tsv"):
        lst = rows(ROOT / "reader" / (row["model"] + "_test.tsv"))
        hits = []
        for r in lst:
            if r["mode"] != row["condition"]:
                continue
            i = int(r["doc"])
            origin = "a" if i in (0, 2) else "b"
            question = origin if r["role"] == "0" else ("a" if origin == "b" else "b")
            first = "a" if r["option"] == "0" else "b"
            correct = 0 if first == question else 1
            if correct != int(r["gold"]):
                raise AssertionError("answer key")
            hits.append(
                win((1 - 2 * correct) * (float(r["logit_a"]) - float(r["logit_b"])))
            )
        equal(len(hits), 512)
        equal(mean(hits), float(row["accuracy"]))
    print("Reader task verified")


def checksums(file):
    for line in Path(file).read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h:
            raise AssertionError(p)
    print("Verified", file)


def extended():
    from audit_extended import verification

    verification()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="*")
    args = p.parse_args()
    checksums("protocol.sha256")
    if Path("SHA256SUMS").exists():
        checksums("SHA256SUMS")
    actions = {
        "controlled": controlled,
        "stations": stations,
        "format": format_control,
        "anchor": anchors,
        "news": news,
        "reader": reader,
        "pool": lambda: search("controlled"),
        "news_pool": lambda: search("news"),
        "kaz": specialized,
        "format_models": formats_neural,
        "extended": extended,
    }
    for k in args.steps or actions:
        actions[k]()
