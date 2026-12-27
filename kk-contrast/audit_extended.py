"""Independent stdlib recalculation of the follow-up effects using scalar score arithmetic."""

import hashlib
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from audit import DENSE, NEURAL, ROOT, checksums, equal, obj, rows, stream, win

SIX = (*NEURAL, "base", "kaz")
COLUMNS = ((0, 3), (2, 1), (4, 7), (6, 5))
METHODS = (
    "base",
    "reverse",
    "move_n",
    "balanced",
    "base_goal_first",
    "reverse_goal_first",
)


def filecheck(name, expected):
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
        raise AssertionError(name)


def load(section, name):
    meta = obj(f"{section}/{name}.meta.json")
    for p, sha in meta.get("sources", {}).items():
        filecheck(p, sha)
    raw = stream(f"{section}/{name}.jsonl")
    return meta, raw


def votes(a, b, c, d):
    return {
        "base": (win(a), win(-b)),
        "reverse": (win(a - b),),
        "move_n": (win(a - d), win(c - b)),
        "balanced": (win((a + c - b - d) / 2),),
        "base_goal_first": (win(c), win(-d)),
        "reverse_goal_first": (win(c - d),),
    }


def group_inputs(z, n, block):
    for i, j in COLUMNS:
        x, y = i + block * 8, j + block * 8
        m = [z[4 * n + k][x] - z[4 * n + k][y] for k in range(4)]
        if not all(map(math.isfinite, m)):
            raise AssertionError("non-finite")
        yield votes(*m)


def verify_grid(section="punctuation"):
    primary = section == "punctuation"
    table = rows(ROOT / (section + ".tsv"))
    facts = rows(ROOT / "punctuation_all.tsv") if primary else []
    grid = defaultdict(list)
    point = {}
    digests = set()
    sample = 32 if primary else 73
    for model in (*SIX, "large_cpu"):
        meta, raw = load(section, model)
        if model != "large_cpu":
            digests.add(meta["inputs_sha256"])
        if len(raw) != sample or len({r["key"] for r in raw}) != sample:
            raise AssertionError("missing names")
        for f, mask in enumerate(meta["forms"]):
            for shift, family in enumerate(("prior", "new")):
                for r in raw:
                    for all_votes in group_inputs(r["scores"], f, shift):
                        for method, v in all_votes.items():
                            grid[model, family, method, mask].extend(v)
        if not primary:
            evidence = rows(ROOT / section / (model + "_tokens.tsv"))
            equal(len(evidence), 4 * sample)
            if any(
                int(r["same_bag"]) != 1
                or int(r["identical"]) != 0
                or r["n"] != r["n_moved"]
                for r in evidence
            ):
                raise ValueError("colon position changed the token bag for " + model)
            if model == "bge" and any(
                r["paired_equal_of_16"] != "16" for r in evidence
            ):
                raise ValueError("BGE pair bag")
    if len(digests) != 1:
        raise ValueError("Input mismatches")
    for r in facts:
        v = grid[r["model"], r["family"], r["method"], r["mask"]]
        equal(len(v), int(r["comparisons"]))
        equal(mean(v), float(r["accuracy"]))
        equal(v.count(0.5), int(r["ties"]))
    for r in table:
        a, b = ("1111", "0000") if primary else (r["to"], r["from"])
        pref = (r["model"], r["family"], r["method"])
        u = grid[(*pref, a)]
        v = grid[(*pref, b)]
        equal(len(u), int(r["n"]))
        equal(len(v), len(u))
        equal(mean(u) - mean(v), float(r["delta"]))
        x, y = ("full", "bare") if primary else ("after", "before")
        for group, tag in ((u, x), (v, y)):
            equal(group.count(1), int(r[tag + "_hits"]))
            equal(mean(group), float(r[tag]))
        equal(sum(i > j for i, j in zip(u, v, strict=True)), int(r["improve"]))
        equal(sum(i < j for i, j in zip(u, v, strict=True)), int(r["damage"]))
        point[(*pref, a, b)] = mean(u) - mean(v)
    for k, v in grid.items():
        if k[0] == "large_cpu" and v != grid[("large", *k[1:])]:
            raise AssertionError("CPU decision mismatch " + str(k))
    if primary:
        for r in rows(ROOT / "punctuation_factorial.tsv"):
            pos = ["colon1", "period1", "colon2", "period2"].index(r["add"])
            kk = (r["model"], r["family"], r["method"])
            c = []
            for i in range(16):
                if i & (8 >> pos):
                    continue
                c.append(
                    mean(grid[(*kk, f"{i | (8 >> pos):04b}")])
                    - mean(grid[(*kk, f"{i:04b}")])
                )
            equal(mean(c), float(r["effect"]))
    print(
        section,
        "verified",
        len(table),
        "contrasts,",
        len(facts),
        "score cells, CPU vs MPS checked",
    )


def verify_prefix():
    checksums("prefix-plan.sha256")
    t = rows(ROOT / "prefix.tsv")
    masks = defaultdict(Counter)
    for r in t:
        p = int(r["prefix_capped"])
        n = int(r["max_n"])
        if r["kind"] == "code":
            count = int(r["comparisons"])
            equal(count, int(r["exact_raw"]))
            equal(count, int(r["cos_sign_matches"]))
        z = masks[r["kind"], n, r["query"]]
        for k in ("wins", "ties", "losses", "comparisons"):
            z[k] += int(r[k])
        equal(sum(int(r[v]) for v in ("wins", "ties", "losses")), int(r["comparisons"]))
        if p >= n - 2:
            equal(int(r["forecast_raw"]), 0)
    equal(masks["city", 5, "expanded"]["wins"], 36660)
    equal(masks["city", 5, "fields"]["losses"], 36658)
    for (kind, n, q), d in masks.items():
        equal(d["comparisons"], (100 if kind == "code" else 9180) * 4)
    exc = [r for r in rows(ROOT / "prefix_exceptions.tsv") if r["max_n"] == "5"]
    equal(len(exc), 26)
    equal(len([r for r in exc if int(r["raw"]) == 0]), 12)
    summ = rows(ROOT / "prefix_models.tsv")
    for name in NEURAL:
        _meta, rs = load("prefix_models", name)
        for r in summ:
            if r["model"] != name:
                continue
            i = 0 if r["query"] == "expanded" else 2
            val = []
            for entry in rs:
                if entry["set"] != r["set"]:
                    continue
                scores = entry["scores"]
                for x, y in COLUMNS:
                    a, b = [q[x] - q[y] for q in scores[i : i + 2]]
                    val.extend(votes(a, b, 0, 0)[r["method"]])
            equal(mean(val), float(r["accuracy"]))
    print("Prefix counts and neural comparisons checked")


def verify_layout():
    table = rows(ROOT / "layouts.tsv")
    for name in NEURAL:
        meta, records = load("layouts", name)
        filecheck("layout_check.py", meta["source"])
        for row in table:
            if row["model"] != name:
                continue
            v = []
            j = ("ticket", "no_heading", "explicit", "simple_rows", "sentence").index(
                row["layout"]
            ) * 4
            qi = 0 if row["query"] == "city" else 2
            for r in records:
                for left, right in COLUMNS[:2]:
                    a, b = [
                        q[left + j] - q[right + j] for q in r["scores"][qi : qi + 2]
                    ]
                    v.append(
                        [
                            (win(a) + win(-b)) / 2,
                            win(a - b),
                            int(a > 1e-9 and b < -1e-9),
                        ]
                    )
            equal(len(v), 64)
            for col, label in enumerate(("acc", "reverse", "both")):
                equal(mean(x[col] for x in v), float(row[label]))
    print("Layout and station-query controls checked")


def verify_context():
    checksums("context-plan.sha256")
    keys = defaultdict(list)
    for r in rows(ROOT / "news.tsv"):
        keys[r["key"]].append(int(r["direction"]))
    ref = rows(ROOT / "context.tsv")
    hashes = set()
    for model in SIX:
        meta, raw = load("context", model)
        hashes.add(meta["inputs_sha256"])
        results = defaultdict(list)
        for r in raw:
            d = keys[r["key"]]
            g = r["scores"]
            equal(len(g), 8)
            if not all(len(row) == 5 * len(d) for row in g):
                raise ValueError("context columns")
            for l, data in enumerate(("original", "short", "head")):
                sides = defaultdict(list)
                if l == 0:
                    for i, j in itertools.product(range(len(d)), repeat=2):
                        if d[i] == 0 and d[j] == 1:
                            sides[0].append((5 * i, 5 * j))
                else:
                    for i, dir_ in enumerate(d):
                        sides[dir_].append((5 * i + 2 * l - 1, 5 * i + 2 * l))
                for ix in (0, 1):
                    by_side = defaultdict(list)
                    for positions in sides.values():
                        v = defaultdict(list)
                        for p, q in positions:
                            m = [c[p] - c[q] for c in g[ix * 4 : ix * 4 + 4]]
                            for method, w in votes(*m).items():
                                v[method].extend(w)
                        for method, vv in v.items():
                            by_side[method].append(mean(vv))
                    for method, vv in by_side.items():
                        results[data, method, ix].append(mean(vv))
        for row in ref:
            if row["model"] != model:
                continue
            a, b = [results[row["data"], row["method"], i] for i in (0, 1)]
            equal(len(a), len(keys))
            equal(mean(a), float(row["full"]))
            equal(mean(b), float(row["bare"]))
            equal(mean(a) - mean(b), float(row["effect"]))
    if len(hashes) != 1:
        raise ValueError("context hashes")
    print("Original vs rewritten text, all field effects verified")


def verify_weights():
    checksums("weights-plan.sha256")
    checksums("crossover-plan.sha256")
    a, b = [obj("weights/meta.json")[k] for k in ("base", "kaz")]
    for k in ("ids_sha256", "parameters", "text_sha256", "count", "scored"):
        if a[k] != b[k]:
            raise ValueError(k)
    filecheck("weights.py", a["code"])
    counts = defaultdict(list)
    for r in stream("weights/scores.jsonl"):
        for ix, mask in enumerate(("1111", "0000")):
            for f, fam in enumerate(("prior", "new")):
                for cell in group_inputs(r["scores"], ix, f):
                    for method, v in cell.items():
                        counts[r["q"], r["d"], fam, method, mask].extend(v)
    for r in rows(ROOT / "weights/mixed.tsv"):
        data = counts[r["query"], r["document"], r["family"], r["method"], r["mask"]]
        equal(mean(data), float(r["accuracy"]))
        equal(len(data), int(r["n"]))
    facts = rows(ROOT / "punctuation.tsv")
    for r in rows(ROOT / "weights/crossover.tsv"):
        v = {
            s["model"]: (float(s["full"]), float(s["bare"]))
            for s in facts
            if s["family"] == r["family"] and s["method"] == r["method"]
        }
        a, b = v["base"]
        c, d = v["kaz"]
        deltas = {
            "base_full_minus_bare": a - b,
            "kaz_full_minus_bare": c - d,
            "base_minus_kaz_full": a - c,
            "base_minus_kaz_bare": b - d,
            "interaction": a - b - c + d,
        }
        equal(deltas[r["contrast"]], float(r["mean"]))
    print("Matched checkpoints and interaction verified")


def verify_decode():
    for r in rows(ROOT / "greedy.tsv"):
        name = r["model"]
        g = obj(f"reader/{name}_greedy.json")
        filecheck("decode.py", g["code"])
        meta = obj(f"reader/{name}_test.json")
        data = [s for s in g["answers"] if s["key"][1] == r["mode"]]
        equal(len(data), int(r["total"]))
        correct = sum(
            s["tokens"] == [meta["AB"[s["key"][-1]]]] and s["eos"] for s in data
        )
        equal(correct, int(r["exact_correct"]))
        equal(sum(not s["eos"] for s in data), int(r["truncated"]))
    filecheck("prefill.py", obj("reader/qwen2b_prefill.json")["script"])
    sample = rows(ROOT / "reader/qwen2b_prefill.tsv")
    for row in rows(ROOT / "prefill.tsv"):
        v = [r for r in sample if r["mode"] == row["mode"]]
        equal(len(v), 512)
        equal(
            mean(
                win(
                    (float(r["logit_a"]) - float(r["logit_b"]))
                    * (1 - 2 * int(r["gold"]))
                )
                for r in v
            ),
            float(row["forced"]),
        )
        equal(
            mean(int(r["top_a"]) + int(r["top_b"]) for r in v), float(row["letter_top"])
        )
    print("Greedy responses and prefill checked")


def verify_news_position():
    checksums("news-fields-plan.sha256")
    keys = defaultdict(list)
    for r in rows(ROOT / "news.tsv"):
        keys[r["key"]].append(int(r["direction"]))
    table = rows(ROOT / "news_fields.tsv")
    hashes = set()
    for model in SIX:
        meta, raw = load("news_fields", model)
        hashes.add(meta["inputs_sha256"])
        scores = defaultdict(list)
        for r in raw:
            directions = keys[r["key"]]
            for j in range(6):
                results = []
                for i, l in itertools.product(range(len(directions)), repeat=2):
                    if directions[i] or not directions[l]:
                        continue
                    u, v = r["scores"][2 * j : 2 * j + 2]
                    x = u[i] - u[l]
                    y = v[l] - v[i]
                    results.append(((win(x) + win(y)) / 2, win(x + y)))
                scores[j // 2, j % 2, "base"].append(mean(x[0] for x in results))
                scores[j // 2, j % 2, "reverse"].append(mean(x[1] for x in results))
        for row in table:
            if row["model"] != model:
                continue
            for j, t in enumerate(("before", "after")):
                v = scores[("kk", "ru", "en").index(row["labels"]), j, row["method"]]
                equal(len(v), 71)
                equal(mean(v), float(row[t]))
    equal(len(hashes), 1)
    equal(len(table), 36)
    print("Unedited passages and three query label languages checked")


def verify_cascade():
    for split in ("controlled", "news"):
        bge = {r["key"]: r["scores"] for r in stream(f"{split}/bge.jsonl")}
        extra = {tuple(r[:4]): r[-1] for r in obj(split + "_cascade.json")["extra"]}
        used = set()
        group = defaultdict(list)
        for model in DENSE:
            raw = stream(f"{split}_search/{model}.jsonl")
            for z in raw:
                pair = z["key"]
                qi = z["qi"]
                ok = []
                score = []
                for doc, i, y in z["top8"][:2]:
                    if doc == pair:
                        score.append(bge[pair][qi][i])
                    else:
                        ix = (pair, qi, doc, i)
                        used.add(ix)
                        score.append(extra[ix])
                    ok.append(int(doc == pair and y == qi % 2))
                if z["style"] == "head" and {t[0] for t in z["top8"][:2]} != {pair}:
                    raise AssertionError("pair coverage")
                for m in ("dense", model):
                    group[m, z["style"], qi // 4].append(
                        [ok[0], max(ok), ok[int(score[0] < score[1])]]
                    )
        if set(extra) != used:
            raise AssertionError("extra BGE scores")
        for row in rows(ROOT / (split + "_cascade.tsv")):
            g = group[row["model"], row["style"], int(row["query"])]
            for j, k in enumerate(["base", "top2_oracle", "bge_on_two"]):
                equal(mean(r[j] for r in g), float(row[k]))
    print("BGE top-two cascade and exact candidate coverage checked")


def verify_blind():
    for name, prefix, num in (("fields", "field", 128), ("colon", "colon", 292)):
        blind = {
            z["id"]: z for z in stream_from_path(Path("challenge") / (name + ".jsonl"))
        }
        ref = rows(Path("challenge") / (prefix + "_key.tsv"))
        equal(len(ref), num)
        equal(len(blind), num)
        for r in ref:
            t = blind[r["id"]]
            if Counter(t["passages"][0]) != Counter(t["passages"][1]):
                raise ValueError("letter bags")
            for j, q in enumerate(t["queries"]):
                s = q.replace(":", "").replace(".", "").split()
                answer = int(r["forward"]) ^ (j % 2)
                if (
                    s[1] + " қаласынан" not in t["passages"][answer]
                    or s[3] + " қаласына " not in t["passages"][answer]
                ):
                    raise AssertionError("field key")
                if prefix == "colon" and Counter(q) != Counter(t["queries"][j ^ 2]):
                    raise AssertionError("colon")
    print("420 field-format rows and their blinded keys verified")


def stream_from_path(path):
    import json

    return [json.loads(s) for s in path.read_text().splitlines()]


def verification():
    from audit_roles import scalar_axes, scalar_labels, scalar_roles

    scalar_roles()
    scalar_axes()
    scalar_labels()
    for h in ("before-scores.sha256", "punctuation-plan.sha256", "colon-plan.sha256"):
        checksums(h)
    verify_layout()
    verify_blind()
    verify_cascade()
    verify_news_position()
    verify_prefix()
    verify_grid()
    verify_grid("colon")
    verify_decode()
    verify_weights()
    verify_context()


if __name__ == "__main__":
    verification()
