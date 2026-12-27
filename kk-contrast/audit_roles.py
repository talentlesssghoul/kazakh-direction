"""Scalar checks of the two orthogonal interventions and language controls."""

import itertools
from collections import Counter
from pathlib import Path
from statistics import mean

from audit import ROOT, checksums, equal, obj, rows, stream, win


def vote(x, y):
    return "0" if abs(x - y) <= 1e-9 else "+" if x > y else "-"


def grid(z, j, frame, dir_, two, start, step):
    # Use document scores rather than precomputed margins. The first name in
    # the displayed query always defines the plus document in this function.
    f = 4 * frame + j
    first, second = (f, f + 3) if j == 0 else (f, f - 1)
    if dir_ == 1:
        first, second = second, first
    letters = []
    for query in (dir_, 3 - dir_):
        for base in (start, start + step):
            direct = z[base + query]
            reverse = z[base + (query ^ 1)]
            l = direct[first] - (reverse[first] if two else 0)
            r = direct[second] - (reverse[second] if two else 0)
            letters.append(vote(l, r))
    return "".join(letters)


def distinguish(a, b):
    return int(a + b in ("+-", "-+"))


def scalar_axes():
    checksums("axes-plan.sha256")
    counts = rows(ROOT / "axes_counts.tsv")
    axes = rows(ROOT / "axes.tsv")
    registry = {
        n: stream("colon/" + n + ".jsonl")
        for n in ("large", "base", "kaz", "e5", "qwen", "bge")
    }
    extra = stream("axes_large.jsonl")
    for r in axes:
        model, group, task, style, method = [
            r[n] for n in ("model", "list", "instruction", "family", "method")
        ]
        two = method == "contrast"
        frames = (0, 1) if style == "prior" else (2, 3)
        if group == "cldr73":
            raw = registry[model]
            start, step = 0, 4
            if obj("colon/" + model + ".meta.json")["forms"][:2] != ["1100", "0110"]:
                raise ValueError("unexpected colon grid")
        else:
            raw = {"earlier64": extra, "first32": extra[:32], "second32": extra[32:]}[
                group
            ]
            start, step = 12 * ("task", "generic", "kazakh", "plain").index(task), 6
        patterns = Counter(
            grid(d["scores"], j, frame, dr, two, start, step)
            for d, frame, j, dr in itertools.product(
                raw, frames, (0, 2), range(1 if two else 2)
            )
        )
        expected = {
            z["pattern"]: int(z["n"])
            for z in counts
            if all(
                r[k] == z[k]
                for k in ("model", "list", "instruction", "family", "method")
            )
        }
        if patterns != expected:
            raise ValueError("different four-cell counts", r, patterns, expected)
        c = n = 0
        for (a, b, e, f), k in patterns.items():
            c += k * (distinguish(a, b) + distinguish(e, f))
            n += k * (distinguish(a, e) + distinguish(b, f))
        total = patterns.total()
        equal(total, int(r["grids"]))
        equal(c / (2 * total), float(r["flip_colon"]))
        equal(n / (2 * total), float(r["flip_letter"]))
        equal((c - n) / (2 * total), float(r["gap"]))
        equal(patterns["++--"] / total, float(r["all_roles"]))
        equal(patterns["-+-+"] / total, float(r["all_colon_goal"]))
    print("Independent reconstruction of all four-cell response patterns passed")


def scalar_labels():
    checksums("labels-plan.sha256")
    grid = rows(ROOT / "labels.tsv")
    ids = set()
    actual = {}
    for model in ("large", "bge"):
        data = stream("labels/" + model + ".jsonl")
        meta = obj("labels/" + model + ".meta.json")
        ids.add(meta["inputs_sha256"])
        if len(data) != 73:
            raise ValueError("label data count")
        ordered = list(meta["labels"])
        if ordered != ["kk", "ru", "en", "kk_city"]:
            raise ValueError("label order")
        for r in grid:
            if r["model"] != model:
                continue
            method, lang = r["method"], r["language"]
            ix = ordered.index(lang) * 4
            off = 0 if r["family"] == "prior" else 8
            a = []
            for rec, j, dr in itertools.product(
                data, range(0, 8, 2), range(2 if method == "base" else 1)
            ):
                l = off + j
                k = l + 3 if j % 4 == 0 else l - 1
                z = rec["scores"][ix : ix + 4]
                if dr:
                    l, k = k, l
                margin = []
                for n in (dr, 3 - dr):
                    m = z[n][l] - z[n][k]
                    if method == "reverse":
                        m -= z[n ^ 1][l] - z[n ^ 1][k]
                    margin.append(m)
                x, y = margin
                a.append(
                    (
                        win(x),
                        win(-y),
                        int(x > 1e-9 and y < -1e-9),
                        int(win(x) == win(y) and win(y) != 0.5),
                    )
                )
            equal(len(a), int(r["n"]))
            for i, col in enumerate(("source", "goal", "strict", "same_winner")):
                equal(mean(v[i] for v in a), float(r[col]))
            actual[model, lang, r["family"], method] = [
                mean(v[i] for v in a) for i in range(2)
            ]
    equal(len(ids), 1)
    equal(len(grid), 32)
    for r in rows(ROOT / "labels_contrast.tsv"):
        key = (r["family"], r["method"])
        i = int(r["first_field"] == "goal")
        a, b = [actual[r["model"], k, *key][i] for k in (r["versus_kk"], "kk")]
        equal(a - b, float(r["delta"]))
    print("Native-label order and cross-language checks passed")


def scalar_roles():
    with Path("challenge/roles.jsonl").open() as f:
        import json

        records = {v["id"]: v for v in map(json.loads, f)}
    equal(len(records), 292)
    for row in rows("challenge/roles_key.tsv"):
        v = records[row["id"]]
        for i, q in enumerate(v["queries"]):
            parts = q.replace(".", "").replace(":", "").split()
            src = parts[parts.index("Қайдан") + 1]
            dst = parts[parts.index("Қайда") + 1]
            txt = v["passages"][int(row["forward"]) ^ (i % 2)]
            if src + " қаласынан" not in txt or dst + " қаласына " not in txt:
                raise ValueError("role key")
            if q.replace("Қайдан", "Қайда") != v["queries"][i ^ 3].replace(
                "Қайдан", "Қайда"
            ):
                raise ValueError("not a letter move")
    print("292 role cases verified")


if __name__ == "__main__":
    scalar_roles()
    scalar_axes()
    scalar_labels()
