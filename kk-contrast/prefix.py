"""Predict the boundary effect before measuring recombined and artificial endpoint names."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from os.path import commonprefix
from pathlib import Path

from lexical import TOKEN
from resources import RESULTS, digest
from stimuli import Entity, Pair, rows

FORM = ("expanded", "fields")
WIDTHS = (3, 4, 5)
COLS = ((0, 3), (2, 1), (4, 7), (6, 5))
EPS = 1e-9


def names():
    s = [r[k] for f in ("cities.tsv", "stations.tsv") for r in rows(f) for k in "ab"]
    if len(set(s)) != 136 or len(s) != 136:
        raise ValueError(len(set(s)))
    return sorted(s)


def inputs(a, b):
    p = Pair("control", "new", "city", Entity(a, "", ""), Entity(b, "", ""))
    q = [p.query("head", i) for i in range(2)] + [
        f"Қайдан: {x}. Қайда: {y}." for x, y in [(a, b), (b, a)]
    ]
    d = [p.document("head", f, j) for f in range(2) for j in range(4)]
    return q, d


def examples():
    # The alphabet is disjoint from the surrounding template. Every code has the
    # same length and same last four symbols as its mate. They are not cities.
    alphabet = "ФЦЩЭЮХӨҰҺВ"
    q, d = inputs("", "")
    if any(c.lower() in "".join(q + d).lower() for c in alphabet):
        raise ValueError("Template overlap")
    for bank in (alphabet, alphabet[::-1]):
        for i in range(len(bank)):
            chars = bank[i:] + bank[:i]
            a = chars
            for h in range(5):
                b = chars[:h] + chars[h + 1] + chars[h] + chars[h + 2 :]
                if len(commonprefix((a, b))) != h or a[-4:] != b[-4:]:
                    raise ValueError((a, b))
                yield "code", a, b
    for a, b in itertools.combinations(names(), 2):
        yield "city", a, b


def partners():
    like = [(a, b) for a, b in itertools.combinations(names(), 2) if a[:3] == b[:3]]
    if len(like) != 15:
        raise ValueError("wrong matched group")
    aa, bb = (list(x) for x in zip(*like, strict=True))

    def valid(rot):
        return all(a[0] != b[0] for a, b in zip(aa, rot, strict=True)) and len(
            {tuple(sorted((a, b))) for a, b in zip(aa, rot, strict=True)}
        ) == len(aa)

    for shift in range(1, len(bb)):
        rot = bb[shift:] + bb[:shift]
        if valid(rot):
            break
    else:
        rot = bb[:]
        rng = random.Random(27122026)
        for _ in range(100000):
            rng.shuffle(rot)
            if valid(rot):
                break
        else:
            raise ValueError("No control")
    if Counter(rot) != Counter(bb):
        raise ValueError("Changed endpoints")
    return {"overlap": like, "control": list(zip(aa, rot, strict=True))}


def expected(width, h, field):
    # A distinguishing k-gram starts with j >= 1 characters of a cue,
    # a space and i > h characters of the following endpoint.
    result = 0
    for n in range(3, width + 1):
        for i in range(h + 1, n - 1):
            j = n - 1 - i
            result += -(int(j <= 2) + int(j == 1)) if field else 1
    return result


def sign(x):
    return 1 if x > EPS else -1 if x < -EPS else 0


def chunks(t, n):
    return Counter(t[i : i + n] for i in range(len(t) - n + 1))


def scores(q, d):
    words = [" ".join(TOKEN.findall(x.lower())) for x in q + d]
    size = [0] * len(words)
    dot = [[0] * 8 for _ in q]
    for n in WIDTHS:
        xs = [chunks(t, n) for t in words]
        for i, f in enumerate(xs):
            size[i] += sum(x * x for x in f.values())
        for i, u in enumerate(xs[:4]):
            for j, v in enumerate(xs[4:]):
                dot[i][j] += sum(x * v.get(k, 0) for k, x in u.items())
        cos = [
            [v / math.sqrt(size[i] * size[j + 4]) for j, v in enumerate(rr)]
            for i, rr in enumerate(dot)
        ]
        for field, f in enumerate(FORM):
            i = 2 * field
            for c, (g, b) in enumerate(COLS):
                raw = dot[i][g] - dot[i][b] - dot[i + 1][g] + dot[i + 1][b]
                norm = cos[i][g] - cos[i][b] - cos[i + 1][g] + cos[i + 1][b]
                yield n, field, f, c, raw, norm


def tab(file, header, data):
    with (RESULTS / file).open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(data)


def run(smoke=False):
    hsh, p = Path("prefix-plan.sha256").read_text().strip().split(maxsplit=1)
    if hsh != digest(Path(p)):
        raise ValueError("Changed plan")
    print("Prefix prediction", hsh, flush=True)
    table = defaultdict(Counter)
    errors = []
    raw_exact = Counter()
    factors = Counter()
    selected = []
    h = hashlib.sha256()
    for index, (kind, a, b) in enumerate(examples()):
        if smoke and kind != "code":
            break
        if index % 1500 == 0:
            print("Completed", index, flush=True)
        common = len(commonprefix((a.lower(), b.lower())))
        q, d = inputs(a, b)
        for n, i, f, c, raw, norm in scores(q, d):
            key = (kind, n, min(common, 3), f)
            row = table[key]
            y = expected(n, common, i)
            if kind == "code" and (raw != y or sign(norm) != sign(y)):
                raise ValueError((key, a, b, c, raw, norm, y))
            row["count"] += 1
            row[sign(norm)] += 1
            row["match"] += int(sign(norm) == sign(y))
            row["raw"] += int(sign(raw) == sign(y))
            row["exact"] += int(raw == y)
            row["norm_change"] += int(sign(norm) != sign(raw))
            factors[kind] += 1
            raw_exact[kind] += int(raw == y)
            line = [kind, a, b, common, n, f, c, y, raw, format(norm, ".12g")]
            h.update(
                json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode()
                + b"\n"
            )
            if sign(norm) != sign(y) or sign(raw) != sign(y):
                errors.append(line)
            if kind == "city" and common >= 3:
                selected.append(line)
    print(
        "Comparisons",
        factors,
        "predicted raw values",
        raw_exact,
        "exceptions",
        len(errors),
        flush=True,
    )
    summary = []
    for key, c in sorted(table.items()):
        summary.append(
            [
                *key,
                expected(key[1], key[2], key[-1] == "fields"),
                c["count"],
                c["match"],
                c["raw"],
                c["exact"],
                c["norm_change"],
                c[1],
                c[0],
                c[-1],
            ]
        )
    if smoke:
        return
    if factors != Counter(code=100 * 24, city=9180 * 24):
        raise ValueError("incomplete")
    headers = [
        "kind",
        "a",
        "b",
        "prefix",
        "max_n",
        "query",
        "column",
        "forecast_raw",
        "raw",
        "cosine",
    ]
    tab("prefix_exceptions.tsv", headers, errors)
    tab("prefix_three.tsv", headers, selected)
    tab(
        "prefix.tsv",
        [
            "kind",
            "max_n",
            "prefix_capped",
            "query",
            "forecast_raw",
            "comparisons",
            "cos_sign_matches",
            "raw_sign_matches",
            "exact_raw",
            "normalization_flips",
            "wins",
            "ties",
            "losses",
        ],
        summary,
    )
    meta = {
        "checks": dict(factors),
        "plan": hsh,
        "all_rows_sha256": h.hexdigest(),
        "code": digest(Path(__file__)),
        "dictionary": names(),
        "matched": partners(),
    }
    (RESULTS / "prefix.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args().smoke)
