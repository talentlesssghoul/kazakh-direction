"""Field-format, colon and role tests for any scoring model. Standard library only."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from stimuli import Entity, Pair, rows

DEST = Path("challenge")
VARIANTS = ("full", "bare")
COLS = [(0, 3), (2, 1), (4, 7), (6, 5)]


def records(colon=False, roles=False):
    colon = colon or roles
    count = 292 if colon else 128
    prefix = "v" if colon else "u"
    rng = random.Random(27122026)
    swaps = [0, 1] * (count // 2)
    rng.shuffle(swaps)
    data = []
    for i, r in enumerate(rows("external.tsv" if colon else "holdout.tsv")):
        a, b = (Entity(r[k], "", "") for k in ("a", "b"))
        p = Pair(f"{prefix}{i:02d}", "holdout", "city", a, b)
        q = []
        templates = (
            ("Қайдан {}. Қайда: {}", "Қайдан: {}. Қайда {}")
            if colon
            else ("Қайдан: {}. Қайда: {}.", "Қайдан {} Қайда {}")
        )
        for template in templates:
            q.extend(
                template.format(x, y) for x, y in ((a.name, b.name), (b.name, a.name))
            )
        if roles:
            q = [
                f"{x}: {u}. {y}: {v}."
                for x, u, y, v in (
                    ("Қайдан", a.name, "Қайда", b.name),
                    ("Қайдан", b.name, "Қайда", a.name),
                    ("Қайда", b.name, "Қайдан", a.name),
                    ("Қайда", a.name, "Қайдан", b.name),
                )
            ]
        docs = [p.document("head", f, j) for f in range(2) for j in range(4)]
        for j, columns in enumerate(COLS):
            swap = swaps[i * 4 + j]
            pair = [docs[columns[swap]], docs[columns[swap ^ 1]]]
            item = {"queries": q, "passages": pair}
            s = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
            k = hashlib.sha256(s.encode()).hexdigest()[:16]
            data.append(({"id": k, **item}, [k, p.key, j, swap]))
    rng.shuffle(data)
    if len(data) != count or len({m["id"] for m, _ in data}) != count:
        raise ValueError("expected unique cases")
    return data


def export(check, colon=False, roles=False):
    colon = colon or roles
    items = records(colon, roles)
    for name, t in [
        (
            "roles.jsonl" if roles else "colon.jsonl" if colon else "fields.jsonl",
            "".join(
                json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n"
                for x, _ in items
            ),
        ),
        (
            "roles_key.tsv" if roles else "colon_key.tsv" if colon else "field_key.tsv",
            "id\tkey\tcolumn\tforward\n"
            + "".join("\t".join(map(str, v)) + "\n" for _, v in items),
        ),
    ]:
        path = DEST / name
        if check:
            if path.read_text() != t:
                raise ValueError("stale " + name)
        else:
            path.write_text(t)
    print("Field benchmark", "verified" if check else "written", len(items))


def read(path):
    out = {}
    for i, s in enumerate(Path(path).read_text().splitlines(), 1):
        r = json.loads(s)
        if set(r) != {"id", "scores"} or not isinstance(r["id"], str) or r["id"] in out:
            raise ValueError(f"Invalid ID or fields at line {i}")
        a = r["scores"]
        if (
            not isinstance(a, list)
            or len(a) != 4
            or not all(isinstance(v, list) and len(v) == 2 for v in a)
        ):
            raise ValueError("Scores must have four rows and two columns")
        if any(
            type(t) not in (float, int) or not math.isfinite(t) for v in a for t in v
        ):
            raise ValueError("A finite number is required")
        out[r["id"]] = a
    return out


def key(colon=False, roles=False):
    colon = colon or roles
    count = 292 if colon else 128
    with (
        DEST
        / ("roles_key.tsv" if roles else "colon_key.tsv" if colon else "field_key.tsv")
    ).open() as f:
        data = list(csv.DictReader(f, delimiter="\t"))
    if len(data) != count or len({r["id"] for r in data}) != count:
        raise ValueError("key")
    return data


def archive(name, colon=False, roles=False):
    colon = colon or roles
    path = Path("results/colon" if colon else "results/punctuation")
    rows_by_key = {
        r["key"]: r["scores"]
        for r in map(json.loads, (path / (name + ".jsonl")).read_text().splitlines())
    }
    forms = json.loads((path / (name + ".meta.json")).read_text())["forms"]
    out = {}
    for row in key(colon, roles):
        raw = rows_by_key[row["key"]]
        cols = COLS[int(row["column"])]
        if int(row["forward"]):
            cols = cols[::-1]
        if roles:
            out[row["id"]] = [
                [raw[4 * forms.index("1111") + i][j] for j in cols] for i in range(4)
            ]
            continue
        out[row["id"]] = [
            [raw[4 * forms.index(form) + i][j] for j in cols]
            for form in (("0110", "1100") if colon else ("1111", "0000"))
            for i in range(2)
        ]
    return out


def score(pred, colon=False, roles=False):
    colon = colon or roles
    data = key(colon, roles)
    variants = ("after_goal", "after_source") if colon else VARIANTS
    if roles:
        variants = ("source_first", "goal_first")
    if set(pred) != {v["id"] for v in data}:
        raise ValueError("Mismatched IDs")
    cells = defaultdict(list)

    def win(v):
        return 0.5 if abs(v) <= 1e-9 else float(v > 0)

    for r in data:
        x = pred[r["id"]]
        j = int(r["forward"])
        for i, kind in enumerate(variants):
            f, b = x[2 * i : 2 * i + 2]
            a = f[j] - f[j ^ 1]
            z = b[j ^ 1] - b[j]
            if not all(math.isfinite(t) for t in [a, z, a + z]):
                raise ValueError("overflow")
            cells["one_query", kind].extend([win(a), win(z)])
            cells["subtract_reverse", kind].append(win(a + z))
    stats = {}
    for (k, t), v in cells.items():
        stats.setdefault(k, {})[t] = {
            "n": len(v),
            "wins": v.count(1),
            "ties": v.count(0.5),
            "accuracy": sum(v) / len(v),
        }
    for d in stats.values():
        d["gap_pp"] = 100 * (d[variants[0]]["accuracy"] - d[variants[1]]["accuracy"])
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--colon", action="store_true")
    opts.add_argument("--roles", action="store_true")
    sp = p.add_subparsers(dest="task", required=True)
    for cmd in ("export", "check"):
        sp.add_parser(cmd)
    sp.add_parser("score").add_argument("file", type=Path)
    sp.add_parser("replay").add_argument(
        "model", choices=("e5", "large", "qwen", "bge", "base", "kaz")
    )
    a = p.parse_args()
    if a.task in ("export", "check"):
        export(a.task == "check", a.colon, a.roles)
    else:
        print(
            json.dumps(
                score(
                    read(a.file)
                    if a.task == "score"
                    else archive(a.model, a.colon, a.roles),
                    a.colon,
                    a.roles,
                ),
                indent=2,
            )
        )
