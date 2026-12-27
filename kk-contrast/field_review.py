"""Balanced field review pilot. Each reviewer sees each held-out city pair once."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import random
from pathlib import Path

from fields import records
from review import COLUMNS, DEST, SEED


def pilot(colon=False, roles=False):
    prefix = "v" if colon or roles else "u"
    rng = random.Random(SEED)
    ix = {(row[1], row[2]): (item, row[3]) for item, row in records(colon, roles)}
    config = list(itertools.product(range(2), repeat=5))
    rng.shuffle(config)
    test = []
    for i, (frame, order, bare, direction, answer) in enumerate(config):
        item, orig = ix[f"{prefix}{i + (32 if roles else 0):02d}", frame * 2 + order]
        swap = answer ^ direction ^ orig
        text = [
            item["queries"][bare * 2 + direction],
            item["passages"][swap],
            item["passages"][swap ^ 1],
        ]
        k = hashlib.sha256("\n".join(text).encode()).hexdigest()[:16]
        test.append(([k, *text, "", "", "", "", ""], "AB"[answer]))
    rng.shuffle(test)
    return test


def blank(colon=False, roles=False):
    output = io.StringIO()
    w = csv.writer(output, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
    w.writerow(COLUMNS)
    w.writerows(t for t, _ in pilot(colon, roles))
    return output.getvalue()


def read(path, colon=False, roles=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.reader(f, delimiter="\t"))
    if len(sheet) != 33 or sheet[0] != COLUMNS:
        raise ValueError("Expected 32 rows and an unchanged header")
    ix = {r[0]: r for r in sheet[1:] if len(r) == len(COLUMNS)}
    is_ref = {r[0] for r, _ in pilot(colon, roles)}
    if len(ix) != 32 or set(ix) != is_ref:
        raise ValueError("IDs")
    for r, _ in pilot(colon, roles):
        item = ix[r[0]]
        if (
            item[:4] != r[:4]
            or item[4] not in ("A", "B", "0", "2", "?")
            or set(item[5:8]) - {"1", "2", "3"}
        ):
            raise ValueError(f"Review row {r[0]}")
    return ix


def result(x, y, colon=False, roles=False):
    a, b = read(x, colon, roles), read(y, colon, roles)
    return {
        "n": len(a),
        "same_label": sum(a[k][4] == b[k][4] for k in a),
        "joint_gold": sum(
            a[r[0]][4] == b[r[0]][4] == correct for r, correct in pilot(colon, roles)
        ),
        "review": [
            r[0]
            for r, correct in pilot(colon, roles)
            if any(
                answers[r[0]][4] != correct or "1" in answers[r[0]][5:8]
                for answers in (a, b)
            )
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*")
    p.add_argument("--export", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--colon", action="store_true")
    group.add_argument("--roles", action="store_true")
    args = p.parse_args()
    panel = DEST / (
        "roles_review.tsv"
        if args.roles
        else "colon_review.tsv"
        if args.colon
        else "field_review.tsv"
    )
    if args.export:
        panel.write_text(blank(args.colon, args.roles), encoding="utf-8-sig")
    elif len(args.files) == 2:
        print(
            json.dumps(
                result(*args.files, colon=args.colon, roles=args.roles), indent=2
            )
        )
    elif args.files or panel.read_text(encoding="utf-8-sig") != blank(
        args.colon, args.roles
    ):
        raise SystemExit("Provide two sheets, or check the archived blank sheet")
    else:
        print("Balanced field review template verified")
