"""Build a small, blinded language review sheet or compare two completed sheets locally."""

import argparse
import csv
import io
import json
import random
from pathlib import Path

from challenge import DEST, SEED, gold

COLUMNS = [
    "id",
    "Запрос",
    "Текст A",
    "Текст B",
    "Ответ",
    "Язык запроса",
    "Язык A",
    "Язык B",
    "Замечание",
]
SHEET = DEST / "review.tsv"


def panel():
    rng = random.Random(SEED + 1)
    meta = gold(DEST / "answers.tsv")
    cases = {
        e["id"]: e
        for e in map(json.loads, (DEST / "cases.jsonl").read_text().splitlines())
    }
    chosen = []
    used = set()
    for group in ("journeys", "translations", "ticket_near", "ticket_far"):
        for letter in ("A", "B"):
            pool = [r for r in meta if r["set"] == group and r["answer"] == letter]
            rng.shuffle(pool)
            for _ in range(4):
                r = next(x for x in pool if x["item"] not in used)
                used.add(r["item"])
                chosen.append(cases[r["id"]])
    rng.shuffle(chosen)
    out = io.StringIO()
    w = csv.writer(out, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_ALL)
    w.writerow(COLUMNS)
    for x in chosen:
        w.writerow([x["id"], x["query"], x["A"], x["B"], "", "", "", "", ""])
    return out.getvalue()


def read(file):
    with Path(file).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    expected = list(csv.reader(io.StringIO(panel()), delimiter="\t"))
    if len(rows) != len(expected) or rows[0] != COLUMNS:
        raise ValueError("Missing header or rows")
    byid = {r[0]: r for r in rows[1:]}
    for ref in expected[1:]:
        r = byid[ref[0]]
        if len(r) != 9 or r[:4] != ref[:4]:
            raise ValueError("Unexpected change in question " + ref[0])
        if r[4] not in ("A", "B", "?", "0", "2") or not set(r[5:8]) <= {"1", "2", "3"}:
            raise ValueError("Check ratings for " + ref[0])
    return byid


def summarize(first, second):
    a, b = read(first), read(second)
    ref = {r["id"]: r["answer"] for r in gold(DEST / "answers.tsv")}
    return {
        "n": len(a),
        "exact_agreement": sum(a[k][4] == b[k][4] for k in a),
        "both_match_key": sum(a[k][4] == b[k][4] == ref[k] for k in a),
        "any_unusable_or_disputed": [
            k
            for k in a
            if a[k][4] != ref[k] or b[k][4] != ref[k] or "1" in a[k][5:8] + b[k][5:8]
        ],
        "natural_all_six": [k for k in a if set(a[k][5:8] + b[k][5:8]) == {"3"}],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        SHEET.write_text(panel(), encoding="utf-8-sig")
    elif len(args.files) == 2:
        print(json.dumps(summarize(*args.files), indent=2))
    elif args.files or SHEET.read_text(encoding="utf-8-sig") != panel():
        raise SystemExit("Supply two filled TSV files, or regenerate the template")
    else:
        print("Review sheet matches the 32 selected questions")
