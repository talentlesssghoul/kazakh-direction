"""Extract ordered endpoint mentions. The source texts stay outside the result bundle."""

import argparse
import csv
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict

from resources import RESULTS, ROOT
from stimuli import Pair, gazetteer

WORDS = r"[^\W\d_]+(?:-[^\W\d_]+)*"
MOVE = re.compile(
    r"\b(?:ұш\w*|әуе\w*|рейс\w*|жолаушы\w*|пойыз\w*|поезд\w*|автобус\w*|аттан\w*|сапар\w*|бағыт\w*|билет\w*|тасымал\w*|жөнел\w*|көш\w*|жолға|жеткіз\w*|қатына\w*|жүр\w*|кел\w*|барды|барып|баратын|қайтып|оралды|жол тарт\w*|шыққан|жетті|жеткен|апар\w*)\b",
    re.IGNORECASE,
)
SPLIT = re.compile(r"""(?<=[.?!…])\s+|[\r\n]+""")
SPACE = re.compile(r"\s+")
LETTERS = re.compile(WORDS)
MAX_PER_SIDE = 8


def patterns():
    forms = {}
    for item in gazetteer().values():
        for style, role in itertools.product(["short", "head"], [0, 1]):
            form = item.form(role, style)
            if form in forms:
                raise ValueError(form)
            forms[form] = (item.name, role, style)
    # Exact capitalisation is intentional. No generic suffix chopping here.
    sides = "|".join(re.escape(w) for w in sorted(forms, key=lambda s: -len(s)))
    return forms, re.compile(r"(?<![\w-])(?:" + sides + r")(?![\w-])")


FORMS, MATCH = patterns()


def extract(sentence):
    sentence = unicodedata.normalize("NFC", SPACE.sub(" ", sentence).strip())
    if not 22 <= len(sentence) <= 350 or not 5 <= len(sentence.split()) <= 38:
        return None
    if not MOVE.search(sentence):
        return None
    matches = list(MATCH.finditer(sentence))
    if len(matches) != 2:
        return None
    one, two = matches
    if sentence[one.end() : two.start()] != " ":
        return None
    a, ar, sa = FORMS[one.group()]
    b, br, sb = FORMS[two.group()]
    if ar == br or a == b or sentence.count(a) != 1 or sentence.count(b) != 1:
        return None
    # Require one direction, not a circular itinerary or a negative statement.
    if re.search(
        r"\b(?:кері|қайтар|емес|арқылы|болмайды|бармай\w*|ұшпай\w*|келмей\w*)\b",
        sentence,
        re.IGNORECASE,
    ):
        return None
    key = " ".join(LETTERS.findall(sentence.casefold()))
    h = hashlib.sha256(key.encode()).hexdigest()
    return {
        "src": b if ar else a,
        "dst": a if ar else b,
        "style": sa if sa == sb else "mixed",
        "order": "to" if ar else "from",
        "hash": h,
        "text": sentence,
    }


def scan(name):
    path = ROOT / name / (name + ".csv")
    if not (path.parent / "verified.json").exists():
        raise FileNotFoundError("Fetch and verify " + name + " first")
    csv.field_size_limit(2**29)
    n = 0
    hits = {}
    # Cheap prefilter for full articles before applying the full regex.
    ends = re.compile(
        r"(?:дан|ден|нан|нен|тан|тен|сынан)\s+[А-ЯӘҒҚҢӨҰҮҺІ]|(?:ға|ге|қа|ке|сына)\s+[А-ЯӘҒҚҢӨҰҮҺІ]"
    )
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for n, row in enumerate(reader, 1):
            if n % 500000 == 0:
                print(name, n, len(hits), flush=True)
            if row["predicted_language"] != "kaz":
                continue
            text = row["text"]
            if not ends.search(text):
                continue
            for sentence in SPLIT.split(text):
                if ends.search(sentence) and (r := extract(sentence)):
                    r["dataset"] = name
                    r["uid"] = row["id"]
                    hits.setdefault(r["hash"], r)
    dest = ROOT / (name + "-hits.jsonl")
    with dest.open("w") as out:
        for r in hits.values():
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        "rows",
        n,
        "unique",
        len(hits),
        "shape",
        Counter((r["order"], r["style"]) for r in hits.values()),
        flush=True,
    )


def collect(names):
    seen = set()
    normalized = set()
    by_route = defaultdict(list)
    counts = Counter()
    for name in names:
        with (ROOT / (name + "-hits.jsonl")).open() as f:
            rows = sorted((json.loads(line) for line in f), key=lambda r: r["hash"])
            for r in rows:
                if r["hash"] in normalized or r["uid"] in seen:
                    continue
                seen.add(r["uid"])
                normalized.add(r["hash"])
                counts[r["order"], r["style"]] += 1
                if r["order"] == "from":
                    by_route[(r["src"], r["dst"])].append(r)
    groups = []
    for a, b in sorted(by_route):
        if a >= b or (b, a) not in by_route:
            continue
        sides = [
            sorted(by_route[s], key=lambda r: r["hash"])[:MAX_PER_SIDE]
            for s in [(a, b), (b, a)]
        ]
        groups.append((a, b, sides))
    print(
        "Sources",
        names,
        "available",
        counts,
        "routes",
        len(by_route),
        "matched",
        len(groups),
        "documents",
        sum(len(x) + len(y) for a, b, (x, y) in groups),
        flush=True,
    )
    return groups


def build(names):
    groups = collect(names)
    export = []
    private = []
    for i, (a, b, sides) in enumerate(groups):
        for direction, docs in enumerate(sides):
            for r in docs:
                entry = {"key": f"n{i:03d}", "direction": direction, **r}
                private.append(entry)
                export.append({k: v for k, v in entry.items() if k != "text"})
    (ROOT / "news.json").write_text(json.dumps(private, ensure_ascii=False))
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "news.tsv"
    if export:
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(export[0]), delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(export)
    else:
        raise ValueError("No bidirectional examples")
    print("Manifest", hashlib.sha256(output.read_bytes()).hexdigest())


def news():
    lex = gazetteer()
    data = json.loads((ROOT / "news.json").read_text())
    meta = [{k: str(v) for k, v in row.items() if k != "text"} for row in data]
    with (RESULTS / "news.tsv").open() as f:
        if list(csv.DictReader(f, delimiter="\t")) != meta:
            raise ValueError("Mismatch between local corpus and frozen manifest")
    for k, g in itertools.groupby(data, key=lambda r: r["key"]):
        group = list(g)
        a, b = sorted([group[0]["src"], group[0]["dst"]])
        docs = [r["text"] for r in group]
        p = Pair(k, "news", "city", lex[a], lex[b])
        for r in group:
            if (r["src"], r["dst"]) != [(a, b), (b, a)][r["direction"]]:
                raise ValueError(k)
            if extract(r["text"])["hash"] != r["hash"]:
                raise ValueError(k)
        yield p, docs, [r["direction"] for r in group]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=["leipzig", "kazakhNews"])
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for ds in args.names:
        if not (ROOT / (ds + "-hits.jsonl")).exists():
            scan(ds)
    if args.build:
        build(args.names)
    else:
        collect(args.names)
