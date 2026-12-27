"""Export and score a paired blind test. Scoring uses only the Python standard library."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DEST = Path("challenge")
SEED = 27122026
TIE = "tie"


def stimuli():
    # Generation uses the local design helpers. No weights or news text are included.
    from stimuli import pairs, rows

    for p in pairs():
        if p.split == "demo":
            continue
        domain = "journeys" if p.split == "test" else "translations"
        docs = p.documents()
        for frame in (0, 1):
            for flip in (0, 1):
                off = 8 + frame * 4
                first = off + (2 if flip else 0)
                other = off + (1 if flip else 3)
                yield (
                    domain,
                    p.key,
                    frame,
                    flip,
                    [p.query("short", i) for i in range(2)],
                    [docs[first], docs[other]],
                )
    # Import only at generation time. A scored submission needs no model installation.
    from stations import documents, whole

    for i, r in enumerate(rows("stations.tsv")):
        a, b = r["a"], r["b"]
        for shape in ("near", "far"):
            docs = documents(a, b, shape)
            for flip in (0, 1):
                yield (
                    "ticket_" + shape,
                    f"s{i:02d}",
                    0,
                    flip,
                    [whole(a, b, "near", j) for j in range(2)],
                    [docs[2 if flip else 0], docs[1 if flip else 3]],
                )


def records():
    rng = random.Random(SEED)
    generated = list(stimuli())
    buckets = defaultdict(list)
    for record in generated:
        buckets[record[0]].append(record)
    out = []
    for part, items in buckets.items():
        if len(items) % 2:
            raise ValueError(part)
        swaps = [0, 1] * (len(items) // 2)
        rng.shuffle(swaps)
        for (name, key, frame, flip, qs, docs), swap in zip(items, swaps, strict=True):
            if Counter(docs[0]) != Counter(docs[1]) or Counter(
                docs[0].split()
            ) != Counter(docs[1].split()):
                raise ValueError("Unbalanced distractor")
            if docs[0] == docs[1] or qs[0] == qs[1]:
                raise ValueError("Identical documents or queries")
            group = f"{name}_{key}_{frame}_{flip}"
            for direction, query in enumerate(qs):
                item = {"query": query, "A": docs[swap], "B": docs[1 - swap]}
                h = hashlib.sha256(
                    json.dumps(item, ensure_ascii=False, sort_keys=True).encode()
                ).hexdigest()[:16]
                label = "AB"[direction ^ swap]
                out.append(({"id": h, **item}, [h, name, key, group, label]))
    rng.shuffle(out)
    if len({v["id"] for v, _ in out}) != len(out):
        raise ValueError("ID collision")
    return out


def rendered():
    data = records()
    cases = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row, _ in data
    )
    key = "id\tset\titem\tgroup\tanswer\n" + "".join(
        "\t".join(meta) + "\n" for _, meta in data
    )
    return {"cases.jsonl": cases, "answers.tsv": key}


def predictions(path):
    out = {}
    for i, s in enumerate(Path(path).read_text().splitlines(), 1):
        entry = json.loads(s)
        if set(entry) != {"id", "answer"}:
            raise ValueError(f"Line {i}: require id and answer only")
        k = entry["id"]
        if k in out or not isinstance(k, str):
            raise ValueError(f"Line {i}: duplicate or invalid ID")
        a = entry["answer"]
        if a not in ("A", "B", TIE):
            raise ValueError(f"Line {i}: expected A, B or tie")
        out[k] = a
    return out


def gold(path):
    with Path(path).open() as f:
        items = list(csv.DictReader(f, delimiter="\t"))
    if len({r["id"] for r in items}) != len(items):
        raise ValueError("Bad key")
    return items


def score(items, pred):
    if set(pred) != {r["id"] for r in items}:
        raise ValueError("Missing or extra IDs, refusing to change the denominator")
    units = defaultdict(lambda: defaultdict(dict))
    for r in items:
        pair = units[r["set"]][r["group"]]
        if r["answer"] in pair:
            raise ValueError("Duplicate side")
        pair[r["answer"]] = pred[r["id"]]
    out = {}
    for name, groups in sorted(units.items()):
        both = one = correct = ties = repeat = 0
        for values in groups.values():
            if set(values) != {"A", "B"}:
                raise ValueError("Incomplete direction pair")
            hits = sum(x == y for x, y in values.items())
            ties += sum(v == TIE for v in values.values())
            both += hits == 2
            one += hits == 1
            correct += hits
            repeat += values["A"] == values["B"] != TIE
        count = len(groups)
        out[name] = {
            "queries": 2 * count,
            "pairs": count,
            "strict_hits": correct,
            "ties": ties,
            "accuracy": (correct + 0.5 * ties) / (2 * count),
            "both_correct_rate": both / count,
            "same_document_rate": repeat / count,
        }
    return out


def saved_predictions(dest, model):
    """Apply an archived baseline to the challenge using recorded scores only."""
    items = gold(dest / "answers.tsv")
    cases = {
        v["id"]: v
        for v in map(json.loads, (dest / "cases.jsonl").read_text().splitlines())
    }
    from stations import documents, whole
    from stimuli import pairs, rows

    pairs_by_key = {p.key: p for p in pairs()}
    station_names = list(rows("stations.tsv"))
    raw = {}
    for kind in ("controlled", "stations"):
        raw[kind] = {
            r["key"]: r
            for r in map(
                json.loads,
                Path("results", kind, model + ".jsonl").read_text().splitlines(),
            )
        }
    out = {}
    for item in items:
        k = item["item"]
        x = cases[item["id"]]
        if k.startswith("s"):
            row = station_names[int(k[1:])]
            a, b = row["a"], row["b"]
            docs = documents(a, b, "near") + documents(a, b, "far")
            q = [whole(a, b, "near", j) for j in (0, 1)]
            y = raw["stations"][k]["whole"]
        else:
            p = pairs_by_key[k]
            docs = p.documents()
            q = p.queries()
            y = raw["controlled"][k]["scores"]
        v = y[q.index(x["query"])]
        gap = v[docs.index(x["A"])] - v[docs.index(x["B"])]
        out[x["id"]] = TIE if abs(gap) <= 1e-9 else ("A" if gap > 0 else "B")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "check", "score", "replay"])
    parser.add_argument("file", nargs="?")
    parser.add_argument("--dir", type=Path, default=DEST)
    args = parser.parse_args()
    if args.action in ("export", "check"):
        for filename, text in rendered().items():
            path = args.dir / filename
            if args.action == "export":
                args.dir.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            if path.read_text() != text:
                raise SystemExit("Outdated " + filename)
            print(
                filename,
                len(text.splitlines()),
                hashlib.sha256(text.encode()).hexdigest(),
            )
    else:
        if not args.file:
            parser.error("Give predictions.jsonl or the archived model key")
        pred = (
            predictions(args.file)
            if args.action == "score"
            else saved_predictions(args.dir, args.file)
        )
        print(json.dumps(score(gold(args.dir / "answers.tsv"), pred), indent=2))
