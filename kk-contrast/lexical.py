"""Transparent task controls: exact words, character n-grams, mention order and case."""

import argparse
import json
import re
from collections import Counter

from resources import RESULTS
from stimuli import pairs

TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
LEX = ("words", "char", "order", "grammar")


def grams(text):
    s = " ".join(TOKEN.findall(text.lower()))
    return Counter(s[i : i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1))


def cosine(a, b):
    inner = sum(n * b[k] for k, n in a.items())
    return (
        inner / (sum(n * n for n in a.values()) * sum(n * n for n in b.values())) ** 0.5
    )


def roles(p, text):
    # Read literal forms only. The grammar baseline shares the gazetteer with the sampler.
    found = []
    for e in (p.a, p.b):
        possible = [
            (match.start(), role)
            for style in ("short", "head")
            for role in (0, 1)
            for match in re.finditer(
                r"(?<![\w-])" + re.escape(e.form(role, style, p.domain)) + r"(?![\w-])",
                text,
            )
        ]
        if len(possible) != 1:
            return None
        found.append(possible[0])
    (i, a), (j, b) = found
    return None if a == b else (int(j < i), a)


def matrices(pair, docs):
    q = pair.queries()
    qf = [roles(pair, x) for x in q]
    df = [roles(pair, x) for x in docs]
    qw = [set(TOKEN.findall(x.lower())) for x in q]
    dw = [set(TOKEN.findall(x.lower())) for x in docs]
    qc = list(map(grams, q))
    dc = list(map(grams, docs))
    return {
        "words": [[len(a & b) for b in dw] for a in qw],
        "char": [[round(cosine(a, b), 10) for b in dc] for a in qc],
        "order": [[float(a[0] == b[0]) if a and b else 0.5 for b in df] for a in qf],
        "grammar": [[float(a[1] == b[1]) if a and b else 0.5 for b in df] for a in qf],
    }


def score(split):
    if split == "controlled":
        iterable = ((p, p.documents(), [0, 1] * 12) for p in pairs())
    else:
        from corpus import news

        iterable = news()
    rows = {k: [] for k in LEX}
    for p, docs, _ in iterable:
        for name, mat in matrices(p, docs).items():
            rows[name].append({"key": p.key, "scores": mat})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["controlled", "news"])
    args = parser.parse_args()
    data = score(args.split)
    dest = RESULTS / args.split
    dest.mkdir(exist_ok=True, parents=True)
    for name, items in data.items():
        (dest / (name + ".jsonl")).write_text(
            "".join(json.dumps(i, separators=(",", ":")) + "\n" for i in items)
        )
        print(args.split, name, len(items))
