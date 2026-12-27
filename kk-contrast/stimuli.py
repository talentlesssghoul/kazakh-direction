"""Controlled 2 × 2 × 2 contrasts. All strings are generated, never real tickets."""

import csv
from dataclasses import dataclass
from pathlib import Path

TASK = "Given a query about a journey, retrieve the passage describing travel from the requested origin to the requested destination."
TRANSLATE = "Given a query about translation, retrieve the passage describing translation from the requested source language into the requested target language."
DOC_STYLES = ("short", "head", "long")
QUERY_STYLES = ("short", "head")


@dataclass(frozen=True)
class Entity:
    name: str
    source: str
    target: str

    def form(self, role, style, domain="city"):
        if style == "head":
            words = (
                ("қаласынан", "қаласына") if domain == "city" else ("тілінен", "тіліне")
            )
            return self.name + " " + words[role]
        if style not in ("short", "long"):
            raise ValueError(style)
        return (self.source, self.target)[role]


@dataclass(frozen=True)
class Pair:
    key: str
    split: str
    domain: str
    a: Entity
    b: Entity

    def route(self, style, index):
        # 0 = A_from B_to, 1 = B_from A_to, 2 = B_to A_from, 3 = A_to B_from
        origin, goal = (self.b, self.a) if index % 2 else (self.a, self.b)
        chunks = [origin.form(0, style, self.domain), goal.form(1, style, self.domain)]
        if index >= 2:
            chunks.reverse()
        return " ".join(chunks)

    def query(self, style, index):
        route = self.route(style, index)
        if self.domain == "language":
            return f"Мәтінді {route} қалай аударуға болады?"
        return f"{route} қалай жетуге болады?"

    def document(self, style, frame, index):
        route = self.route(style, index)
        if self.domain == "language":
            before = ("Кітап", "Құжат")[frame]
            after = ("аударылды.", "аударылған.")[frame]
            extra = "өткен жылы " if style == "long" else ""
        else:
            before = ("Жолаушы", "Ол")[frame]
            after = ("келді.", "жолға шықты.")[frame]
            extra = "кеше таңертең " if style == "long" else ""
        return f"{before} {extra}{route} {after}"

    def queries(self):
        return [self.query(style, i) for style in QUERY_STYLES for i in range(4)]

    def documents(self):
        return [
            self.document(style, frame, i)
            for style in DOC_STYLES
            for frame in range(2)
            for i in range(4)
        ]


def rows(file):
    with Path(file).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def city(row, key):
    name = row[key]
    return Entity(name, name + row["abl_" + key], name + row["dat_" + key])


def language(row, key):
    name = row[key]
    adv = row["adv_" + key]
    tail = ("дан", "ға") if adv == "ша" else ("ден", "ге")
    return Entity(name, name + adv + tail[0], name + adv + tail[1])


def pairs():
    for i, row in enumerate(rows("cities.tsv")):
        yield Pair(f"c{i:02d}", row["split"], "city", city(row, "a"), city(row, "b"))
    for i, row in enumerate(rows("languages.tsv")):
        yield Pair(
            f"l{i:02d}", "transfer", "language", language(row, "a"), language(row, "b")
        )


def gazetteer():
    names = {e.name: e for p in pairs() if p.domain == "city" for e in (p.a, p.b)}
    for row in rows("extra.tsv"):
        n = row["name"]
        if n in names:
            raise ValueError(n)
        names[n] = Entity(n, n + row["abl"], n + row["dat"])
    return names


def task(p):
    return TRANSLATE if p.domain == "language" else TASK


if __name__ == "__main__":
    for p in pairs():
        if p.key not in ("c00", "l00"):
            continue
        print(p.query("short", 0))
        for s in DOC_STYLES:
            for i in range(4):
                print(p.document(s, 0, i))
