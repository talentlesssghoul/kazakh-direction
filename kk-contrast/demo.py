"""Build the offline Russian explorer with exact recorded scores, no API."""

import json
import sys
from pathlib import Path

from stimuli import pairs, rows

MODELS = ["large", "e5", "qwen", "bge", "char", "words", "grammar"]
ROOT = Path("results")


def field_data(external=False):
    cities = [
        [r["a"], r["b"]] for r in rows("external.tsv" if external else "holdout.tsv")
    ]
    texts = []
    for a, b in cities:
        routes = [
            f"{a} қаласынан {b} қаласына",
            f"{b} қаласынан {a} қаласына",
            f"{b} қаласына {a} қаласынан",
            f"{a} қаласына {b} қаласынан",
        ]
        texts.append(
            [
                frame.format(r)
                for frame in ("Жолаушы {} келді.", "Ол {} жолға шықты.")
                for r in routes
            ]
        )
    scores = {}
    for name in ("e5", "large", "qwen", "bge", "base", "kaz"):
        folder = ROOT / ("colon" if external else "punctuation")
        raw = [
            json.loads(s) for s in (folder / (name + ".jsonl")).read_text().splitlines()
        ]
        forms = json.loads((folder / (name + ".meta.json")).read_text())["forms"]
        prefix, n = ("v", 73) if external else ("u", 32)
        if [z["key"] for z in raw] != [f"{prefix}{i:02d}" for i in range(n)]:
            raise ValueError("Unmatched punctuation cases")
        scores[name] = [
            [
                [
                    r["scores"][4 * forms.index(f"{m:04b}") + j][:8]
                    for j in (range(4) if external else range(2))
                ]
                if not external or m in (6, 12)
                else None
                for m in range(16)
            ]
            for r in raw
        ]
    return json.dumps(
        {"cities": cities, "texts": texts, "scores": scores},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")


def label_data():
    folder = ROOT / "labels"
    out = {}
    fields = []
    for name in ("large", "bge"):
        raw = [
            json.loads(s) for s in (folder / (name + ".jsonl")).read_text().splitlines()
        ]
        tags = json.loads((folder / (name + ".meta.json")).read_text())["labels"]
        if list(tags) != ["kk", "ru", "en", "kk_city"] or (
            fields and fields != list(tags.values())
        ):
            raise ValueError("Label order")
        fields = list(tags.values())
        if [r["key"] for r in raw] != [f"v{i:02d}" for i in range(73)]:
            raise ValueError("Label keys")
        out[name] = [
            [[rr[:8] for rr in r["scores"][i : i + 4]] for i in range(0, 16, 4)]
            for r in raw
        ]
    return json.dumps(
        {"scores": out, "labels": fields}, ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")


def build():
    by_model = {
        model: {
            r["key"]: r["scores"]
            for r in map(
                json.loads,
                (ROOT / "controlled" / (model + ".jsonl")).read_text().splitlines(),
            )
        }
        for model in MODELS
    }
    summary = json.loads((ROOT / "controlled_readout.json").read_text())
    aggregate = {}
    for split in ("test", "transfer"):
        aggregate[split] = {
            m: [
                summary[split][m][j]["acc"]["mean"]
                for j in ("short", "short_rev", "head_bal")
            ]
            for m in (*MODELS, "dense")
        }
    items = []
    for p in pairs():
        keys = [8, 11, 10, 9, 12, 15, 14, 13]
        docs = p.documents()
        full = {m: [[qq[j] for j in keys] for qq in by_model[m][p.key]] for m in MODELS}
        items.append(
            {
                "id": p.key,
                "a": p.a.name,
                "b": p.b.name,
                "split": p.split,
                "q": p.queries(),
                "d": [docs[j] for j in keys],
                "s": full,
            }
        )
    data = json.dumps(
        {"items": items, "aggregate": aggregate},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    template = Path("explorer.template.html").read_text()
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("missing marker")
    city_list = [[r["a"], r["b"]] for r in rows("stations.tsv")]
    js = (
        Path("form.js")
        .read_text()
        .replace("__NEW_NAMES__", json.dumps(city_list, ensure_ascii=False))
    )
    form = Path("form.fragment.html").read_text()
    stations = json.loads((ROOT / "stations.json").read_text())
    sample = {"models": {}, "totals": {}}
    for m in ("e5", "large", "qwen", "bge", "dense"):
        sample["totals"][m] = {
            s: [
                stations[m][s][v]["mean"]
                for v in ("whole", "whole_reverse", "line_reverse")
            ]
            for s in ("near", "far")
        }
        if m == "dense":
            continue
        trials = [
            json.loads(x)
            for x in (ROOT / "stations" / (m + ".jsonl")).read_text().splitlines()
        ]
        if [z["key"] for z in trials] != [f"s{i:02d}" for i in range(32)]:
            raise ValueError("Ticket keys changed")
        sample["models"][m] = [
            {"w": z["whole"][:2], "l": z["line"][:4]} for z in trials
        ]
    js += "\n" + Path("ticket.js").read_text().replace(
        "__TICKET_DATA__", json.dumps(sample, separators=(",", ":"))
    )
    form += Path("ticket.fragment.html").read_text()
    form += Path("punct.fragment.html").read_text()
    js += "\n" + Path("punct.js").read_text().replace(
        "__MARKS__", field_data()
    ).replace("__EXT__", field_data(True)).replace("__LABEL_RESULTS__", label_data())
    nav = '<nav class="tabs" aria-label="Четыре опыта"><button id="toMarks">01 · Знаки</button><button id="toFirst">02 · Маршрут</button><button id="toLab">03 · По буквам</button><button id="toTicket">04 · Билет</button></nav>'
    return (
        template.replace("__PAYLOAD__", data)
        .replace("</header>", "</header>" + nav + '<section id="initialLab">', 1)
        .replace("<footer>", "</section>" + form + "<footer>", 1)
        .replace("</script></body>", "</script><script>" + js + "</script></body>", 1)
    )


if __name__ == "__main__":
    target = Path("demo.html")
    page = build()
    if "--check" in sys.argv:
        if target.read_text() != page:
            raise SystemExit("Outdated demo")
        print("OK", len(page), "characters")
    else:
        target.write_text(page)
