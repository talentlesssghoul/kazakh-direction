"""A second, fresh name list for the specific punctuation location chosen in discovery."""

import argparse
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from analysis import byline, save_json, writer
from prefix import names
from punctuation import (
    FAMILIES,
    PINS,
    Experiment,
    accuracy,
    compare,
    margins,
    methods,
    planned,
)
from resources import RESULTS, digest
from stimuli import Entity, Pair, gazetteer, rows, task

DIR = RESULTS / "colon"
MASKS = ("1100", "0110", "0000", "1111", "1000", "0010", "0100", "1101")
TESTS = (
    ("1100", "0110"),
    ("0000", "1111"),
    ("0000", "0010"),
    ("1000", "0010"),
    ("0100", "0110"),
    ("1101", "1111"),
)
SOURCE = (
    "https://raw.githubusercontent.com/unicode-org/cldr/release-48/common/main/kk.xml"
)
PIN = "a1ba81880939f1cc49433d4578776a5f38c055eb4a248742b1f9c4f5d9acbdde"


def listing():
    for line in Path("colon-plan.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if digest(Path(p)) != h:
            raise ValueError("version " + p)
    known = (
        set(names())
        | set(gazetteer())
        | {n.name for p in planned() for n in (p.a, p.b)}
    )
    actual = [s[k] for s in rows("external.tsv") for k in "ab"]
    if len(actual) != 146 or len(set(actual)) != 146 or set(actual) & known:
        raise ValueError("duplicate")
    if actual != sorted(
        actual, key=lambda s: hashlib.sha256(("27122026|" + s).encode()).digest()
    ):
        raise ValueError("unsorted")
    return actual


def verify(xml):
    if digest(xml) != PIN:
        raise ValueError("Unexpected CLDR copy")
    cities = {
        x.text
        for x in ElementTree.parse(xml).findall(".//timeZoneNames/zone/exemplarCity")
    }
    diff = set(listing()) - cities
    if diff:
        raise ValueError(diff)
    print("Verified 146 strings in CLDR release 48", PIN)


def inputs(masks):
    vs = listing()
    for i in range(0, len(vs), 2):
        a, b = vs[i : i + 2]
        p = Pair(
            f"v{i // 2:02d}", "external", "city", Entity(a, "", ""), Entity(b, "", "")
        )
        docs = [p.document("head", f, j) for f in range(2) for j in range(4)] + [
            form.format(p.route("head", j))
            for form in ("{} ұшақ ұшты.", "Бір отбасы {} көшті.")
            for j in range(4)
        ]
        yield Experiment(p, masks), docs, []


def measure(name, device, replicate):
    import torch

    from measure import inputs as render
    from measure import run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    if replicate:
        if name != "large":
            raise ValueError("CPU replication is for E5-large")
        device = "cpu"
    label = name + ("_cpu" if replicate else "")
    masks = MASKS[:2] if replicate else MASKS
    groups = list(inputs(masks))
    code = "e5" if name in ("base", "kaz") else name
    model, tok, meta = setup(name, device)
    if code == "qwen":
        model.config.use_cache = False
    recipes = []
    for exp, docs, _ in groups:
        q = [render(code, s, True, task(exp)) for s in exp.queries()[:8]]
        encoded = tok(q, padding=False, truncation=False)["input_ids"]
        ordinary = tok(
            [render(code, s, False, None) for s in docs],
            padding=False,
            truncation=False,
        )["input_ids"]
        docs_equal = sum(
            Counter(ordinary[i]) == Counter(ordinary[j])
            for i, j in (
                (0, 3),
                (2, 1),
                (4, 7),
                (6, 5),
                (8, 11),
                (10, 9),
                (12, 15),
                (14, 13),
            )
        )
        for i in range(4):
            a, b = encoded[i], encoded[i + 4]
            # For BGE, additionally validate the complete query-passage sequences.
            same = -1
            if code == "bge":
                pair = tok(
                    [q[i]] * 16 + [q[i + 4]] * 16,
                    docs * 2,
                    padding=False,
                    truncation=False,
                )["input_ids"]
                same = sum(
                    Counter(x) == Counter(y)
                    for x, y in zip(pair[:16], pair[16:], strict=True)
                )
            recipes.append(
                [
                    exp.key,
                    i,
                    len(a),
                    len(b),
                    int(Counter(a) == Counter(b)),
                    int(a == b),
                    docs_equal,
                    same,
                ]
            )
    f = partial(
        run_batch,
        name=code,
        model=model,
        tokenizer=tok,
        device=device,
        batch=16 if replicate else 32,
        meta=meta,
    )
    scores, _ = score(code, groups, f)
    raw = [(p.key, p.queries(), d) for p, d, _ in groups]
    rec = []
    for (p, _, _), z in zip(groups, scores, strict=True):
        if z.shape != (len(masks) * 4, 16):
            raise ValueError(z.shape)
        rec.append({"key": p.key, "scores": z.round(10).tolist()})
    meta.update(
        {
            "forms": masks,
            "batch": 16 if replicate else 32,
            "inputs_sha256": hashlib.sha256(
                json.dumps(raw, ensure_ascii=False).encode()
            ).hexdigest(),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "colon.py",
                    "COLON.md",
                    "external.tsv",
                    "punctuation.py",
                    "stimuli.py",
                    "measure.py",
                ]
            },
        }
    )
    DIR.mkdir(exist_ok=True)
    writer(
        "colon/" + label + "_tokens.tsv",
        [
            "key",
            "query",
            "n",
            "n_moved",
            "same_bag",
            "identical",
            "documents_equal_of_8",
            "paired_equal_of_16",
        ],
        recipes,
    )
    write_jsonl(DIR / (label + ".jsonl"), rec)
    save_json("colon/" + label + ".meta.json", meta)
    print(
        "Complete",
        label,
        len(rec),
        "equal bags",
        sum(v[4] for v in recipes),
        flush=True,
    )


def matrices(name):
    info = json.loads((DIR / (name + ".meta.json")).read_text())
    for p, h in info["sources"].items():
        if digest(Path(p)) != h:
            raise ValueError(p)
    forms = info["forms"]
    data = byline(DIR / (name + ".jsonl"))
    raw = [(p.key, p.queries(), d) for p, d, _ in inputs(forms)]
    if [r["key"] for r in data] != [r[0] for r in raw]:
        raise ValueError("key")
    if (
        hashlib.sha256(json.dumps(raw, ensure_ascii=False).encode()).hexdigest()
        != info["inputs_sha256"]
    ):
        raise ValueError("inputs")
    v = np.array([r["scores"] for r in data]).reshape(73, len(forms), 4, 16)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite")
    return {k: v[:, i] for i, k in enumerate(forms)}


def analyze():
    table = []
    fractions = []
    output = {}
    for model in (*PINS, "large_cpu"):
        z = matrices(model)
        grid = {f: methods(margins(data)) for f, data in z.items()}
        if model == "large_cpu":
            ref = matrices("large")
            output["cpu"] = {
                k: {
                    "max_abs": float(np.max(abs(ref[k] - v))),
                    "disagreements": {
                        m: int((accuracy(x) != accuracy(grid[k][m])).sum())
                        for m, x in methods(margins(ref[k])).items()
                    },
                }
                for k, v in z.items()
            }
        output[model] = {}
        for j, fam in enumerate(FAMILIES):
            ix = slice(j * 4, j * 4 + 4)
            output[model][fam] = {}
            for method in grid[MASKS[0]]:
                out = {}
                for a, b in TESTS:
                    if a not in z or b not in z:
                        continue
                    right = grid[b][method][:, :, ix]
                    left = grid[a][method][:, :, ix]
                    s, effect = compare(right, left)
                    out[a + "_" + b] = effect
                    table.append(
                        [model, fam, method, a, b, *s, effect["mean"], *effect["ci95"]]
                    )
                    if (a, b) == TESTS[0]:
                        if method in ("base", "reverse") and fam == "prior":
                            print(*table[-1])
                        for i, (x, y) in enumerate(zip(left, right, strict=True)):
                            fractions.append(
                                [
                                    model,
                                    fam,
                                    method,
                                    f"v{i:02d}",
                                    a,
                                    b,
                                    accuracy(x).mean(),
                                    accuracy(y).mean(),
                                    float(x.mean()),
                                    float(y.mean()),
                                ]
                            )
                output[model][fam][method] = out
    writer(
        "colon.tsv",
        [
            "model",
            "family",
            "method",
            "from",
            "to",
            "n",
            "after_hits",
            "before_hits",
            "improve",
            "damage",
            "after_tie",
            "before_tie",
            "after",
            "before",
            "delta",
            "lo",
            "hi",
        ],
        table,
    )
    writer(
        "colon_pairs.tsv",
        [
            "model",
            "family",
            "method",
            "key",
            "from",
            "to",
            "before",
            "after",
            "margin_before",
            "margin_after",
        ],
        fractions,
    )
    save_json("colon.json", output)
    print("CPU", output["cpu"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=[*PINS, "analyze", "check"])
    p.add_argument("--device", default="mps")
    p.add_argument("--cldr", type=Path)
    p.add_argument("--replicate", action="store_true")
    a = p.parse_args()
    if a.job == "analyze":
        analyze()
    elif a.job == "check":
        print(len(listing()), "new strings")
        if a.cldr:
            verify(a.cldr)
    else:
        measure(a.job, a.device, a.replicate)
