"""Do matched label swaps and punctuation moves actually change the winning document?"""

import argparse
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from analysis import EPS, byline, ci, save_json, writer
from colon import matrices as external
from formats import items
from punctuation import PINS, margins, request
from resources import RESULTS, digest
from stimuli import TASK

STYLES = {
    "task": TASK,
    "generic": "Given a web search query, retrieve relevant passages that answer the query",
    "kazakh": "Сұрауда көрсетілген бағытқа сәйкес келетін сапар туралы мәтінді тап.",
    "plain": None,
}
MASKS = ("1100", "0110")
NAMES = (
    "flip_colon",
    "flip_letter",
    "gap",
    "all_roles",
    "all_colon_goal",
    "all_colon_source",
    "all_same",
    "ties",
    "role_agreement",
    "colon_goal_agreement",
)


def grid(p):
    docs = [p.document("head", f, j) for f in range(2) for j in range(4)] + [
        line.format(p.route("head", i))
        for line in ("{} жүк жеткізілді.", "Саяхатшылар {} аттанды.")
        for i in range(4)
    ]
    forms = []
    for m in MASKS:
        forms.extend([request(p, m, k) for k in range(4)])
        forms.extend(
            [
                request(p, m, k).replace("Қайдан", "Қала").replace("Қайда", "Қала")
                for k in (0, 1)
            ]
        )
    return docs, forms


def infer(device):
    import torch

    from measure import inputs, run_batch, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    model, tok, meta = setup("large", device)
    f = partial(
        run_batch,
        name="large",
        model=model,
        tokenizer=tok,
        device=device,
        batch=32,
        meta=meta,
    )
    texts = []
    bags = []
    for p in items():
        docs, forms = grid(p)
        texts.extend(docs)
        for name, task in STYLES.items():
            lines = [
                inputs("large", s, True, task) if task is not None else s for s in forms
            ]
            texts.extend(lines)
            ids = tok(lines, padding=False, truncation=False)["input_ids"]
            for order, indexes in enumerate(((0, 6, 3, 9), (1, 7, 2, 8))):
                same = all(Counter(ids[i]) == Counter(ids[indexes[0]]) for i in indexes)
                bags.append(
                    [
                        p.key,
                        name,
                        order,
                        int(same),
                        len({tuple(ids[i]) for i in indexes}),
                    ]
                )
    vec = f(texts).reshape(64, 64, -1)
    records = []
    for p, v in zip(items(), vec, strict=True):
        z = v[16:] @ v[:16].T
        records.append({"key": p.key, "scores": z.round(10).tolist()})
    meta.update(
        {
            "source": digest(Path(__file__)),
            "plan": digest(Path("ROLE_VS_SIGN.md")),
            "batch": 32,
            "inputs_sha256": hashlib.sha256(
                json.dumps(texts, ensure_ascii=False).encode()
            ).hexdigest(),
        }
    )
    write_jsonl(RESULTS / "axes_large.jsonl", records)
    writer(
        "axes_tokens.tsv",
        ["key", "instruction", "name_order", "all_bags_match", "unique_sequences"],
        bags,
    )
    save_json("axes_large.meta.json", meta)
    print(
        "Additional layout checks",
        len(texts),
        "inputs, matched token bags",
        sum(r[-2] for r in bags),
        "/",
        len(bags),
        flush=True,
    )


def sign(v):
    return (v > EPS).astype(int) - (v < -EPS).astype(int)


def rows(a, b, paired):
    # a and b are [pair,query,comparison]. Orient every sign to "first name is origin".
    # Cell order is source-first with colon at 1,2 then goal-first with colon at 1,2.
    if paired:
        return np.stack(
            (
                a[:, 0] - a[:, 1],
                b[:, 0] - b[:, 1],
                a[:, 3] - a[:, 2],
                b[:, 3] - b[:, 2],
            ),
            axis=-1,
        )
    orient1 = np.stack((a[:, 0], b[:, 0], a[:, 3], b[:, 3]), axis=-1)
    orient2 = np.stack((-a[:, 1], -b[:, 1], -a[:, 2], -b[:, 2]), axis=-1)
    return np.concatenate((orient1, orient2), axis=1)


def summary(grid):
    y = sign(grid)
    flipc = (y[:, :, [0, 2]] * y[:, :, [1, 3]] < 0).mean(axis=(1, 2))
    flipn = (y[:, :, [0, 1]] * y[:, :, [2, 3]] < 0).mean(axis=(1, 2))

    def match(x):
        return (y == x).all(axis=-1).mean(axis=1)

    def agree(x):
        return ((y == x) + 0.5 * (y == 0)).mean(axis=(1, 2))

    loc = [-1, 1, -1, 1]
    role = [1, 1, -1, -1]
    return np.stack(
        (
            flipc,
            flipn,
            flipc - flipn,
            match(role),
            match(loc),
            match([1, -1, 1, -1]),
            match(1) + match(-1),
            (y == 0).mean(axis=(1, 2)),
            agree(role),
            agree(loc),
        ),
        axis=1,
    )


def neutral(a, b, paired):
    if paired:
        y = np.stack((a[:, 1] - a[:, 0], b[:, 0] - b[:, 1]), axis=-1)
    else:
        y = np.stack((-a[:, 0], a[:, 1], b[:, 0], -b[:, 1]), axis=-1)
    v = sign(y)
    return ((v > 0) + 0.5 * (v == 0)).mean(axis=(1, 2))


def analyze():
    bank = []
    patterns = []
    controls = []

    def record(model, pop, inst, iq, first, second):
        for k, fam in enumerate(("prior", "new")):
            sl = slice(4 * k, 4 * k + 4)
            for mode in ("direct", "contrast"):
                a = first[:, :, sl]
                b = second[:, :, sl]
                gs = rows(a, b, mode == "contrast")
                obs = summary(gs)
                delta = ci(obs[:, 2])
                prefix = [model, pop, inst, fam, mode]
                data = [
                    *prefix,
                    len(gs),
                    gs.shape[0] * gs.shape[1],
                    *obs.mean(axis=0),
                    *delta["ci95"],
                ]
                bank.append(data)
                if model == "large" and inst == "task" and fam == "prior":
                    print(*data, flush=True)
                states = sign(gs)
                count = Counter(
                    "".join({1: "+", -1: "-", 0: "0"}[x] for x in sample)
                    for sample in states.reshape(-1, 4)
                )
                for code, n in sorted(count.items()):
                    patterns.append([*prefix, code, n])
                if iq:
                    alt = neutral(a[:, 4:], b[:, 4:], mode == "contrast")
                    desc = ci(alt)
                    controls.append([*prefix, desc["mean"], *desc["ci95"]])

    for m in PINS:
        z = external(m)
        record(m, "cldr73", "task", False, *(margins(z[k]) for k in MASKS))
    info = json.loads((RESULTS / "axes_large.meta.json").read_text())
    if info["source"] != digest(Path(__file__)) or info["plan"] != digest(
        Path("ROLE_VS_SIGN.md")
    ):
        raise ValueError("changed code")
    raw = byline(RESULTS / "axes_large.jsonl")
    if [r["key"] for r in raw] != [p.key for p in items()]:
        raise ValueError("bad key")
    val = np.asarray([r["scores"] for r in raw]).reshape(64, 4, 2, 6, 16)
    if not np.isfinite(val).all():
        raise ValueError("nonfinite")
    for j, inst in enumerate(STYLES):
        for group, sl in [
            ("earlier64", slice(None)),
            ("first32", slice(0, 32)),
            ("second32", slice(32, 64)),
        ]:
            record(
                "large", group, inst, True, *(margins(val[sl, j, i]) for i in range(2))
            )
    prefix = ["model", "list", "instruction", "family", "method"]
    writer("axes.tsv", [*prefix, "pairs", "grids", *NAMES, "lo_gap", "hi_gap"], bank)
    writer("axes_counts.tsv", [*prefix, "pattern", "n"], patterns)
    writer("axes_neutral.tsv", [*prefix, "colon_goal", "lo", "hi"], controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--infer", action="store_true")
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    if args.infer:
        infer(args.device)
    analyze()
