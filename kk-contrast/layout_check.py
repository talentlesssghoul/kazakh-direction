"""Descriptive stress test. Does a ticket header alone explain the whole-record bias?"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from analysis import DENSE, NEURAL, byline, comparison, writer
from resources import RESULTS, digest
from stations import arguments, documents, whole

ROOT = RESULTS / "layouts"
LAYOUTS = ("ticket", "no_heading", "explicit", "simple_rows", "sentence")
WARNING = "Қалалардың тізімдегі реті жол жүру бағытын көрсетпейді."


@dataclass(frozen=True)
class Endpoint:
    key: str
    a: str
    b: str
    domain: str = "city"

    def queries(self):
        return [
            whole(self.a, self.b, style, d) for style in ("near", "far") for d in (0, 1)
        ]

    def records(self):
        items = documents(self.a, self.b, "far")
        body = [v.split("\n", 1)[1] for v in items]
        explicit = [WARNING + "\n" + text for text in body]
        simple = ["\n".join(s.split(" (")[0] for s in t.splitlines()) for t in body]
        sentence = ["Жолаушы " + s.replace("\n", " ") + " келді." for s in simple]
        return items + body + explicit + simple + sentence


def fit(args):
    import torch

    from measure import run_batch, score, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    name = args.job
    model, tok, meta = setup(name, args.device)
    if name == "qwen":
        model.config.use_cache = False
    run = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=args.device,
        batch=32,
        meta=meta,
    )
    ps = [Endpoint(*a) for a in arguments()]
    groups = [(p, p.records(), [0, 1] * (len(p.records()) // 2)) for p in ps]
    raw, _ = score(name, groups, run)
    old = {
        r["key"]: np.array(r["whole"])[[0, 1, 4, 5], 4:8]
        for r in byline(RESULTS / "stations" / (name + ".jsonl"))
    }
    drift = max(
        float(np.max(np.abs(x[:, :4] - old[p.key])))
        for p, x in zip(ps, raw, strict=True)
    )
    print(name, "max diff", drift, flush=True)
    if drift > 1e-3:
        raise ValueError("Unexpected change")
    meta.update(
        {
            "batch": 32,
            "drift": drift,
            "source": digest(Path(__file__)),
            "input_sha256": hashlib.sha256(
                json.dumps(
                    [[p.queries(), p.records()] for p in ps], ensure_ascii=False
                ).encode()
            ).hexdigest(),
        }
    )
    ROOT.mkdir(exist_ok=True)
    write_jsonl(
        ROOT / (name + ".jsonl"),
        [
            {"key": p.key, "scores": s.round(10).tolist()}
            for p, s in zip(ps, raw, strict=True)
        ],
    )
    (ROOT / (name + ".meta.json")).write_text(json.dumps(meta, indent=2) + "\n")


def analyze():
    full = {}
    hashes = set()
    for name in NEURAL:
        meta = json.loads((ROOT / (name + ".meta.json")).read_text())
        if meta["source"] != digest(Path(__file__)):
            raise ValueError("Source mismatch")
        hashes.add(meta["input_sha256"])
        raw = byline(ROOT / (name + ".jsonl"))
        for j, layout in enumerate(LAYOUTS):
            for q, arm in [(0, "city"), (2, "station")]:
                vals = []
                for r in raw:
                    scores = np.asarray(r["scores"])[q : q + 2, j * 4 : j * 4 + 4]
                    m = scores[:, [0, 2]] - scores[:, [3, 1]]
                    # 0 and 1 in doc index both state source first.
                    canonical = np.mean(scores[:, [0, 1]] > scores[:, [3, 2]])
                    acc, both, tie = comparison(m)
                    rev = comparison(m - m[::-1])[0]
                    vals.append((acc, both, tie, canonical, rev))
                full[name, layout, arm] = np.array(vals)
    if len(hashes) != 1:
        raise ValueError("Different inputs")
    rows = []
    for layout in LAYOUTS:
        for q in ("city", "station"):
            for name in (*NEURAL, "dense"):
                names = DENSE if name == "dense" else (name,)
                arr = np.mean([full[n, layout, q] for n in names], axis=0)
                row = [name, layout, q, *arr.mean(axis=0)]
                rows.append(row)
                if name in ("dense", "bge") and q == "city":
                    print(*row)
    writer(
        "layouts.tsv",
        ["model", "layout", "query", "acc", "both", "ties", "source_first", "reverse"],
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=[*NEURAL, "analyze"])
    parser.add_argument("--device", default="mps")
    a = parser.parse_args()
    if a.job == "analyze":
        analyze()
    else:
        fit(a)
