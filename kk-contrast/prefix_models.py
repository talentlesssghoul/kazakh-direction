"""Check that identical city prefixes need not force ties for contextual encoders."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from analysis import NEURAL, byline, comparison, save_json, writer
from prefix import COLS, FORM, partners
from prefix import inputs as examples
from resources import RESULTS, digest
from stimuli import TASK

DIR = RESULTS / "prefix_models"


def measure(name, device):
    import torch

    from measure import inputs, run_batch, setup, write_jsonl

    torch.set_num_threads(4)
    torch.manual_seed(27122026)
    torch.set_float32_matmul_precision("highest")
    model, tok, meta = setup(name, device)
    if name == "qwen":
        model.config.use_cache = False
    f = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tok,
        device=device,
        batch=32,
        meta=meta,
    )
    groups = [
        (label, a, b, *examples(a, b))
        for label, cols in partners().items()
        for a, b in cols
    ]
    payload = []
    for _, _, _, q, d in groups:
        if name == "bge":
            payload.extend((x, y) for x in q for y in d)
        else:
            payload.extend(inputs(name, x, True, TASK) for x in q)
            payload.extend(inputs(name, x, False, None) for x in d)
    unique = list(dict.fromkeys(payload))
    di = {k: i for i, k in enumerate(unique)}
    vec = f(unique)[[di[k] for k in payload]]
    if name == "bge":
        values = vec.reshape(len(groups), 4, 8)
    else:
        arr = vec.reshape(len(groups), 12, -1)
        values = arr[:, :4] @ arr[:, 4:].transpose(0, 2, 1)
    meta.update(
        {
            "batch": 32,
            "input_sha256": hashlib.sha256(
                json.dumps(groups, ensure_ascii=False).encode()
            ).hexdigest(),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "prefix.py",
                    "PREFIX.md",
                    "prefix_models.py",
                    "measure.py",
                    "stimuli.py",
                ]
            },
        }
    )
    records = [
        {"set": label, "a": a, "b": b, "scores": v.round(10).tolist()}
        for (label, a, b, _, _), v in zip(groups, values, strict=True)
    ]
    DIR.mkdir(exist_ok=True)
    write_jsonl(DIR / (name + ".jsonl"), records)
    save_json("prefix_models/" + name + ".meta.json", meta)
    print("Scored", name, len(records), flush=True)


def analyze():
    out = []
    for name in NEURAL:
        records = byline(DIR / (name + ".jsonl"))
        for label, ab in partners().items():
            group = [r for r in records if r["set"] == label]
            if [(r["a"], r["b"]) for r in group] != ab:
                raise ValueError("mismatched names")
            score = np.stack([r["scores"] for r in group])
            first, last = zip(*COLS, strict=True)
            margin = score[:, :, list(first)] - score[:, :, list(last)]
            for i, form in enumerate(FORM):
                f = margin[:, i * 2]
                r = margin[:, i * 2 + 1]
                for method, s in [
                    ("base", np.stack((f, r))),
                    ("reverse", np.stack((f - r, r - f))),
                ]:
                    stats = comparison(s.reshape(2, -1))
                    out.append([name, label, form, method, len(ab), *stats])
                    print(*out[-1])
    writer(
        "prefix_models.tsv",
        ["model", "set", "query", "method", "pairs", "accuracy", "both", "ties"],
        out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=[*NEURAL, "analyze"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.job == "analyze":
        analyze()
    else:
        measure(args.job, args.device)
