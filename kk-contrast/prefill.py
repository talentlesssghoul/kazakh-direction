"""Qwen follow-up after zero completed single-letter answers with the original format."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reader import INSTRUCTIONS, cases, load_path
from resources import RESULTS, digest
from stimuli import rows

START = '{"answer":"'
ROOT = RESULTS / "reader"


def infer(folder):
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2**30)
    path, meta = load_path("qwen2b", folder)
    baseline = json.loads((ROOT / "qwen2b_test.json").read_text())
    if baseline["files"] != meta["files"]:
        raise ValueError("changed checkpoint")
    model, tok = load(str(path), trust_remote_code=False)
    model.eval()
    a, b = baseline["A"], baseline["B"]
    batch = baseline["batch"]
    inp = hashlib.sha256()
    orig = hashlib.sha256()
    buckets = defaultdict(list)
    for key, msg in cases("test"):
        text = tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        orig.update(text.encode() + b"\0")
        text += START
        inp.update(text.encode() + b"\0")
        ids = tok.encode(text, add_special_tokens=False)
        for letter, id_ in [("A", a), ("B", b)]:
            if tok.encode(text + letter, add_special_tokens=False) != ids + [id_]:
                raise ValueError("retokenization")
        buckets[len(ids)].append((key, ids))
    if orig.hexdigest() != baseline["prompts_sha256"]:
        raise ValueError("changed template")
    matrix = []
    for length, group in sorted(buckets.items()):
        for offset in range(0, len(group), batch):
            here = group[offset : offset + batch]
            x = mx.array([t for _, t in here])
            logits = model(x)[:, -1, :].astype(mx.float32)
            ab = logits[:, [a, b]]
            top = mx.argmax(logits, axis=1)
            mx.eval(ab, top)
            for (k, _), v, t in zip(here, ab.tolist(), top.tolist(), strict=True):
                matrix.append([*k, length, *v, int(t == a), int(t == b)])
    with (ROOT / "qwen2b_prefill.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(
            [
                "key",
                "mode",
                "doc",
                "role",
                "option",
                "gold",
                "tokens",
                "logit_a",
                "logit_b",
                "top_a",
                "top_b",
            ]
        )
        w.writerows(sorted(matrix))
    meta.update(
        {
            "prefix": START,
            "prompt_sha256": inp.hexdigest(),
            "script": digest(Path(__file__)),
            "batch": batch,
            "A": a,
            "B": b,
        }
    )
    (ROOT / "qwen2b_prefill.json").write_text(json.dumps(meta, indent=2) + "\n")


def analyze():
    target = {k for k, _ in cases("test")}
    by_mode = defaultdict(list)
    for r in rows(ROOT / "qwen2b_prefill.tsv"):
        k = (
            r["key"],
            r["mode"],
            *[int(r[t]) for t in ("doc", "role", "option", "gold")],
        )
        target.remove(k)
        margin = (1 - 2 * k[-1]) * (float(r["logit_a"]) - float(r["logit_b"]))
        letters = int(r["top_a"]) + int(r["top_b"])
        correct = int(r["top_b"] if k[-1] else r["top_a"])
        by_mode[k[1]].append([(margin > 0) + 0.5 * (margin == 0), letters, correct])
    if target:
        raise ValueError("missing rows")
    with (RESULTS / "prefill.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["mode", "n", "forced", "letter_top", "correct_top"])
        for t in INSTRUCTIONS:
            row = [t, len(by_mode[t]), *map(mean, zip(*by_mode[t], strict=True))]
            w.writerow(row)
            print(*row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--infer", action="store_true")
    p.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    a = p.parse_args()
    if a.infer:
        infer(a.models_dir)
    analyze()
