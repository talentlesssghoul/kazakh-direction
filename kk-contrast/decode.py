"""Bounded greedy answers for the forced-choice audit. Preserve formatting information."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from reader import MODELS, cases, load_path
from resources import RESULTS, digest
from stimuli import rows

MAX_TOKENS = 12
DEST = RESULTS / "reader"


def parse(text, ended):
    if not ended:
        return "truncated", ""
    if text in ("A", "B"):
        return "exact", text
    x = text.strip()
    if x in ("A", "B"):
        return "space", x
    if x in ("**A**", "**B**"):
        return "bold", x[2]
    return "other", ""


def run(args):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mx.set_cache_limit(2**30)
    name = args.model
    old = json.loads((DEST / (name + "_test.json")).read_text())
    folder, version_info = load_path(name, args.models_dir)
    if old["files"] != version_info["files"]:
        raise ValueError("Checkpoint mismatch")
    eos_file = folder / "generation_config.json"
    stop = json.loads(eos_file.read_text())["eos_token_id"]
    stops = set(stop if isinstance(stop, list) else [stop])
    model, tok = load(str(folder), trust_remote_code=False)
    model.eval()
    ia, ib = old["A"], old["B"]
    limits = old["batch"]
    inp = hashlib.sha256()
    batch_by_length = defaultdict(list)
    for key, text in cases("test"):
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tokids = tok.encode(prefix, add_special_tokens=False)
        batch_by_length[len(tokids)].append((key, tokids))
        inp.update(prefix.encode() + b"\0")
    if old["prompts_sha256"] != inp.hexdigest():
        raise ValueError("Different prompts")
    print(name, "input hash matches, EOS", sorted(stops), flush=True)
    baseline = {}
    for r in rows(DEST / (name + "_test.tsv")):
        k = (
            r["key"],
            r["mode"],
            *(int(r[t]) for t in ["doc", "role", "option", "gold"]),
        )
        baseline[k] = (float(r["logit_a"]), float(r["logit_b"]))
    results = []
    top = Counter()
    discrepancies = []
    for length, group in sorted(batch_by_length.items()):
        for first in range(0, len(group), limits):
            here = group[first : first + limits]
            prefix = mx.array([ids for _, ids in here])
            cache = make_prompt_cache(model)
            answers = [[] for _ in here]
            ended = [False] * len(here)
            for step in range(MAX_TOKENS):
                logits = model(prefix, cache=cache)[:, -1, :].astype(mx.float32)
                best = mx.argmax(logits, axis=1)
                next_ids = best.tolist()
                if not step:
                    top.update(next_ids)
                    for (k, _), (a, b) in zip(
                        here, logits[:, [ia, ib]].tolist(), strict=True
                    ):
                        a0, b0 = baseline[k]
                        discrepancies.append(max(abs(a - a0), abs(b - b0)))
                for j, t in enumerate(next_ids):
                    if ended[j]:
                        continue
                    if t in stops:
                        ended[j] = True
                    else:
                        answers[j].append(t)
                if all(ended):
                    break
                prefix = best[:, None]
            for (k, _), answer, eos in zip(here, answers, ended, strict=True):
                text = tok.decode(answer)
                kind, selection = parse(text, eos)
                results.append(
                    {
                        "key": list(k),
                        "tokens": answer,
                        "eos": eos,
                        "format": kind,
                        "letter": selection,
                    }
                )
            del cache
            if len(results) // 512 > (len(results) - len(here)) // 512:
                print("completed", len(results), flush=True)
    if len(results) != 2048:
        raise ValueError("incomplete")
    meta = {
        "max_tokens": MAX_TOKENS,
        "stop": sorted(stops),
        "generation_config": digest(eos_file),
        "mlx_lm": version("mlx-lm"),
        "mlx": version("mlx"),
        "batch": limits,
        "checkpoint": old["revision"],
        "code": digest(Path(__file__)),
        "input": inp.hexdigest(),
        "greedy_top_counts": dict(top),
        "max_first_ab_change": max(discrepancies),
        "changed_first_ab": sum(float(v > 0) for v in discrepancies),
        "answers": sorted(results, key=lambda x: x["key"]),
    }
    (DEST / (name + "_greedy.json")).write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(
        name,
        "max delta",
        max(discrepancies),
        "top",
        [(t, tok.decode([t])[:10], n) for t, n in top.most_common(6)],
        flush=True,
    )
    print(name, "formats", Counter(r["format"] for r in results), flush=True)


def analyze():
    import csv

    out = []
    for name in MODELS:
        raw = json.loads((DEST / (name + "_greedy.json")).read_text())
        if raw["code"] != digest(Path(__file__)):
            raise ValueError("code changed")
        ref = {k for k, _ in cases("test")}
        scores = defaultdict(Counter)
        for r in raw["answers"]:
            k = tuple(r["key"])
            ref.remove(k)
            mode, gold = k[1], k[-1]
            n = scores[mode]
            n["total"] += 1
            n[r["format"]] += 1
            match = r["letter"] == "AB"[gold]
            n["correct"] += int(match)
            n["exact_correct"] += int(match and r["format"] == "exact")
            n["valid"] += bool(r["letter"])
        if ref:
            raise ValueError("incomplete")
        for mode in ["short", "head", "attention", "rule"]:
            col = [
                "total",
                "exact",
                "exact_correct",
                "space",
                "bold",
                "other",
                "truncated",
                "valid",
                "correct",
            ]
            out.append([name, mode, *[scores[mode][k] for k in col]])
            print(*out[-1], flush=True)
    with (RESULTS / "greedy.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["model", "mode", *col])
        w.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=[*MODELS, "analyze"])
    p.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    a = p.parse_args()
    if a.model == "analyze":
        analyze()
    else:
        run(a)
