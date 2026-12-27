"""Text-only, forced-choice diagnostic for two local instruction checkpoints in MLX."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from resources import RESULTS, digest
from stimuli import pairs

MODELS = {
    "qwen2b": (
        "Qwen/Qwen3-VL-2B-Instruct",
        "89644892e4d85e24eaac8bacfd4f463576704203",
        ["7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"],
    ),
    "gemma12b": (
        "mlx-community/gemma-3-12b-it-4bit",
        "86cc6a8dedbc456dd0e4af01a9d09f396f77e558",
        [
            "995cbd05b7bfd8f5ab5307b476eb5496b5ec3f5256a9dd26366236ce8816c93f",
            "8b7af7eb5ff32109fc65cbcd0af5b8016ac0de46df17f40705f043f899495333",
        ],
    ),
}
INSTRUCTIONS = {
    "short": "",
    "head": "",
    "attention": "Сөйлемді мұқият оқы. Жауап бермес бұрын екі қаланың да атауына және сұраққа назар аудар.\n",
    "rule": "«Қаласынан» сөзі жолаушының қайдан шыққанын, ал «қаласына» сөзі қайда келгенін көрсетеді.\n",
}
ASK = ("Жолаушы қай қаладан шықты?", "Жолаушы қай қалаға келді?")
KEYS = ("A", "B")


def prompt(p, mode, i, role, option):
    sentence = p.document("short" if mode == "short" else "head", 0, i)
    a, b = (p.b, p.a) if option else (p.a, p.b)
    return f"{INSTRUCTIONS[mode]}{sentence}\n{ASK[role]}\nA) {a.name}\nB) {b.name}\nТек A немесе B әрпін жаз."


def gold(i, role, option):
    return (i % 2) ^ role ^ option


def cases(split):
    for p in pairs():
        if p.split != split:
            continue
        for mode, i, role, option in itertools.product(
            INSTRUCTIONS, range(4), range(2), range(2)
        ):
            yield (
                (p.key, mode, i, role, option, gold(i, role, option)),
                prompt(p, mode, i, role, option),
            )


def load_path(name, base):
    repo, rev, hashes = MODELS[name]
    folder = base / repo.split("/")[-1] / rev
    if not folder.is_dir():
        raise FileNotFoundError("Use --models-dir with verified local model folders")
    manifests = {p.name: digest(p) for p in sorted(folder.glob("*.safetensors"))}
    if list(manifests.values()) != hashes:
        raise ValueError("Weights do not match the published revision")
    for f in (
        "tokenizer_config.json",
        "chat_template.json",
        "tokenizer.json",
        "config.json",
    ):
        if (folder / f).exists():
            manifests[f] = digest(folder / f)
    return folder, {"repo": repo, "revision": rev, "files": manifests}


def run(args):
    import mlx.core as mx
    from mlx_lm import load

    os.environ["HF_HUB_OFFLINE"] = "1"
    t = time.monotonic()
    folder, meta = load_path(args.model, args.models_dir)
    print("Weights checked", args.model, flush=True)
    model, tok = load(str(folder), trust_remote_code=False)
    model.eval()
    batch = args.batch
    letters = [tok.encode(key, add_special_tokens=False) for key in KEYS]
    if not all(len(v) == 1 for v in letters) or letters[0] == letters[1]:
        raise ValueError("One token per answer required")
    ia, ib = [v[0] for v in letters]
    bins = defaultdict(list)
    inp = hashlib.sha256()
    examples = list(cases(args.split))
    if args.smoke:
        examples = examples[:32]
    for row, s in examples:
        text = tok.apply_chat_template(
            [{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(text, add_special_tokens=False)
        for key, y in zip(KEYS, letters, strict=True):
            if tok.encode(text + key, add_special_tokens=False) != ids + y:
                raise ValueError("Answer retokenizes the prefix")
        bins[len(ids)].append((row, ids))
        inp.update(text.encode() + b"\0")
    print(
        "Prompts",
        len(examples),
        "lengths",
        min(bins),
        max(bins),
        "buckets",
        len(bins),
        flush=True,
    )
    print("A/B tokens", ia, ib, "version", version("mlx-lm"), flush=True)
    values = []
    check_diff = None
    h = model.model.language_model
    head = (
        h.embed_tokens.as_linear
        if getattr(model, "lm_head", None) is None
        else model.lm_head
    )
    for length, records in sorted(bins.items()):
        for start in range(0, len(records), batch):
            here = records[start : start + batch]
            x = mx.array([ids for _, ids in here])
            # Use the official full forward pass for all scored examples.
            logits = model(x)[:, -1, :].astype(mx.float32)
            if check_diff is None:
                fast = head(h(x)[:, -1:, :])[:, 0, :].astype(mx.float32)
                solo = model(x[:1])[:, -1, :].astype(mx.float32)
                check_diff = mx.max(mx.abs((fast - logits)[:, [ia, ib]])).item()
                batch_diff = mx.max(mx.abs((solo - logits[:1])[:, [ia, ib]])).item()
                check = model(x)[:, -1, :].astype(mx.float32)
                if not mx.array_equal(logits[:, [ia, ib]], check[:, [ia, ib]]).item():
                    raise ValueError("Same batch, same model was not repeatable")
                print(
                    "Full vs optimized (diagnostic only)",
                    check_diff,
                    "full vs single",
                    batch_diff,
                    "full repeat exact",
                    flush=True,
                )
            ab = logits[:, [ia, ib]]
            top = mx.argmax(logits, axis=1)
            norm = mx.logsumexp(logits, axis=1)
            mx.eval(ab, top, norm)
            for (entry, _), scores, hi, z in zip(
                here, ab.tolist(), top.tolist(), norm.tolist(), strict=True
            ):
                values.append(
                    [*entry, length, *scores, z, int(hi == ia), int(hi == ib)]
                )
            if len(values) // 256 != (len(values) - len(here)) // 256:
                print(
                    "done", len(values), round(time.monotonic() - t, 1), "s", flush=True
                )
    print("End", len(values), round(time.monotonic() - t, 1), "s", flush=True)
    if args.smoke:
        return
    dest = RESULTS / "reader"
    dest.mkdir(exist_ok=True, parents=True)
    meta.update(
        {
            "mlx_lm": version("mlx-lm"),
            "mlx": version("mlx"),
            "transformers": version("transformers"),
            "batch": batch,
            "A": ia,
            "B": ib,
            "split": args.split,
            "prompts_sha256": inp.hexdigest(),
            "reader_sha256": digest(Path(__file__)),
            "head_check_abs": check_diff,
            "batch_check_abs": batch_diff,
            "scored": "model(x)[:, -1, :] with equal-length batches",
            "seconds": round(time.monotonic() - t, 2),
        }
    )
    prefix = dest / (args.model + "_" + args.split)
    with prefix.with_suffix(".tsv").open("w", newline="") as f:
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
                "log_z",
                "top_a",
                "top_b",
            ]
        )
        w.writerows(sorted(values))
    prefix.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--split", choices=["demo", "test"], default="test")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        arguments.split = "demo"
    run(arguments)
