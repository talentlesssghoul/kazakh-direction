"""Score all frozen stimuli offline. No training, no model-specific remote code."""

import argparse
import gc
import hashlib
import json
import platform
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from resources import RESULTS, ROOT, digest
from stimuli import DOC_STYLES, pairs, task

DENSE = ("e5", "large", "qwen")
MODELS = (*DENSE, "bge")
OPTIONS = {"local_files_only": True, "trust_remote_code": False}


def write_jsonl(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for record in records:
            f.write(
                json.dumps(
                    record, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                + "\n"
            )
    tmp.replace(path)


def setup(name, device):
    path = ROOT / name
    meta = json.loads((path / "verified.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(path, **OPTIONS)
    if name == "qwen":
        tokenizer.padding_side = "left"
    cls = AutoModelForSequenceClassification if name == "bge" else AutoModel
    model, info = cls.from_pretrained(
        path,
        **OPTIONS,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError(info)
    model.eval().to(device)
    meta.update(
        {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": device,
            "dtype": str(model.dtype),
            "attention": "eager",
            "tokenizer": type(tokenizer).__name__,
            "model": type(model).__name__,
            "unused": info["unexpected_keys"],
        }
    )
    return model, tokenizer, meta


def inputs(name, text, is_query, instruction):
    if name == "e5":
        return ("query: " if is_query else "passage: ") + text
    if name in ("large", "qwen") and is_query:
        return f"Instruct: {instruction}\nQuery: {text}"
    return text


@torch.inference_mode()
def run_batch(items, *, name, model, tokenizer, device, batch, meta):
    paired = name == "bge"
    if paired:
        one, two = zip(*items, strict=True)
        enc = tokenizer(list(one), list(two), padding=False, truncation=False)
    else:
        enc = tokenizer(items, padding=False, truncation=False)
    lengths = [len(ids) for ids in enc["input_ids"]]
    if max(lengths) > 512:
        raise ValueError("Unexpected long input")
    if name == "qwen" and any(
        ids[-1] != tokenizer.convert_tokens_to_ids("<|endoftext|>")
        for ids in enc["input_ids"]
    ):
        raise ValueError("Missing end token")
    idx = sorted(range(len(items)), key=lengths.__getitem__)
    outputs = []
    meta["max_length"] = max(max(lengths), meta.get("max_length", 0))
    meta["tokens"] = meta.get("tokens", 0) + sum(lengths)
    meta["inputs"] = meta.get("inputs", 0) + len(items)
    print(name, "items", len(items), "lengths", min(lengths), max(lengths), flush=True)
    for offset in range(0, len(idx), batch):
        select = idx[offset : offset + batch]
        data = tokenizer.pad(
            {k: [v[i] for i in select] for k, v in enc.items()},
            padding=True,
            return_tensors="pt",
            verbose=False,
        )
        data = {k: v.to(device) for k, v in data.items()}
        out = model(**data)
        if paired:
            vals = out.logits.float().reshape(-1, 1)
        elif name == "qwen":
            vals = out.last_hidden_state[:, -1].float()
        else:
            mask = data["attention_mask"].unsqueeze(-1)
            h = out.last_hidden_state.float()
            vals = h.masked_fill(mask == 0, 0).sum(1) / mask.sum(1)
        if not paired:
            vals = torch.nn.functional.normalize(vals, p=2, dim=1)
        result = vals.cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite output")
        outputs.append(result)
        del vals, out, data
        if offset > 0 and offset % (batch * 40) == 0:
            print(name, "completed", offset, flush=True)
    return np.vstack(outputs)[np.argsort(idx)].astype(np.float64)


def score(name, groups, run):
    # Store the complete within-pair score matrix before any aggregation.
    if name == "bge":
        items = [(q, d) for p, docs, _ in groups for q in p.queries() for d in docs]
        values = run(items)
        data = []
        at = 0
        for p, docs, _ in groups:
            n = len(p.queries()) * len(docs)
            data.append(values[at : at + n].reshape(-1, len(docs)))
            at += n
        if at != len(values):
            raise ValueError("Pair mismatch")
        return data, None
    items = []
    spans = []
    for p, docs, _ in groups:
        start = len(items)
        items.extend(inputs(name, q, True, task(p)) for q in p.queries())
        boundary = len(items)
        items.extend(inputs(name, d, False, None) for d in docs)
        spans.append((start, boundary, len(items)))
    # Deduplicate repeated query text to isolate its score from batching differences.
    unique = list(dict.fromkeys(items))
    lookup = {v: i for i, v in enumerate(unique)}
    values = run(unique)[[lookup[v] for v in items]]
    if not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5):
        raise ValueError("bad normalization")
    vec = [
        (values[start:boundary], values[boundary:end]) for start, boundary, end in spans
    ]
    return [q @ d.T for q, d in vec], vec


def pool_eval(groups, vec, news):
    # Flat exhaustive search. Include BOTH directions of every pair.
    ids = [
        i
        for i, (p, _, _) in enumerate(groups)
        if p.split == ("news" if news else "test")
    ]
    out = []
    choices = (
        [("news", 0, 0)]
        if news
        else [(s, f, o) for s in DOC_STYLES for f in range(2) for o in range(2)]
    )
    for style, frame, order in choices:
        start = 0 if news else DOC_STYLES.index(style) * 8 + frame * 4 + order * 2
        di = []
        labels = []
        for i in ids:
            p, _, ys = groups[i]
            indices = range(len(ys)) if news else [start, start + 1]
            for j in indices:
                di.append(vec[i][1][j])
                labels.append((p.key, ys[j]))
        all_docs = np.vstack(di)
        for i in ids:
            p = groups[i][0]
            ss = vec[i][0] @ all_docs.T
            for qi in [0, 1, 4, 5] if news else [0, 1]:
                for mode, s in [("base", ss[qi]), ("reverse", ss[qi] - ss[qi ^ 1])]:
                    rank = np.argsort(-s, kind="stable")
                    # Calculate top-1, direction-agnostic top-1, and the reciprocal rank.
                    correct = np.array([labels[j] == (p.key, qi % 2) for j in rank])
                    k = int(np.flatnonzero(correct)[0]) + 1
                    ties = np.flatnonzero(abs(s - s.max()) < 1e-9)
                    out.append(
                        [
                            p.key,
                            style,
                            frame,
                            order,
                            qi,
                            mode,
                            len(labels),
                            sum(labels[j][0] == p.key for j in ties) / len(ties),
                            sum(labels[j] == (p.key, qi % 2) for j in ties) / len(ties),
                            k,
                        ]
                    )
    return out


def load_groups(split):
    if split == "news":
        from corpus import news

        return list(news())
    return [
        (p, p.documents(), [0, 1] * 12)
        for p in pairs()
        if split != "smoke" or p.split == "demo"
    ]


def measure(name, args):
    torch.manual_seed(27122026)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = args.device
    groups = load_groups(args.split)
    if not groups:
        raise ValueError("Expected at least one group")
    print("START", name, device, args.split, "groups", len(groups), flush=True)
    t = time.monotonic()
    model, tokenizer, meta = setup(name, device)
    if name == "qwen":
        model.config.use_cache = False
    run = partial(
        run_batch,
        name=name,
        model=model,
        tokenizer=tokenizer,
        device=device,
        batch=args.batch,
        meta=meta,
    )
    scores, vec = score(name, groups, run)
    meta["batch"] = args.batch
    meta["elapsed_s"] = round(time.monotonic() - t, 3)
    if args.split == "smoke":
        print(name, "smoke", scores[0].shape, meta, flush=True)
        # Repeat first group by itself to test pooling and masking under different padding.
        s2, _ = score(name, [groups[0]], run)
        diff = float(np.max(np.abs(s2[0] - scores[0])))
        print("smoke batch max abs diff", diff, flush=True)
        if diff > 5e-4:
            raise ValueError("padding dependence")
        return
    dest = RESULTS / args.split
    dest.mkdir(parents=True, exist_ok=True)
    files = [
        Path("stimuli.py"),
        Path("cities.tsv"),
        Path("languages.tsv"),
        Path("PROTOCOL.md"),
        Path("measure.py"),
    ]
    if args.split == "news":
        files.extend([RESULTS / "news.tsv", Path("corpus.py"), Path("extra.tsv")])
    meta["sources"] = {str(f): digest(f) for f in files}
    meta["input_sha256"] = hashlib.sha256(
        json.dumps(
            [(p.key, p.queries(), docs, ys) for p, docs, ys in groups],
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    write_jsonl(
        dest / (name + ".jsonl"),
        [
            {"key": p.key, "scores": s.round(10).tolist()}
            for (p, _, _), s in zip(groups, scores, strict=True)
        ],
    )
    if vec:
        pool = pool_eval(groups, vec, args.split == "news")
        write_jsonl(dest / (name + ".pool.jsonl"), pool)
    (dest / (name + ".meta.json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(name, "done", len(scores), "groups", meta["elapsed_s"], "sec", flush=True)
    del model, tokenizer, run
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["smoke", "controlled", "news"])
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cpu",
        choices=("mps", "cpu", "cuda"),
    )
    parser.add_argument("--batch", type=int, default=32)
    params = parser.parse_args()
    for model_name in params.models:
        measure(model_name, params)
