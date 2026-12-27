"""Same-ID controls and an independent CPU rerun of the matched E5 checkpoints."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analysis import ci, save_json, writer
from punctuation import FAMILIES, FORMS, accuracy, groups, margins, matrices, methods
from resources import RESULTS, digest

MODELS = ("base", "kaz")
MASKS = ("1111", "0000")
DIR = RESULTS / "weights"


def inputs():
    return [
        ["query: " + q for q in e.queries()] + ["passage: " + t for t in d]
        for e, d, _ in groups(FORMS)
    ]


def checksum(v):
    return hashlib.sha256(
        json.dumps(
            v, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def verify():
    for fname in ["weights-plan.sha256", "crossover-plan.sha256"]:
        for line in Path(fname).read_text().splitlines():
            h, p = line.split(maxsplit=1)
            if digest(Path(p)) != h:
                raise ValueError(p)


def cpu(model, tok, strings):
    import torch

    # No run_batch, no GPU, explicit unpadded token selection and float64 pooling.
    out = []
    with torch.inference_mode():
        for start in range(0, len(strings), 16):
            batch = tok(
                strings[start : start + 16],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            feats = model(**batch).last_hidden_state.detach().numpy()
            for x, mask in zip(feats, batch["attention_mask"].numpy(), strict=True):
                v = x[mask.astype(bool)].astype(np.float64).mean(axis=0)
                out.append(v / np.linalg.norm(v))
    result = np.stack(out)
    if not np.isfinite(result).all() or result.shape != (len(strings), 768):
        raise ValueError(result.shape)
    return result


def cosine(x, y):
    return (x * y).sum(axis=-1) / (
        np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    )


def fit():
    import torch

    from measure import setup, write_jsonl

    torch.manual_seed(27122026)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    verify()
    data = inputs()
    all_text = [item for row in data for item in row]
    indexes = [4 * FORMS.index(k) + i for k in MASKS for i in range(4)] + list(
        range(4 * len(FORMS), 4 * len(FORMS) + 16)
    )
    kept = [row[i] for row in data for i in indexes]
    ids = {}
    vectors = {}
    metadata = {}
    DIR.mkdir(exist_ok=True)
    for name in MODELS:
        model, tok, meta = setup(name, "cpu")
        all_ids = tok(all_text, padding=False, truncation=False)["input_ids"]
        shapes = checksum([(n, list(t.shape)) for n, t in model.named_parameters()])
        ids[name] = all_ids
        meta.update(
            {
                "ids_sha256": checksum(all_ids),
                "parameters": shapes,
                "text_sha256": checksum(all_text),
                "count": len(all_ids),
                "scored": len(kept),
                "batch": 16,
                "code": digest(Path(__file__)),
            }
        )
        vectors[name] = cpu(model, tok, kept).reshape(32, 24, -1)
        metadata[name] = meta
        print("CPU", name, meta["ids_sha256"], len(kept), flush=True)
        del model
    if (
        ids["base"] != ids["kaz"]
        or metadata["base"]["parameters"] != metadata["kaz"]["parameters"]
    ):
        raise ValueError("Not matched")
    equalities = []
    flat = ids["base"]
    for a, b in (
        ("1010", "city_colons"),
        ("0101", "label_dots"),
        ("1100", "0011"),
        ("1001", "0110"),
        ("0000", "1111"),
    ):
        pairs = [
            (
                flat[k * len(data[0]) + FORMS.index(a) * 4 + i],
                flat[k * len(data[0]) + FORMS.index(b) * 4 + i],
            )
            for k in range(32)
            for i in range(4)
        ]
        equalities.append(
            [
                a,
                b,
                len(pairs),
                sum(len(u) == len(v) for u, v in pairs),
                sum(Counter(u) == Counter(v) for u, v in pairs),
                sum(u == v for u, v in pairs),
            ]
        )
    writer(
        "weights/equality.tsv",
        ["mask1", "mask2", "queries", "same_length", "same_bag", "identical"],
        equalities,
    )
    u, v = (vectors[n] for n in MODELS)
    c = []
    for j, k in enumerate(MASKS):
        a, b = u[:, 4 * j : 4 * j + 4], v[:, 4 * j : 4 * j + 4]
        c.append(
            [
                k,
                "query",
                float(cosine(a, b).mean()),
                float(cosine(a[:, 0] - a[:, 1], b[:, 0] - b[:, 1]).mean()),
                float(cosine(a[:, 0] - a[:, 3], b[:, 0] - b[:, 3]).mean()),
            ]
        )
    for j, k in enumerate(FAMILIES):
        a, b = u[:, 8 + 8 * j : 16 + 8 * j], v[:, 8 + 8 * j : 16 + 8 * j]
        left, right = [0, 2, 4, 6], [3, 1, 7, 5]
        val = float(cosine(a[:, left] - a[:, right], b[:, left] - b[:, right]).mean())
        c.append([k, "document", float(cosine(a, b).mean()), "", val])
    writer(
        "weights/geometry.tsv",
        ["set", "kind", "mean_cosine", "swap_name_cosine", "move_n_cosine"],
        c,
    )
    rec = []
    for qa in MODELS:
        for db in MODELS:
            s = vectors[qa][:, :8] @ vectors[db][:, 8:].transpose(0, 2, 1)
            for ix, x in enumerate(s):
                rec.append(
                    {
                        "q": qa,
                        "d": db,
                        "key": f"u{ix:02d}",
                        "scores": x.round(10).tolist(),
                    }
                )
    write_jsonl(DIR / "scores.jsonl", rec)
    save_json("weights/meta.json", metadata)


def analyze():
    verify()
    from analysis import byline

    data = byline(DIR / "scores.jsonl")
    table = []
    checks = []
    for qa in MODELS:
        for db in MODELS:
            raw = [r for r in data if r["q"] == qa and r["d"] == db]
            if [r["key"] for r in raw] != [f"u{i:02d}" for i in range(32)]:
                raise ValueError("incorrect set")
            original = matrices(qa) if qa == db else None
            for j, k in enumerate(MASKS):
                values = np.asarray([r["scores"] for r in raw])[:, 4 * j : 4 * j + 4]
                outcomes = methods(margins(values))
                if original is not None:
                    ref = original[k]
                    m = methods(margins(ref))
                    checks.append(
                        [
                            qa,
                            k,
                            float(np.max(abs(values - ref))),
                            *[
                                int((accuracy(m[t]) != accuracy(outcomes[t])).sum())
                                for t in ("base", "reverse", "move_n", "balanced")
                            ],
                        ]
                    )
                for family, sl in zip(
                    FAMILIES, (slice(None, 4), slice(4, None)), strict=True
                ):
                    for t in ("base", "reverse", "move_n", "balanced"):
                        trial = accuracy(outcomes[t][:, :, sl])
                        table.append(
                            [
                                qa,
                                db,
                                family,
                                t,
                                k,
                                trial.size,
                                int((trial == 1).sum()),
                                int((trial == 0.5).sum()),
                                trial.mean(),
                            ]
                        )
    writer(
        "weights/mixed.tsv",
        [
            "query",
            "document",
            "family",
            "method",
            "mask",
            "n",
            "wins",
            "ties",
            "accuracy",
        ],
        table,
    )
    writer(
        "weights/repeat.tsv",
        [
            "model",
            "mask",
            "max_abs",
            "base_changes",
            "reverse_changes",
            "move_changes",
            "balanced_changes",
        ],
        checks,
    )
    effects = []
    for family, sl in zip(FAMILIES, (slice(None, 4), slice(4, None)), strict=True):
        for method in ("base", "reverse", "move_n", "balanced"):
            vals = []
            for name in MODELS:
                f = matrices(name)

                def acc(k, f=f, sl=sl, method=method):
                    return accuracy(methods(margins(f[k]))[method][:, :, sl]).mean(
                        axis=(1, 2)
                    )

                vals.append(np.stack([acc("1111"), acc("0000")]))
            a, b = vals
            for contrast, score in [
                ("base_full_minus_bare", a[0] - a[1]),
                ("kaz_full_minus_bare", b[0] - b[1]),
                ("base_minus_kaz_full", a[0] - b[0]),
                ("base_minus_kaz_bare", a[1] - b[1]),
                ("interaction", (a[0] - a[1]) - (b[0] - b[1])),
            ]:
                d = ci(score)
                effects.append(
                    [
                        family,
                        method,
                        contrast,
                        d["mean"],
                        *d["ci95"],
                        d["plus"],
                        d["minus"],
                        d["zero"],
                    ]
                )
                if method == "reverse":
                    print(*effects[-1])
    writer(
        "weights/crossover.tsv",
        ["family", "method", "contrast", "mean", "lo", "hi", "plus", "minus", "zero"],
        effects,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--infer", action="store_true")
    a = p.parse_args()
    if a.infer:
        fit()
    analyze()
