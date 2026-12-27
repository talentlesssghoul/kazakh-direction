"""Check encoding invariants with the four exact tokenizers used for measurement."""

import json
from collections import Counter

import tokenizers
from transformers import AutoTokenizer

from analysis import NEURAL, writer
from resources import RESULTS, ROOT, digest
from stimuli import DOC_STYLES, pairs


def encode(tok, model, p, document, qindex=0):
    if model == "bge":
        return tok(p.queries()[qindex], document)["input_ids"]
    return tok(("passage: " if model == "e5" else "") + document)["input_ids"]


def verify():
    output = []
    summary = []
    for model in NEURAL:
        path = ROOT / model
        v = json.loads((path / "verified.json").read_text())
        if digest(path / "tokenizer.json") != v["sha256"]["tokenizer.json"]:
            raise ValueError("wrong tokenizer")
        tok = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        print(model, type(tok).__name__, tokenizers.__version__, flush=True)
        for p in pairs():
            for style in DOC_STYLES:
                for f in range(2):
                    for i in range(2):
                        a = p.document(style, f, i)
                        b = p.document(style, f, i ^ 3)
                        va = encode(tok, model, p, a)
                        vb = encode(tok, model, p, b)
                        ok = Counter(va) == Counter(vb)
                        same_length = len(va) == len(vb)
                        if style == "head":
                            if Counter(a.split()) != Counter(b.split()) or Counter(
                                a
                            ) != Counter(b):
                                raise ValueError("Not a minimal pair")
                            if va == vb:
                                raise ValueError("Identical token sequences")
                        output.append(
                            [
                                model,
                                p.key,
                                p.split,
                                style,
                                f,
                                i,
                                len(va),
                                len(vb),
                                int(same_length),
                                int(ok),
                                int(va == vb),
                                sum(x != y for x, y in zip(va, vb, strict=False))
                                if same_length
                                else "NA",
                            ]
                        )
        for split in ["test", "transfer", "demo"]:
            for style in DOC_STYLES:
                values = [
                    x
                    for x in output
                    if x[0] == model and x[2] == split and x[3] == style
                ]
                record = [
                    model,
                    split,
                    style,
                    len(values),
                    *[sum(v[i] for v in values) for i in (8, 9, 10)],
                ]
                summary.append(record)
                if split == "test":
                    print(record)
    writer(
        "tokens_by_pair.tsv",
        [
            "model",
            "key",
            "split",
            "style",
            "frame",
            "order",
            "n0",
            "n1",
            "length_match",
            "multiset_match",
            "sequence_match",
            "mismatched_positions",
        ],
        output,
    )
    writer(
        "tokens.tsv",
        [
            "model",
            "split",
            "style",
            "pairs",
            "length_match",
            "multiset_match",
            "sequence_match",
        ],
        summary,
    )


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    verify()
