"""Recalculate every portable analysis in an isolated temporary copy, with no model API."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    base = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="kk-replay-") as tmp:
        root = Path(tmp)
        files = []
        for p in base.rglob("*"):
            rel = p.relative_to(base)
            if any(s.startswith(".") for s in rel.parts) or "__pycache__" in rel.parts:
                continue
            inside = rel.parts[0] in ("results", "challenge")
            if not inside and not (
                len(rel.parts) == 1
                and p.suffix in (".sha256", ".py", ".tsv", ".md", ".html", ".js")
            ):
                continue
            if p.is_symlink() or p.stat().st_dev != base.stat().st_dev:
                raise ValueError(rel)
            if p.is_file():
                files.append(rel)
        for f in files:
            (root / f).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(base / f, root / f)
        old = {p: digest(root / p) for p in files if p.parts[0] == "results"}
        local = dict(
            os.environ,
            KK_CACHE=str(root / "unused"),
            HF_HUB_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=str(root),
        )

        def check(*argv):
            print("Verify", *argv, flush=True)
            proc = subprocess.run(
                [sys.executable, "-B", *argv],
                cwd=root,
                env=local,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )
            if proc.returncode:
                raise RuntimeError(proc.stdout[-1800:])
            if argv[0] == "-m" or argv[0] == "audit.py":
                print(proc.stdout[-490:].strip(), flush=True)

        check("-m", "unittest", "discover", "-v")
        check("audit.py")
        steps = [
            "analysis.py all",
            "letter.py",
            "sensitivity.py",
            "readout.py controlled",
            "readout.py news",
            "stations.py prove",
            "stations.py analyze",
            "anchor.py",
            "formats.py lexical",
            "formats.py analyze",
            "boundaries.py",
            "layout_check.py analyze",
            "pool.py controlled analyze",
            "pool.py news analyze",
            "cascade.py controlled",
            "cascade.py news",
            "reader_analysis.py",
            "decode.py analyze",
            "prefill.py",
            "kaz_pair.py analyze",
            "prefix.py",
            "prefix_models.py analyze",
            "punctuation.py analyze",
            "weights.py",
            "colon.py analyze",
            "context_test.py analyze",
            "axes.py",
            "label_control.py analyze",
            "news_fields.py analyze",
            "challenge.py check",
            "review.py",
            "field_review.py",
            "field_review.py --colon",
            "field_review.py --roles",
            "fields.py --roles check",
            "fields.py check",
            "fields.py --colon check",
            "demo.py",
            "demo.py --check",
        ]
        for args in steps:
            check(*args.split())
        if (root / "results/resolution.tsv").is_file():
            check("resolution.py", "--check")
        for name in ("e5", "large", "base", "kaz", "qwen", "bge"):
            check("fields.py", "replay", name)
            check("fields.py", "--colon", "replay", name)
            check("fields.py", "--roles", "replay", name)
        check("audit.py")
        new = {
            p.relative_to(root): digest(p)
            for p in (root / "results").rglob("*")
            if p.is_file()
        }
        changed = [str(p) for p in set(old) | set(new) if old.get(p) != new.get(p)]
        print("Generated demo", digest(root / "demo.html"))
        print("Result files", len(old), "byte changes", len(changed), *sorted(changed))
        if changed:
            raise ValueError(
                "Compare recorded and recomputed values and interpreter versions before relying on this replication"
            )


if __name__ == "__main__":
    run()
