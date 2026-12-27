"""Download only the listed public files at fixed commits, without credentials."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

CORPUS = (
    "datasets/kz-transformers/multidomain-kazakh-dataset",
    "7a1fcdf9830b1c34b44b3038aafb672447f41890",
)
ASSETS = {
    "e5": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    ),
    "large": (
        "intfloat/multilingual-e5-large-instruct",
        "274baa43b0e13e37fafa6428dbc7938e62e5c439",
        "dd6b6e4f52db0a7aff83a13d10e6c5342ef9f6ab799bad3221f4b35ef390fa85",
    ),
    "qwen": (
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    ),
    "bge": (
        "BAAI/bge-reranker-v2-m3",
        "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
    ),
    "leipzig": (
        *CORPUS,
        "8e95f43f83f2fedd47be45cf51645986e040bbacfc967d9b373eefe0578eeb90",
    ),
    "kazakhNews": (
        *CORPUS,
        "281385ce0a684030c89da16c5c8d845ce90fb56ed0ba5f183237421d79c937c1",
    ),
}
ROOT = Path(os.environ.get("KK_CACHE", "cache"))
RESULTS = Path("results")
HF = "https://huggingface.co/"
CURL = [
    "curl",
    "-q",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
    "-fsSL",
    "--connect-timeout",
    "30",
    "--speed-time",
    "50",
    "--speed-limit",
    "5000",
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    repo, rev, checksum = ASSETS[name]
    dataset = repo.startswith("datasets/")
    dest = ROOT / name
    dest.mkdir(parents=True, exist_ok=True)
    url = (
        HF
        + "api/"
        + ("" if dataset else "models/")
        + repo
        + "/revision/"
        + rev
        + "?blobs=true"
    )
    meta = json.loads(subprocess.check_output([*CURL, "--retry", "3", url]))
    if meta["sha"] != rev or meta.get("gated") or meta.get("private"):
        raise ValueError("Not the expected public revision")
    index = {f["rfilename"]: f for f in meta["siblings"]}
    names = (
        [name + ".csv"]
        if dataset
        else [
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            *(
                ["special_tokens_map.json"]
                if "special_tokens_map.json" in index
                else []
            ),
            "model.safetensors",
        ]
    )
    manifest = {}
    for file in names:
        target = dest / file
        temp = target.with_suffix(target.suffix + ".part")
        info = index[file]
        sha = info.get("lfs", {}).get("sha256")
        if file == names[-1] and sha != checksum:
            raise ValueError("Pinned SHA-256 mismatch")
        if target.exists():
            if target.stat().st_size != info["size"]:
                raise ValueError("Existing file has a different size")
        else:
            if shutil.disk_usage(dest).free - info["size"] < 50 * 2**30:
                raise OSError("Preserve a 50 GiB free space reserve")
            url = HF + repo + "/resolve/" + rev + "/" + file
            for attempt in range(4):
                print(
                    name, file, info["size"], "bytes, attempt", attempt + 1, flush=True
                )
                if temp.exists() and temp.stat().st_size == info["size"]:
                    break
                r = subprocess.run(
                    [*CURL, "--continue-at", "-", "-o", str(temp), url], check=False
                )
                if r.returncode == 0:
                    break
                if attempt < 3:
                    time.sleep(3 * (attempt + 1))
            if not temp.exists() or temp.stat().st_size != info["size"]:
                raise OSError("Incomplete file " + file)
        path = target if target.exists() else temp
        got = digest(path)
        if sha and sha != got:
            raise ValueError("Download checksum mismatch: " + file)
        if (
            not sha
            and hashlib.sha1(
                b"blob %d\0" % info["size"] + path.read_bytes()
            ).hexdigest()
            != info["blobId"]
        ):
            raise ValueError("Git blob mismatch: " + file)
        if path == temp:
            temp.rename(target)
        manifest[file] = got
    (dest / "verified.json").write_text(
        json.dumps({"repo": repo, "revision": rev, "sha256": manifest}, indent=2) + "\n"
    )
    print(name, "verified", rev, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=ASSETS)
    for name in parser.parse_args().names:
        fetch(name)
