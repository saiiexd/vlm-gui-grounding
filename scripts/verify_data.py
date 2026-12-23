"""Check every downloaded data file against the checksum published by the source.
A file that does not match is renamed to *.bad so the download script fetches it again.
Usage: python3 scripts/verify_data.py   (then: bash scripts/download_data.sh)"""
import hashlib
import json
import os
import re
import urllib.request

API = "https://huggingface.co/api/datasets"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")


def listing(repo: str, folder: str) -> list[dict]:
    req = urllib.request.Request(f"{API}/{repo}/tree/main/{folder}", headers={"User-Agent": "generic-client"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


bad = 0
checks = [("HongxinLi/ScreenSpot_v2", "data", "screenspot_v2", lambda p: os.path.basename(p))]
for subset in sorted(os.listdir(os.path.join(ROOT, "aguvis"))):
    checks.append(("smolagents/aguvis-stage-1", subset, f"aguvis/{subset}",
                   lambda p: "train-%s.parquet" % re.search(r"train-(\d+)-of", p).group(1)))
for repo, folder, local, name in checks:
    for item in listing(repo, folder):
        path = os.path.join(ROOT, local, name(item["path"]))
        if not os.path.exists(path):
            continue
        ok = sha256(path) == item.get("lfs", {}).get("oid")
        print("ok " if ok else "BAD", os.path.relpath(path, ROOT), flush=True)
        if not ok:
            bad += 1
            os.replace(path, path + ".bad")
print(f"{bad} damaged file(s)")
