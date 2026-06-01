"""Download the real ARC-AGI-1 and ARC-AGI-2 datasets into ``data/``.

Run this once on a machine with internet access:

    python download_data.py

It clones the official repositories and arranges them as:

    data/ARC-AGI-1/training/*.json     data/ARC-AGI-1/evaluation/*.json
    data/ARC-AGI-2/training/*.json     data/ARC-AGI-2/evaluation/*.json

If ``git`` is unavailable it falls back to downloading the per-task JSON files
listed by the jsDelivr CDN.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

REPOS = {
    "ARC-AGI-1": ("https://github.com/fchollet/ARC-AGI.git", "master"),
    "ARC-AGI-2": ("https://github.com/arcprize/ARC-AGI-2.git", "main"),
}
GH = {
    "ARC-AGI-1": "fchollet/ARC-AGI@master",
    "ARC-AGI-2": "arcprize/ARC-AGI-2@main",
}


def _git_clone(url, dest, branch):
    subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, url, dest],
                   check=True)


def _cdn_download(pkg, dest):
    """Fallback: enumerate files via jsDelivr and fetch data/{training,evaluation}."""
    api = f"https://data.jsdelivr.com/v1/packages/gh/{pkg}?structure=flat"
    with urllib.request.urlopen(api, timeout=60) as r:
        files = json.load(r)["files"]
    base = f"https://cdn.jsdelivr.net/gh/{pkg}"
    for f in files:
        name = f["name"]
        if name.startswith("/data/training/") or name.startswith("/data/evaluation/"):
            out = os.path.join(dest, name.lstrip("/"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if os.path.exists(out):
                continue
            urllib.request.urlretrieve(base + name, out)


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, (url, branch) in REPOS.items():
        dest = os.path.join(DATA, name)
        if os.path.isdir(os.path.join(dest, "data", "training")):
            print(f"{name}: already present")
            continue
        try:
            print(f"{name}: git clone {url}")
            _git_clone(url, dest, branch)
            # flatten so data/<name>/training exists
            inner = os.path.join(dest, "data")
            if os.path.isdir(inner):
                for sub in ("training", "evaluation"):
                    src = os.path.join(inner, sub)
                    if os.path.isdir(src) and not os.path.isdir(os.path.join(dest, sub)):
                        os.symlink(src, os.path.join(dest, sub))
        except Exception as e:
            print(f"  git failed ({e}); falling back to jsDelivr CDN")
            _cdn_download(GH[name], dest)
        print(f"{name}: done -> {dest}")

    print("\nDatasets ready under data/. Point training at e.g. "
          "data/ARC-AGI-1/training (or data/ARC-AGI-1/data/training).")


if __name__ == "__main__":
    main()
