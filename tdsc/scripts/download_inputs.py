#!/usr/bin/env python3
"""Download public experiment inputs and verify their complete SHA-256 digests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "model": {
        "filename": "cifar10_resnet20.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet20-4118986f.pt"
        ),
        "sha256": "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8",
    },
    "cifar": {
        "filename": "cifar-10-python.tar.gz",
        "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "sha256": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
    },
    "cifar100": {
        "filename": "cifar-100-python.tar.gz",
        "url": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "sha256": "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7",
    },
    "cifar10_resnet32": {
        "filename": "cifar10_resnet32.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet32-ef93fc4d.pt"
        ),
        "sha256": "ef93fc4d3ea83c08d75bfd6fc31af56047cfa241608c9ba3a1f6dc11cca20dd9",
    },
    "cifar10_resnet44": {
        "filename": "cifar10_resnet44.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet44-2a3cabcb.pt"
        ),
        "sha256": "2a3cabcbd9a591071cab99c0bcb6aa4f9baf3f73a43e6c2f67aa3ac18342388d",
    },
    "cifar10_resnet56": {
        "filename": "cifar10_resnet56.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet56-187c023a.pt"
        ),
        "sha256": "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b",
    },
    "cifar100_resnet20": {
        "filename": "cifar100_resnet20.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar100_resnet20-23dac2f1.pt"
        ),
        "sha256": "23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d",
    },
    "cifar100_resnet32": {
        "filename": "cifar100_resnet32.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar100_resnet32-84213ce6.pt"
        ),
        "sha256": "84213ce69c556d1e3b983dc13d154a92d4132113592eae55215a656f62bfb896",
    },
    "cifar100_resnet44": {
        "filename": "cifar100_resnet44.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar100_resnet44-ffe32858.pt"
        ),
        "sha256": "ffe32858c8e3c3b92ab8cb7b928dc7145f904991734f25f3718c9e080f06f2dc",
    },
    "cifar100_resnet56": {
        "filename": "cifar100_resnet56.pt",
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar100_resnet56-f2eff4c8.pt"
        ),
        "sha256": "f2eff4c8461ca1e0d39af83a65f7243bf7d29ec421efee3064bcee93a3caaa73",
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download(name, spec, data_dir, force=False):
    target = data_dir / spec["filename"]
    if target.exists():
        actual = sha256_file(target)
        if actual == spec["sha256"]:
            return {"name": name, "path": str(target), "status": "present", "sha256": actual}
        if not force:
            raise RuntimeError(
                "%s exists with SHA-256 %s; expected %s (use --force to replace)"
                % (target, actual, spec["sha256"])
            )

    part = target.with_name(target.name + ".part")
    if part.exists():
        part.unlink()
    request = Request(spec["url"], headers={"User-Agent": "p050-tdsc-reproduction/1"})
    try:
        with urlopen(request, timeout=60) as response, part.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
        actual = sha256_file(part)
        if actual != spec["sha256"]:
            raise RuntimeError(
                "downloaded %s with SHA-256 %s; expected %s"
                % (name, actual, spec["sha256"])
            )
        os.replace(str(part), str(target))
    finally:
        if part.exists():
            part.unlink()
    return {"name": name, "path": str(target), "status": "downloaded", "sha256": actual}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--only", choices=("all",) + tuple(INPUTS), default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    names = tuple(INPUTS) if args.only == "all" else (args.only,)
    records = [download(name, INPUTS[name], args.data_dir, args.force) for name in names]
    print(json.dumps({"success": True, "inputs": records}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
