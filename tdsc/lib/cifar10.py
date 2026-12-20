"""Authenticated CIFAR-10/CIFAR-100 archive loader (no torchvision)."""
import io
import pickle
import tarfile

import numpy as np

from .trusted_io import read_verified_bytes


MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float64)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float64)
CIFAR100_MEAN = np.array([0.5071, 0.4867, 0.4408], dtype=np.float64)
CIFAR100_STD = np.array([0.2675, 0.2565, 0.2761], dtype=np.float64)
CIFAR10_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def normalisation(dataset_id):
    dataset_id = str(dataset_id).lower()
    if dataset_id == "cifar10":
        return MEAN, STD
    if dataset_id == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    raise ValueError("unsupported dataset %r" % dataset_id)


def load(tar_path, extract_dir=None, want=("test_batch",),
         expected_sha256=None, dataset_id="cifar10"):
    """Return named batches after authenticating and reading the archive in memory."""
    del extract_dir
    dataset_id = str(dataset_id).lower()
    if expected_sha256 is None:
        if dataset_id != "cifar10":
            raise ValueError("expected_sha256 is required for %s" % dataset_id)
        expected_sha256 = CIFAR10_SHA256
    if dataset_id == "cifar10":
        prefix = "cifar-10-batches-py/"
        members = {name: prefix + name for name in want}
        label_key = b"labels"
    elif dataset_id == "cifar100":
        unsupported = [name for name in want if name != "test_batch"]
        if unsupported:
            raise ValueError("unsupported CIFAR-100 batches %r" % unsupported)
        members = {"test_batch": "cifar-100-python/test"}
        label_key = b"fine_labels"
    else:
        raise ValueError("unsupported dataset %r" % dataset_id)
    payload = read_verified_bytes(tar_path, expected_sha256)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for name in want:
            member_name = members[name]
            member = archive.getmember(member_name)
            if not member.isfile() or member.name != member_name:
                raise ValueError("unexpected CIFAR archive member: %r" % member.name)
            fh = archive.extractfile(member)
            if fh is None:
                raise ValueError("cannot read CIFAR archive member: %r" % member.name)
            d = pickle.load(fh, encoding="bytes")
            X = d[b"data"].astype(np.float64).reshape(-1, 3, 32, 32) / 255.0
            y = np.asarray(d[label_key], dtype=np.int64)
            out[name] = (X, y)
    return out
