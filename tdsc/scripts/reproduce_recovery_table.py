#!/usr/bin/env python3
"""Run one row of the paper's recovery table, or build the table from receipts.

  run ROW --run-root DIR --cores 0-7   run the frozen extractor on one model
  table --run-root DIR                 print the table from completed receipts
  list                                 list the rows

Every row uses the frozen configuration of its bit width; nothing is tuned per
model. Inputs are fetched with scripts/download_inputs.py.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS4 = ROOT / "models4bit"

DATASETS = {
    "cifar10": ("cifar-10-python.tar.gz",
                "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", 10),
    "cifar100": ("cifar-100-python.tar.gz",
                 "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7", 100),
}
CHECKPOINTS = {
    ("cifar10", 20): "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8",
    ("cifar10", 32): "ef93fc4d3ea83c08d75bfd6fc31af56047cfa241608c9ba3a1f6dc11cca20dd9",
    ("cifar10", 44): "2a3cabcbd9a591071cab99c0bcb6aa4f9baf3f73a43e6c2f67aa3ac18342388d",
    ("cifar10", 56): "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b",
    ("cifar100", 20): "23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d",
    ("cifar100", 32): "84213ce69c556d1e3b983dc13d154a92d4132113592eae55215a656f62bfb896",
    ("cifar100", 44): "ffe32858c8e3c3b92ab8cb7b928dc7145f904991734f25f3718c9e080f06f2dc",
    ("cifar100", 56): "f2eff4c8461ca1e0d39af83a65f7243bf7d29ec421efee3064bcee93a3caaa73",
}
# (row id, set, dataset, depth, bits, bundled four-bit model directory)
ROWS = [
    ("dev-r20-8", "development", "cifar10", 20, 8, None),
    ("dev-r32-8", "development", "cifar10", 32, 8, None),
    ("dev-r44-8", "development", "cifar10", 44, 8, None),
    ("dev-r56-8", "development", "cifar10", 56, 8, None),
    ("dev-r20-4a", "development", "cifar10", 20, 4, "cifar10-resnet20-s20261216"),
    ("dev-r20-4b", "development", "cifar10", 20, 4, "cifar10-resnet20-s20261218"),
    ("dev-r32-4a", "development", "cifar10", 32, 4, "cifar10-resnet32-s20261218"),
    ("dev-r32-4b", "development", "cifar10", 32, 4, "cifar10-resnet32-s20261219"),
    ("heldout-r20-8", "held-out", "cifar100", 20, 8, None),
    ("heldout-r32-8", "held-out", "cifar100", 32, 8, None),
    ("heldout-r44-8", "held-out", "cifar100", 44, 8, None),
    ("heldout-r56-8", "held-out", "cifar100", 56, 8, None),
    ("heldout-r20-4", "held-out", "cifar100", 20, 4, "cifar100-resnet20-s20261220"),
    ("heldout-r32-4", "held-out", "cifar100", 32, 4, "cifar100-resnet32-s20261220"),
]
ROW = {row[0]: row for row in ROWS}
SETTINGS = {
    8: ["--completion-controls", "1,2,4,8,16,32,64,128,255",
        "--aggregate-carriers", "16"],
    4: ["--w-bits", "4", "--reply-bits", "16",
        "--completion-controls", "1,2,4,8,15", "--aggregate-carriers", "4"],
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path, expected):
    if not path.exists():
        raise SystemExit("missing %s; run scripts/download_inputs.py" % path)
    actual = sha256_file(path)
    if actual != expected:
        raise SystemExit("%s has SHA-256 %s, expected %s" % (path, actual, expected))


def command_for(row_id, run_root, cores):
    _, _, dataset, depth, bits, model4 = ROW[row_id]
    archive, archive_sha, classes = DATASETS[dataset]
    checkpoint = DATA / ("%s_resnet%d.pt" % (dataset, depth))
    require(checkpoint, CHECKPOINTS[(dataset, depth)])
    require(DATA / archive, archive_sha)
    command = [
        sys.executable, str(ROOT / "scripts" / "run_e2_job.py"), "resnet%d" % depth,
        "--run-root", str(run_root), "--repo", str(ROOT.parent),
        "--venv", sys.executable, "--cores", cores, "--run-tag", row_id,
        "--dataset", dataset, "--num-classes", str(classes),
        "--checkpoint", str(checkpoint), "--checkpoint-sha256", CHECKPOINTS[(dataset, depth)],
        "--dataset-archive", str(DATA / archive), "--dataset-sha256", archive_sha,
    ]
    if model4:
        directory = MODELS4 / model4
        sums = dict(
            reversed(line.split()) for line in
            (MODELS4 / "SHA256SUMS").read_text().splitlines() if line.strip())
        arrays = sums["%s/integer_model.npz" % model4]
        meta = sums["%s/integer_model.json" % model4]
        require(directory / "integer_model.npz", arrays)
        require(directory / "integer_model.json", meta)
        command += ["--integer-model-dir", str(directory),
                    "--integer-model-arrays-sha256", arrays,
                    "--integer-model-meta-sha256", meta]
    return command + SETTINGS[bits]


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize(row, receipt_path, provenance, tag):
    """Return the Table I entries of one completed run."""
    row_id, group, dataset, depth, bits, model4 = row
    receipt = load(receipt_path)
    stage = lambda kind: provenance / ("e2-resnet%d-%s-%s" % (depth, kind, tag)) / "result.json"
    extraction = load(stage("extraction")) if stage("extraction").exists() else {}
    completion = (load(stage("completion"))
                  if receipt.get("completion_required") and stage("completion").exists()
                  else None)
    evaluator = (completion or extraction).get("evaluator") or {}
    accuracy = evaluator.get("accuracy_private")
    if accuracy is None and model4:
        accuracy = load(MODELS4 / model4 / "training.json")["integer_test_accuracy"]
    widths = [
        ((stage_result.get("oracle") or {}).get("arithmetic") or {}).get("minimum_signed_bits")
        for stage_result in (extraction, completion) if stage_result]
    widths = [width for width in widths if width is not None]
    overflow16 = [
        (((stage_result.get("oracle") or {}).get("arithmetic") or {})
         .get("candidate_signed_widths", {}).get("16", {}).get("overflow_evaluations"))
        for stage_result in (extraction, completion) if stage_result]
    sessions = ((extraction.get("attacker") or {}).get("attack_summary") or {}).get(
        "sessions_total") or ((extraction.get("oracle") or {}).get("oracle_counters") or {}).get(
        "n_sessions")
    return {
        "row": row_id, "set": group, "dataset": dataset, "network": "ResNet-%d" % depth,
        "bits": bits, "accuracy_percent": round(accuracy, 2) if accuracy is not None else None,
        "extraction_sessions": sessions,
        "completion_sessions": (completion["oracle"]["oracle_counters"]["n_sessions"]
                                if completion else None),
        "reply_bits": max(widths) if widths else None,
        "signed16_overflow_evaluations": (sum(overflow16) if bits == 4 and
                                          None not in overflow16 else None),
        "outcome_class": receipt["outcome_class"],
        "exact": receipt["outcome_class"] == "b_strict_structural_full",
    }


def table(run_root, as_json=False):
    provenance = ROOT / "results" / "provenance"
    receipts = Path(run_root) / "receipts"
    entries = []
    for row in ROWS:
        receipt_path = receipts / ("phase1b-resnet%d-%s.json" % (row[3], row[0]))
        if receipt_path.exists():
            entries.append(summarize(row, receipt_path, provenance, row[0]))
        else:
            entries.append({"row": row[0], "outcome_class": "not run"})
    if as_json:
        print(json.dumps(entries, indent=2, sort_keys=True))
        return
    print("| Row | Network | Bits | Accuracy (%) | Extraction sessions | "
          "Completion sessions | Reply bits | Result |")
    print("|---|---|---|---|---|---|---|---|")
    for entry, row in zip(entries, ROWS):
        if entry["outcome_class"] == "not run":
            print("| %s | ResNet-%d | %d | | | | | not run |" % (row[0], row[3], row[4]))
            continue
        print("| %s | %s | %d | %s | %s | %s | %s | %s |" % (
            entry["row"], entry["network"], entry["bits"], entry["accuracy_percent"],
            entry["extraction_sessions"], entry["completion_sessions"] or "--",
            entry["reply_bits"], "exact" if entry["exact"] else entry["outcome_class"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("row", choices=sorted(ROW))
    run.add_argument("--run-root", required=True, type=Path)
    run.add_argument("--cores", default="0-7")
    run.add_argument("--dry-run", action="store_true")
    show = sub.add_parser("table")
    show.add_argument("--run-root", required=True, type=Path)
    show.add_argument("--json", action="store_true")
    sub.add_parser("list")
    args = parser.parse_args()
    if args.mode == "list":
        for row in ROWS:
            print("%-14s %-11s %-8s ResNet-%d %d-bit" % row[:5])
        return 0
    if args.mode == "table":
        table(args.run_root.resolve(), args.json)
        return 0
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    command = command_for(args.row, run_root, args.cores)
    print(" ".join(command), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(command, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
