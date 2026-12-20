# TDSC identifiability and recovery experiments

Code and compact records for **Model Identifiability in Permutation-Based
Hybrid FHE Inference**. The package reproduces the recovery table (Table I),
the finite-domain enumeration (Tables II and III) and the input-normalization
check of the evaluation section.

## Contents

- `scripts/run_e2_job.py`: one whole-network recovery. It runs the
  process-isolated extraction (oracle, attacker, evaluator), the completion
  stage when the clone has constant-zero channels, the structural check and
  the final verifier, and writes one receipt.
- `scripts/reproduce_recovery_table.py`: runs any row of Table I with the
  frozen configuration and builds the table from the receipts.
- `scripts/train_accumulator_resnet.py`: fine-tunes a float checkpoint to a
  four-bit model whose integer accumulators fit in 16 signed bits.
- `models4bit/`: the six four-bit models of Table I, with digests and
  training records.
- `scripts/identifiability_exhaustive.py`: finite-domain transcript classes and
  hidden-frame control (Tables II and III).
- `scripts/reproduce_public_inference.py`, `scripts/verify_normal_inference.py`:
  the input-normalization check.
- `scripts/run_checks.py`: offline release, regression and smoke checks.
- `safhire_replay/`: replays recorded attack sessions through the public
  Safhire implementation and compares the replies.
- `lib/`: library code; `reference/`: compact reference outputs.

## Environment

Python 3.10, NumPy 1.24.4 and PyTorch 2.10.0 (CPU):

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Inputs

The public checkpoints of
[chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models)
and the CIFAR-10 and CIFAR-100 archives are downloaded and authenticated by
their full SHA-256 digests:

```bash
python3 scripts/download_inputs.py
```

Loaders authenticate the complete bytes before parsing; checkpoints load with
`weights_only=True`. See `SECURITY.md`.

## Checks

```bash
python3 scripts/run_checks.py
```

This compiles the code, audits the release manifest and reference digests,
runs the regression suites and a reduced finite enumeration. It does not run a
whole-network recovery.

## Table I: recovery under one frozen extractor

Each row runs the extractor at tag `tdsc-extractor-v2-freeze` with the
configuration of its bit width. One row:

```bash
python3 scripts/reproduce_recovery_table.py list
python3 scripts/reproduce_recovery_table.py run dev-r20-8 --run-root ~/p050-runs --cores 0-7
```

A row succeeds (`b_strict_structural_full` in its receipt) when every
extraction record is certified, the structural check verifies every observable
affine map in one channel ordering and all 10,000 test logit vectors match. A
row needs one process per stage on the given cores and at most 60 GiB of
memory; on an Intel i9-10940X with eight cores, the eight-bit rows take 21 to
103 minutes and the four-bit ResNet-32 rows about 140 minutes.

After running rows, print the table:

```bash
python3 scripts/reproduce_recovery_table.py table --run-root ~/p050-runs
```

Expected results:

| Set | Network | Bits | Accuracy (%) | Extraction sessions | Completion sessions | Reply bits | Result |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | ResNet-20 | 8 | 92.09 | 4,074 | 139 | 19 | exact |
| CIFAR-10 | ResNet-32 | 8 | 93.09 | 6,365 | 54 | 20 | exact |
| CIFAR-10 | ResNet-44 | 8 | 93.32 | 9,726 | 178 | 20 | exact |
| CIFAR-10 | ResNet-56 | 8 | 94.12 | 11,524 | -- | 20 | exact |
| CIFAR-10 | ResNet-20 | 4 | 86.57-86.63 | 9,672-10,472 | 34-38 | 16 | exact |
| CIFAR-10 | ResNet-32 | 4 | 85.81-86.01 | 26,978-27,113 | 52-79 | 16 | exact |
| CIFAR-100 | ResNet-20 | 8 | 68.49 | 4,066 | -- | 19 | exact |
| CIFAR-100 | ResNet-32 | 8 | 69.65 | 6,829 | -- | 20 | exact |
| CIFAR-100 | ResNet-44 | 8 | 71.38 | 9,035 | -- | 20 | exact |
| CIFAR-100 | ResNet-56 | 8 | 72.13 | 11,678 | -- | 20 | exact |
| CIFAR-100 | ResNet-20 | 4 | 46.66 | 12,447 | -- | 16 | exact |
| CIFAR-100 | ResNet-32 | 4 | 50.84 | 873 | -- | 16 | stops at `layer1.0.conv1` |

The CIFAR-100 rows are the held-out models: their checkpoints were downloaded,
and their four-bit models trained, only after the extractor was frozen.
`reference/recovery/summary.json` lists these entries for the runs above.

## Four-bit models

`models4bit/` contains the integer models used in Table I
(`integer_model.npz`, `integer_model.json`), their digests in `SHA256SUMS`, and
a `training.json` with the training arguments, accuracy and accumulator check.
To retrain one, for example the CIFAR-100 ResNet-20:

```bash
python3 scripts/train_accumulator_resnet.py \
  --architecture resnet20 \
  --checkpoint data/cifar100_resnet20.pt \
  --checkpoint-sha256 23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d \
  --dataset cifar100 --dataset-archive data/cifar-100-python.tar.gz \
  --dataset-sha256 85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7 \
  --accumulator-bits 16 --weight-bits 4 --activation-bits 4 \
  --epochs 30 --batch-size 256 --learning-rate 0.0005 --threads 8 \
  --seed 20261220 --monitor-test-images 1000 --out-dir ~/p050-models/cifar100-resnet20
```

The trainer accepts a model only if the exported integer model reproduces the
fake-quantized logits exactly and no accumulator exceeds 16 signed bits.

## Tables II and III: finite-domain enumeration

```bash
python3 scripts/identifiability_exhaustive.py --max-control-width 6 \
  --output results/identifiability/result.json
python3 scripts/verify_finite_reference.py
```

## Input normalization

```bash
python3 scripts/test_input_normalization.py
python3 scripts/reproduce_public_inference.py --out results/public-inference-new
```

The first command checks the normalization rewrite against a scalar reference
on 12 geometries. The second compares ordinary inference on all 10,000 CIFAR-10
test images with the explicitly normalized reference. To include the two
eight-bit fine-tunes used in the paper, run `scripts/verify_normal_inference.py`
with `--checkpoints official qat-w8-s0 qat-w8-s1`; their checkpoints are in
`data/checkpoints/` and their training code is in `training/legacy_qat/`.
Compact outputs are in `reference/normal-inference-20261002/`.

## License and citation

BSD 3-Clause; see `LICENSE`, `THIRD_PARTY_NOTICES.md` and `CITATION.cff`.
The checkpoints are from chenyaofo/pytorch-cifar-models (BSD 3-Clause); the
CIFAR archives are from the [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html).
