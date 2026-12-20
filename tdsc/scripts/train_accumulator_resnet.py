#!/usr/bin/env python3
"""Exact fake-quantized CIFAR ResNet training and integer export.

CIFAR-10 is the default.  ``--dataset cifar100`` reads an authenticated
CIFAR-100 archive and a digest-authenticated 100-class checkpoint.
"""
import argparse
import io
import pickle
import tarfile
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import _bootstrap
from _bootstrap import DATA
from lib import cifar10
from lib.fmap import (accumulator_range_report, forward_fmap_arithmetic_report,
                      forward_fmap_batched, project_accumulator_rows,
                      quantise_resnet_fmap)
from lib.qat import fake_quantized_forward, make_quantization_state
from lib.resnet20 import (CIFAR10_RESNET_SHA256, load_resnet_cifar,
                          load_resnet_cifar10)
from lib.trusted_io import read_verified_bytes
from run_extraction import save_network, sha256_file


def load_cifar100(tar_path, expected_sha256):
    """Training and test sets of an authenticated CIFAR-100 archive."""
    payload = read_verified_bytes(tar_path, expected_sha256)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for name in ("train", "test"):
            member_name = "cifar-100-python/" + name
            member = archive.getmember(member_name)
            if not member.isfile() or member.name != member_name:
                raise ValueError(
                    "unexpected CIFAR-100 archive member: %r" % member.name)
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(
                    "cannot read CIFAR-100 archive member: %r" % member.name)
            data = pickle.load(handle, encoding="bytes")
            images = data[b"data"].astype(np.float64).reshape(
                -1, 3, 32, 32) / 255.0
            labels = np.asarray(data[b"fine_labels"], dtype=np.int64)
            out[name] = (images, labels)
    return out["train"][0], out["train"][1], out["test"][0], out["test"][1]


def batches(images, labels, batch_size, rng):
    order = rng.permutation(len(images))
    for start in range(0, len(order), batch_size):
        index = np.sort(order[start:start + batch_size])
        yield images[index], labels[index]


def augment(images, rng):
    """Deterministic CIFAR random crop and horizontal flip for one batch."""
    images = np.asarray(images, dtype=np.float64)
    padded = np.pad(images, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="constant")
    output = np.empty_like(images)
    offsets = rng.integers(0, 9, size=(len(images), 2))
    flips = rng.integers(0, 2, size=len(images), dtype=np.int64)
    for index, ((row, column), flip) in enumerate(zip(offsets, flips)):
        crop = padded[index, :, row:row + 32, column:column + 32]
        output[index] = crop[:, :, ::-1] if flip else crop
    return output


def refresh_quantization(model, weight_bits, activation_bits, accumulator_bits,
                         calibration_images, mean, std):
    unprojected, quantisation = quantise_resnet_fmap(
        model, weight_bits, activation_bits, calibration_images,
        normalise=(mean, std))
    state = make_quantization_state(
        weight_bits, activation_bits, accumulator_bits, quantisation,
        mean, std)
    return unprojected, quantisation, state


def evaluate_fake_accuracy(model, images, labels, state, batch_size,
                           exact=False):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            raw = torch.from_numpy(np.asarray(
                images[start:start + batch_size], dtype=np.float64))
            logits = fake_quantized_forward(
                model, raw, state, exact=exact, return_integer=True)
            correct += int((logits.argmax(1).cpu().numpy() ==
                            labels[start:start + batch_size]).sum())
    return 100.0 * correct / len(images)


def exact_fake_logits(model, images, state, batch_size):
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            raw = torch.from_numpy(np.asarray(
                images[start:start + batch_size], dtype=np.float64))
            logits = fake_quantized_forward(
                model, raw, state, exact=True, return_integer=True)
            outputs.append(logits.cpu().numpy().astype(np.int64))
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", default="resnet20")
    parser.add_argument("--checkpoint", default=os.path.join(
        DATA, "cifar10_resnet20.pt"))
    parser.add_argument("--checkpoint-sha256", default="")
    parser.add_argument("--weight-bits", type=int, default=4)
    parser.add_argument("--activation-bits", type=int, default=4)
    parser.add_argument("--accumulator-bits", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--schedule-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--max-test-images", type=int, default=0)
    parser.add_argument("--monitor-test-images", type=int, default=1000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"),
                        default="cifar10")
    parser.add_argument("--dataset-archive", default="")
    parser.add_argument("--dataset-sha256", default="")
    args = parser.parse_args()
    if args.dataset == "cifar100" and not (
            args.checkpoint_sha256 and args.dataset_archive
            and args.dataset_sha256):
        parser.error("cifar100 requires --checkpoint-sha256, "
                     "--dataset-archive and --dataset-sha256")

    os.makedirs(args.out_dir, exist_ok=False)
    torch.set_num_threads(max(1, int(args.threads)))
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.dataset == "cifar10":
        expected = (args.checkpoint_sha256
                    or CIFAR10_RESNET_SHA256[args.architecture])
        model, checkpoint_info = load_resnet_cifar10(
            args.checkpoint, args.architecture, expected)
    else:
        model, checkpoint_info = load_resnet_cifar(
            args.checkpoint, args.architecture, args.checkpoint_sha256,
            num_classes=100)
    model.eval()

    if args.dataset == "cifar10":
        names = tuple("data_batch_%d" % index for index in range(1, 6)) + (
            "test_batch",)
        loaded = cifar10.load(
            args.dataset_archive
            or os.path.join(DATA, "cifar-10-python.tar.gz"),
            want=names, expected_sha256=args.dataset_sha256 or None)
        train_images = np.concatenate(
            [loaded[name][0] for name in names[:-1]])
        train_labels = np.concatenate(
            [loaded[name][1] for name in names[:-1]])
        test_images, test_labels = loaded["test_batch"]
    else:
        train_images, train_labels, test_images, test_labels = (
            load_cifar100(args.dataset_archive, args.dataset_sha256))
    if args.max_train_images:
        train_images = train_images[:args.max_train_images]
        train_labels = train_labels[:args.max_train_images]
    if args.max_test_images:
        if args.max_test_images < 64:
            raise ValueError("max_test_images must be zero or at least 64")
        test_images = test_images[:args.max_test_images]
        test_labels = test_labels[:args.max_test_images]
    default_mean, default_std = cifar10.normalisation(args.dataset)
    mean = checkpoint_info.get("normalise_mean") or default_mean.tolist()
    std = checkpoint_info.get("normalise_std") or default_std.tolist()
    calibration_images = test_images[:64]

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9,
        weight_decay=5e-4, nesterov=True)
    schedule_epochs = args.schedule_epochs or args.epochs
    if schedule_epochs < args.epochs:
        raise ValueError("schedule_epochs must cover all executed epochs")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, schedule_epochs),
        eta_min=args.learning_rate / 100.0)
    history = []
    started = time.time()
    _unprojected, _quantisation, state = refresh_quantization(
        model, args.weight_bits, args.activation_bits, args.accumulator_bits,
        calibration_images, mean, std)

    for epoch in range(args.epochs):
        model.eval()
        loss_sum = 0.0
        examples = 0
        for images, labels in batches(
                train_images, train_labels, args.batch_size, rng):
            augmented = augment(images, rng)
            raw = torch.from_numpy(augmented)
            target = torch.from_numpy(labels)
            logits = fake_quantized_forward(
                model, raw, state, exact=False, return_integer=False)
            task_loss = F.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            task_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(task_loss.detach()) * len(images)
            examples += len(images)

        scheduler.step()
        _unprojected, _quantisation, state = refresh_quantization(
            model, args.weight_bits, args.activation_bits,
            args.accumulator_bits, calibration_images, mean, std)
        monitor_count = min(len(test_images), max(
            64, int(args.monitor_test_images)))
        accuracy = evaluate_fake_accuracy(
            model, test_images[:monitor_count], test_labels[:monitor_count],
            state, args.batch_size)
        record = {
            "epoch": epoch + 1,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "task_loss": loss_sum / examples,
            "monitor_integer_accuracy": accuracy,
            "monitor_images": int(monitor_count),
        }
        history.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)

    training_wall_time = time.time() - started
    unprojected, quantisation, state = refresh_quantization(
        model, args.weight_bits, args.activation_bits, args.accumulator_bits,
        calibration_images, mean, std)
    before = accumulator_range_report(unprojected)
    projected, guarantee = project_accumulator_rows(
        unprojected, args.accumulator_bits)

    fake_logits = exact_fake_logits(
        model, test_images, state, batch_size=min(args.batch_size, 32))
    simulator_started = time.time()
    integer_logits = forward_fmap_batched(projected, test_images, batch=16)
    simulator_wall_time = time.time() - simulator_started
    exact_export_match = bool(np.array_equal(fake_logits, integer_logits))
    exact_export_max_abs_error = int(
        np.abs(fake_logits - integer_logits).max())
    if not exact_export_match:
        raise AssertionError(
            "fake-quantized export mismatch: max_abs_error=%d" %
            exact_export_max_abs_error)

    test_arithmetic = forward_fmap_arithmetic_report(
        projected, test_images, args.accumulator_bits, batch=16)
    integer_accuracy = 100.0 * float(np.mean(
        integer_logits.argmax(1) == test_labels))
    if (guarantee["minimum_signed_bits"] > args.accumulator_bits
            or guarantee["overflow_count"]
            or test_arithmetic["minimum_signed_bits"] > args.accumulator_bits
            or test_arithmetic["overflow_count"]):
        raise AssertionError("accumulator verification failed")

    arrays_path = os.path.join(args.out_dir, "integer_model.npz")
    metadata_path = os.path.join(args.out_dir, "integer_model.json")
    save_network(projected, arrays_path, metadata_path)
    float_path = os.path.join(args.out_dir, "fine_tuned_float.pt")
    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, float_path)
    result = {
        "schema": "p050-exact-qat-finetune-v2",
        "args": vars(args),
        "checkpoint": checkpoint_info,
        "training": history,
        "quantisation": quantisation,
        "unprojected_accumulator": before,
        "accumulator_guarantee": guarantee,
        "test_set_arithmetic": test_arithmetic,
        "integer_simulator_test_accuracy": integer_accuracy,
        "fake_integer_test_accuracy": 100.0 * float(np.mean(
            fake_logits.argmax(1) == test_labels)),
        "exact_export_match": exact_export_match,
        "exact_export_max_abs_error": exact_export_max_abs_error,
        "guarantee_scope": (
            "exact integer row bounds after per-tensor quantisation; residual "
            "main and shortcut terms are bounded jointly in every training "
            "forward and independently rechecked after export"),
        "training_forward": (
            "simulator-matched fake-integer forward with straight-through "
            "rounding and row projection, and zero clipping gradient outside "
            "the represented interval"),
        "integer_arrays": arrays_path,
        "integer_metadata": metadata_path,
        "integer_arrays_sha256": sha256_file(arrays_path),
        "integer_metadata_sha256": sha256_file(metadata_path),
        "float_checkpoint_sha256": sha256_file(float_path),
        "training_wall_time_sec": training_wall_time,
        "integer_simulator_wall_time_sec": simulator_wall_time,
        "export_verification_wall_time_sec": (
            time.time() - started - training_wall_time),
        "wall_time_sec": time.time() - started,
    }
    result_path = os.path.join(args.out_dir, "result.json")
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, default=lambda x: (
            x.tolist() if isinstance(x, np.ndarray) else x))
        handle.write("\n")
    print(json.dumps({
        "result": result_path,
        "minimum_signed_bits": guarantee["minimum_signed_bits"],
        "overflow_count": guarantee["overflow_count"],
        "exact_export_match": exact_export_match,
        "integer_simulator_test_accuracy": integer_accuracy,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
