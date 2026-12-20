#!/usr/bin/env python3
"""Process-isolated P050 whole-network extraction regression.

The orchestrator never loads the victim checkpoint.  A spawn-started oracle
process loads and quantises the victim, then exposes only a raw byte protocol:
start a session, submit integer round messages, read an ordered integer reply,
or read counters.  A second spawn-started process reconstructs an all-zero
public network from a shape/quantisation manifest and runs the attack with
diagnostics disabled.  Only after that process exits does a third process load
the victim and compare the recovered model on the test set.

The RPC uses Connection.send_bytes/recv_bytes only.  It never calls recv(), so
attacker-controlled pickle objects are not deserialised by the oracle.
"""

from __future__ import print_function

import faulthandler
import hashlib
import gzip
import json
import multiprocessing as mp
import os
import signal
import struct
import sys
import time
import traceback

import numpy as np

import _bootstrap
from _bootstrap import DATA, RESULTS


RUN_NAME = os.environ.get(
    "TDSC_RPC_RUN", "tdsc-extraction")
OUT_REL = os.environ.get("TDSC_RPC_OUT", os.path.join("provenance", RUN_NAME))
OUT_DIR = os.path.join(RESULTS, OUT_REL)
W_BITS = int(os.environ.get("TDSC_RPC_WBITS", 8))
MODEL_ARCH = os.environ.get("TDSC_MODEL_ARCH", "resnet20").lower()
INTEGER_MODEL_DIR = os.environ.get("TDSC_INTEGER_MODEL_DIR", "")
MAX_RECORDS = int(os.environ.get("TDSC_RPC_MAX_RECORDS", "0"))
SMOKE_MODE = bool(int(os.environ.get("TDSC_RPC_SMOKE", "0")))
N_TEST = int(os.environ.get("TDSC_RPC_NTEST", 10000))
BUDGET = float(os.environ.get("TDSC_RPC_BUDGET", 1800))
T_STEPS = int(os.environ.get("TDSC_RPC_T", 3))
EVAL_TIMEOUT = float(os.environ.get("TDSC_RPC_EVAL_TIMEOUT", 1800))
DIAGNOSTICS = bool(int(os.environ.get("TDSC_RPC_DIAGNOSTICS", 0)))
SKIP_EVALUATOR = bool(int(os.environ.get("TDSC_RPC_SKIP_EVALUATOR", 0)))
TRACE_ARITHMETIC = bool(int(os.environ.get("TDSC_RPC_TRACE_ARITHMETIC", 0)))
ACCUMULATOR_BITS = int(os.environ.get("TDSC_RPC_ACCUMULATOR_BITS", "0"))
PROBE_RANGE_BITS = int(os.environ.get("TDSC_RPC_PROBE_RANGE_BITS", "0"))

PRIVATE_ATTACKER_CONFIG_KEYS = frozenset((
    "checkpoint", "cifar", "oracle_seed", "expected_model_sha256",
    "private_model_sha256", "seed", "integer_model_arrays",
    "integer_model_meta",
))
PRIVATE_ATTACKER_ENV_KEYS = (
    "TDSC_MODEL_CHECKPOINT", "TDSC_MODEL_CHECKPOINT_SHA256",
    "TDSC_DATASET_ARCHIVE", "TDSC_DATASET_SHA256",
    "TDSC_INTEGER_MODEL_DIR", "TDSC_INTEGER_MODEL_ARRAYS_SHA256",
    "TDSC_INTEGER_MODEL_META_SHA256",
    "TDSC_RPC_SEED", "TDSC_RPC_ORACLE_SEED",
    "TDSC_RPC_EXPECT_MODEL_SHA256",
    "TDSC_CLASS_SEED", "TDSC_CLASS_ORACLE_SEED",
)

OP_NEW_SESSION = 1
OP_ROUND = 2
OP_STATS = 3
OP_CLOSE = 4

RESP_NONE = 0
RESP_ARRAY = 1
RESP_JSON = 2
RESP_ERROR = 255


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_file_sha256(path, expected_sha256, label):
    expected = str(expected_sha256).lower()
    if len(expected) != 64:
        raise ValueError("%s SHA-256 must contain 64 hex digits" % label)
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            "%s SHA-256 mismatch: expected %s, got %s" %
            (label, expected, actual))
    return actual


def run_binding_from_environment():
    keys = {
        "run_id": "TDSC_RUN_ID",
        "checkpoint_sha256": "TDSC_MODEL_CHECKPOINT_SHA256",
        "dataset_id": "TDSC_DATASET_ID",
        "configuration_hash": "TDSC_CONFIGURATION_HASH",
        "code_commit": "TDSC_CODE_COMMIT",
    }
    binding = {}
    for output_key, environment_key in keys.items():
        value = os.environ.get(environment_key, "")
        if not value:
            raise ValueError("%s is required" % environment_key)
        binding[output_key] = str(value).lower() if output_key in (
            "checkpoint_sha256", "configuration_hash") else str(value)
    return binding


def forbidden_attacker_roots(
        data_root, checkpoint, dataset_archive, integer_model_dir, paths):
    """Private roots and exact stage outputs that the attacker may not open."""
    roots = [
        os.path.abspath(data_root),
        os.path.dirname(os.path.abspath(checkpoint)),
        os.path.dirname(os.path.abspath(dataset_archive)),
    ]
    if integer_model_dir:
        roots.append(os.path.abspath(integer_model_dir))
    roots.extend(os.path.abspath(paths[key]) for key in (
        "oracle_report", "evaluator_report", "arithmetic_trace"))
    return list(dict.fromkeys(roots))


def audit_attacker_view(config, module_globals):
    """Assert that process-spawn inputs expose public attack data only."""
    del module_globals
    leaked_config = sorted(PRIVATE_ATTACKER_CONFIG_KEYS.intersection(config))
    leaked_environment = sorted(
        key for key in PRIVATE_ATTACKER_ENV_KEYS if key in os.environ)
    audit = {
        "public_config_keys": sorted(config),
        "private_config_keys_present": leaked_config,
        "private_environment_keys_present": leaked_environment,
    }
    if leaked_config or leaked_environment:
        raise AssertionError("private information entered attacker view: %r" % audit)
    return audit


def remove_private_environment_for_spawn():
    """Temporarily remove private parent variables before attacker spawn."""
    saved = {}
    for key in PRIVATE_ATTACKER_ENV_KEYS:
        if key in os.environ:
            saved[key] = os.environ.pop(key)
    return saved


def restore_private_environment(saved):
    for key, value in saved.items():
        os.environ[key] = value


def open_stage_diagnostics(path):
    """Enable crash and SIGUSR1-triggered Python tracebacks for one child."""
    handle = open(path, "a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=handle, all_threads=True)
    try:
        faulthandler.register(
            signal.SIGUSR1, file=handle, all_threads=True, chain=False)
    except (AttributeError, RuntimeError):
        pass
    return handle


def stage_progress(handle, stage, started, layer=None, candidates=None,
                   redraws=None, **fields):
    """Write one flushed stage-progress record."""
    if handle is None:
        return
    record = {
        "elapsed_sec": round(time.time() - started, 3),
        "stage": str(stage),
    }
    if layer is not None:
        record["layer"] = str(layer)
    if candidates is not None:
        record["candidate_count"] = int(candidates)
    if redraws is not None:
        record["redraw_count"] = int(redraws)
    record.update(fields)
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def close_stage_diagnostics(handle):
    if handle is None:
        return
    try:
        faulthandler.unregister(signal.SIGUSR1)
    except (AttributeError, RuntimeError):
        pass
    handle.close()


def terminate_child(process, terminate_timeout=10, kill_timeout=10):
    """Terminate and then kill a multiprocessing child if it does not exit."""
    if process is None or not process.is_alive():
        return
    process.terminate()
    process.join(float(terminate_timeout))
    if process.is_alive():
        process.kill()
        process.join(float(kill_timeout))


def wait_for_child(process, timeout, label, companions=(),
                   terminate_timeout=10, kill_timeout=10):
    """Join one child or synchronously stop every listed child on timeout."""
    process.join(float(timeout))
    if process.is_alive():
        for child in (process,) + tuple(companions):
            terminate_child(child, terminate_timeout, kill_timeout)
        raise RuntimeError("%s exceeded orchestration timeout" % label)
    return process.exitcode


def write_canonical_gzip_ndjson(path, rows):
    """Write deterministic gzip and hash both file and canonical content."""
    content_digest = hashlib.sha256()
    with open(path, "wb") as raw:
        with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            for row in rows:
                payload = (
                    json.dumps(row, sort_keys=True, separators=(",", ":"))
                    + "\n"
                ).encode("utf-8")
                content_digest.update(payload)
                handle.write(payload)
    return sha256_file(path), content_digest.hexdigest()


def signed_bits_for_range(minimum, maximum):
    """Smallest two's-complement width containing [minimum, maximum]."""
    minimum, maximum = int(minimum), int(maximum)
    bits = 1
    while minimum < -(1 << (bits - 1)) or maximum > (1 << (bits - 1)) - 1:
        bits += 1
    return bits


def arithmetic_summary(rows):
    widths = (8, 12, 14, 16, 19, 20, 22, 24, 32)
    by_round = {}
    for row in rows:
        item = by_round.setdefault(row["round_name"], {
            "round": int(row["round"]),
            "round_name": row["round_name"],
            "evaluations": 0,
            "cache_hits": 0,
            "input_min": None,
            "input_max": None,
            "input_below_zero": 0,
            "input_above_activation_max": 0,
            "input_above_message_max": 0,
            "output_min": None,
            "output_max": None,
        })
        item["evaluations"] += 1
        item["cache_hits"] += int(row["cache_hit"])
        item["input_below_zero"] += int(row["input_below_zero"])
        item["input_above_activation_max"] += int(
            row["input_above_activation_max"])
        item["input_above_message_max"] += int(
            row["input_above_message_max"])
        for key, value, reducer in (
                ("input_min", row["input_min"], min),
                ("input_max", row["input_max"], max),
                ("output_min", row["output_min"], min),
                ("output_max", row["output_max"], max)):
            if value is not None:
                item[key] = value if item[key] is None else reducer(
                    item[key], value)
    ordered = sorted(by_round.values(), key=lambda item: item["round"])
    for item in ordered:
        item["output_absmax"] = max(
            abs(int(item["output_min"])), abs(int(item["output_max"])))
        item["minimum_signed_bits"] = signed_bits_for_range(
            item["output_min"], item["output_max"])
    global_min = min(item["output_min"] for item in ordered)
    global_max = max(item["output_max"] for item in ordered)
    width_checks = {}
    for bits in widths:
        lower, upper = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        overflow = [
            row for row in rows
            if row["output_min"] < lower or row["output_max"] > upper
        ]
        width_checks[str(bits)] = {
            "signed_min": lower,
            "signed_max": upper,
            "overflow_evaluations": len(overflow),
            "first_overflow": (None if not overflow else {
                "evaluation": overflow[0]["evaluation"],
                "session": overflow[0]["session"],
                "round": overflow[0]["round"],
                "round_name": overflow[0]["round_name"],
                "output_min": overflow[0]["output_min"],
                "output_max": overflow[0]["output_max"],
            }),
        }
    return {
        "trace_rows": len(rows),
        "input_below_zero": sum(row["input_below_zero"] for row in rows),
        "input_above_activation_max": sum(
            row["input_above_activation_max"] for row in rows),
        "input_above_message_max": sum(
            row["input_above_message_max"] for row in rows),
        "global_output_min": global_min,
        "global_output_max": global_max,
        "global_output_absmax": max(abs(global_min), abs(global_max)),
        "minimum_signed_bits": signed_bits_for_range(global_min, global_max),
        "candidate_signed_widths": width_checks,
        "deployment_width_mapping": None,
        "scope_note": (
            "Widths are hypothetical two's-complement accumulator ranges for "
            "the abstract exact-integer simulator; no Safhire arithmetic "
            "mapping is inferred."
        ),
        "per_round": ordered,
    }


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, set):
        return [jsonable(v) for v in sorted(value)]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def model_digest(net):
    digest = hashlib.sha256()
    for key in ("W", "b"):
        digest.update(np.ascontiguousarray(net.stem[key]).tobytes())
    for block in net.blocks:
        for key in ("W1", "b1", "W2", "b2", "S", "bs"):
            digest.update(np.ascontiguousarray(block[key]).tobytes())
    for key in ("W", "b"):
        digest.update(np.ascontiguousarray(net.fc[key]).tobytes())
    return digest.hexdigest()


def public_manifest(net):
    manifest = {
        "schema": "p050-public-zero-network-v1",
        "A": int(net.A),
        "stem": {
            "W_shape": list(net.stem["W"].shape),
            "b_shape": list(net.stem["b"].shape),
            "eta": float(net.stem["eta"]),
        },
        "blocks": [
            {
                "name": str(block["name"]),
                "W1_shape": list(block["W1"].shape),
                "b1_shape": list(block["b1"].shape),
                "W2_shape": list(block["W2"].shape),
                "b2_shape": list(block["b2"].shape),
                "S_shape": list(block["S"].shape),
                "bs_shape": list(block["bs"].shape),
                "eta1": float(block["eta1"]),
                "eta": float(block["eta"]),
                "shortcut": str(block["shortcut"]),
                "C_in": int(block["C_in"]),
                "C_out": int(block["C_out"]),
            }
            for block in net.blocks
        ],
        "fc": {
            "W_shape": list(net.fc["W"].shape),
            "b_shape": list(net.fc["b"].shape),
        },
    }
    model_name = str(getattr(net, "model_name", "resnet20"))
    if model_name != "resnet20":
        manifest["model_name"] = model_name
        manifest["blocks_per_stage"] = int(len(net.blocks) // 3)
    return manifest


def zero_network_from_manifest(manifest):
    from lib.resnet20 import IntResNet20

    stem_meta = manifest["stem"]
    stem = {
        "W": np.zeros(stem_meta["W_shape"], dtype=np.int64),
        "b": np.zeros(stem_meta["b_shape"], dtype=np.int64),
        "eta": float(stem_meta["eta"]),
    }
    blocks = []
    for item in manifest["blocks"]:
        blocks.append({
            "name": item["name"],
            "W1": np.zeros(item["W1_shape"], dtype=np.int64),
            "b1": np.zeros(item["b1_shape"], dtype=np.int64),
            "eta1": float(item["eta1"]),
            "W2": np.zeros(item["W2_shape"], dtype=np.int64),
            "b2": np.zeros(item["b2_shape"], dtype=np.int64),
            "S": np.zeros(item["S_shape"], dtype=np.int64),
            "bs": np.zeros(item["bs_shape"], dtype=np.int64),
            "eta": float(item["eta"]),
            "shortcut": item["shortcut"],
            "C_in": int(item["C_in"]),
            "C_out": int(item["C_out"]),
        })
    fc_meta = manifest["fc"]
    fc = {
        "W": np.zeros(fc_meta["W_shape"], dtype=np.int64),
        "b": np.zeros(fc_meta["b_shape"], dtype=np.int64),
    }
    net = IntResNet20(stem, blocks, fc, int(manifest["A"]))
    net.model_name = str(manifest.get("model_name", "resnet20"))
    return net


def secret_nonzero_count(net):
    count = sum(int(np.count_nonzero(net.stem[k])) for k in ("W", "b"))
    count += sum(
        int(np.count_nonzero(block[k]))
        for block in net.blocks
        for k in ("W1", "b1", "W2", "b2", "S", "bs")
    )
    count += sum(int(np.count_nonzero(net.fc[k])) for k in ("W", "b"))
    return count


def save_network(net, array_path, meta_path):
    arrays = {
        "stem_W": np.ascontiguousarray(net.stem["W"], dtype=np.int64),
        "stem_b": np.ascontiguousarray(net.stem["b"], dtype=np.int64),
        "fc_W": np.ascontiguousarray(net.fc["W"], dtype=np.int64),
        "fc_b": np.ascontiguousarray(net.fc["b"], dtype=np.int64),
    }
    meta = {
        "schema": "p050-recovered-int-resnet20-v1",
        "A": int(net.A),
        "stem_eta": float(net.stem["eta"]),
        "blocks": [],
    }
    model_name = str(getattr(net, "model_name", "resnet20"))
    if model_name != "resnet20":
        meta["model_name"] = model_name
    for index, block in enumerate(net.blocks):
        prefix = "block_%02d_" % index
        for key in ("W1", "b1", "W2", "b2", "S", "bs"):
            arrays[prefix + key] = np.ascontiguousarray(
                block[key], dtype=np.int64)
        meta["blocks"].append({
            "name": str(block["name"]),
            "eta1": float(block["eta1"]),
            "eta": float(block["eta"]),
            "shortcut": str(block["shortcut"]),
            "C_in": int(block["C_in"]),
            "C_out": int(block["C_out"]),
        })
    np.savez_compressed(array_path, **arrays)
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_network(array_path, meta_path):
    from lib.resnet20 import IntResNet20

    with open(meta_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    with np.load(array_path, allow_pickle=False) as arrays:
        stem = {
            "W": arrays["stem_W"].astype(np.int64, copy=True),
            "b": arrays["stem_b"].astype(np.int64, copy=True),
            "eta": float(meta["stem_eta"]),
        }
        blocks = []
        for index, item in enumerate(meta["blocks"]):
            prefix = "block_%02d_" % index
            block = {
                key: arrays[prefix + key].astype(np.int64, copy=True)
                for key in ("W1", "b1", "W2", "b2", "S", "bs")
            }
            block.update({
                "name": item["name"],
                "eta1": float(item["eta1"]),
                "eta": float(item["eta"]),
                "shortcut": item["shortcut"],
                "C_in": int(item["C_in"]),
                "C_out": int(item["C_out"]),
            })
            blocks.append(block)
        fc = {
            "W": arrays["fc_W"].astype(np.int64, copy=True),
            "b": arrays["fc_b"].astype(np.int64, copy=True),
        }
    net = IntResNet20(stem, blocks, fc, int(meta["A"]))
    net.model_name = str(meta.get("model_name", "resnet20"))
    return net


def transcript_update(digest, direction, payload):
    digest.update(direction)
    digest.update(struct.pack("<Q", len(payload)))
    digest.update(payload)


def encode_round(vectors, read):
    payload = bytearray(struct.pack("<BBH", OP_ROUND, int(bool(read)), len(vectors)))
    for vector in vectors:
        arr = np.ascontiguousarray(np.asarray(vector, dtype="<i8").ravel())
        payload.extend(struct.pack("<Q", arr.size))
        payload.extend(arr.tobytes())
    return bytes(payload)


def decode_round(payload):
    if len(payload) < 4:
        raise ValueError("short round request")
    op, read, count = struct.unpack_from("<BBH", payload, 0)
    if op != OP_ROUND:
        raise ValueError("wrong round opcode")
    cursor = 4
    vectors = []
    for _ in range(count):
        if cursor + 8 > len(payload):
            raise ValueError("truncated vector length")
        size = struct.unpack_from("<Q", payload, cursor)[0]
        cursor += 8
        nbytes = int(size) * 8
        if cursor + nbytes > len(payload):
            raise ValueError("truncated vector body")
        vector = np.frombuffer(
            payload, dtype="<i8", count=int(size), offset=cursor
        ).astype(np.int64, copy=True)
        cursor += nbytes
        vectors.append(vector)
    if cursor != len(payload):
        raise ValueError("trailing bytes in round request")
    return bool(read), vectors


def encode_array(array):
    arr = np.ascontiguousarray(np.asarray(array, dtype="<i8").ravel())
    return bytes([RESP_ARRAY]) + struct.pack("<Q", arr.size) + arr.tobytes()


def decode_array(payload):
    if not payload or payload[0] != RESP_ARRAY or len(payload) < 9:
        raise ValueError("invalid array response")
    size = struct.unpack_from("<Q", payload, 1)[0]
    if len(payload) != 9 + int(size) * 8:
        raise ValueError("array response length mismatch")
    return np.frombuffer(payload, dtype="<i8", count=int(size), offset=9).astype(
        np.int64, copy=True)


def encode_json_response(value):
    return bytes([RESP_JSON]) + canonical_json(value)


def decode_json_response(payload):
    if not payload or payload[0] != RESP_JSON:
        raise ValueError("invalid JSON response")
    return json.loads(payload[1:].decode("utf-8"))


def encode_error(exc):
    message = "%s: %s" % (type(exc).__name__, exc)
    return bytes([RESP_ERROR]) + message.encode("utf-8", errors="replace")


def oracle_worker(connection, ready_connection, config):
    started = time.time()
    stage_handle = open_stage_diagnostics(config["stage_log"])
    stage_progress(stage_handle, "oracle-start", started)
    report = {
        **config["run_binding"],
        "schema": "p050-rpc-oracle-v1",
        "status": "initialising",
        "start_method": "spawn",
        "transport": "raw send_bytes/recv_bytes; no object deserialisation",
    }
    private_oracle = None
    transcript = hashlib.sha256()
    request_bytes = 0
    response_bytes = 0
    request_messages = 0
    response_messages = 0
    arithmetic_rows = []
    try:
        from lib import cifar10
        from lib.fmap import accumulator_range_report, quantise_resnet_fmap
        from lib.fmap_partial import PartialOracle, build_r3_rounds
        from lib.lta import noise_fns_bounded
        from lib.models import env_info
        from lib.resnet20 import load_resnet_cifar

        if config.get("integer_model_arrays"):
            private_net = load_network(
                config["integer_model_arrays"], config["integer_model_meta"])
            checkpoint_info = {
                "architecture": str(config["model_arch"]),
                "checkpoint_format": "exported-integer-simulator",
                "checkpoint_sha256": config["checkpoint_sha256"],
            }
            range_report = accumulator_range_report(private_net)
            qinfo = {
                "accumulator_bits_calibration": range_report[
                    "minimum_signed_bits"],
                "accumulator_absmax_calibration": range_report["global_absmax"],
            }
        else:
            model, checkpoint_info = load_resnet_cifar(
                config["checkpoint"], config["model_arch"],
                config["checkpoint_sha256"], config["num_classes"])
            data = cifar10.load(
                config["cifar"], expected_sha256=config["dataset_sha256"],
                dataset_id=config["dataset_id"])
            X, _ = data["test_batch"]
            default_mean, default_std = cifar10.normalisation(
                config["dataset_id"])
            mean = checkpoint_info.get("normalise_mean") or default_mean
            std = checkpoint_info.get("normalise_std") or default_std
            private_net, qinfo = quantise_resnet_fmap(
                model,
                config["w_bits"],
                config["w_bits"],
                X[:64],
                normalise=(mean, std),
            )
        private_net.model_name = str(config["model_arch"])
        rounds, _ = build_r3_rounds(private_net, 32)
        rng = np.random.default_rng([config["oracle_seed"], 1])
        noise_fn = noise_fns_bounded(rng)["Gaussian"]
        message_max = ((1 << int(config["probe_range_bits"])) - 1
                       if config["probe_range_bits"] else int(private_net.A))
        private_oracle = PartialOracle(
            rounds, private_net.A, noise_fn, rng, longdouble=True,
            message_max=message_max)
        if config["trace_arithmetic"]:
            original_eval_round = private_oracle.eval_round

            def traced_eval_round(round_index, true_maps):
                before_cache_hits = private_oracle.cache_hits
                output = original_eval_round(round_index, true_maps)
                maps = [np.asarray(item, dtype=np.int64) for item in true_maps]
                input_min = min(int(item.min()) for item in maps)
                input_max = max(int(item.max()) for item in maps)
                below = sum(int(np.sum(item < 0)) for item in maps)
                above = sum(
                    int(np.sum(item > private_net.A)) for item in maps)
                above_message = sum(
                    int(np.sum(item > private_oracle.message_max))
                    for item in maps)
                spec = private_oracle.rounds[round_index]
                arithmetic_rows.append({
                    "evaluation": int(private_oracle.n_round_evaluations + 1),
                    "session": int(private_oracle.n_sessions),
                    "round": int(round_index),
                    "round_name": str(spec.name),
                    "role": str(spec.role),
                    "cache_hit": bool(
                        private_oracle.cache_hits > before_cache_hits),
                    "input_maps": len(maps),
                    "input_entries": int(sum(item.size for item in maps)),
                    "input_min": input_min,
                    "input_max": input_max,
                    "input_below_zero": below,
                    "input_above_activation_max": above,
                    "input_above_message_max": above_message,
                    "output_entries": int(output.size),
                    "output_min": int(output.min()),
                    "output_max": int(output.max()),
                })
                return output

            private_oracle.eval_round = traced_eval_round
        manifest = public_manifest(private_net)
        manifest_hash = sha256_bytes(canonical_json(manifest))
        report.update({
            "status": "ready",
            "environment": env_info(),
            "private_model_sha256": model_digest(private_net),
            "public_manifest_sha256": manifest_hash,
            "checkpoint_loader": checkpoint_info,
            "quantisation": {
                "accumulator_bits_calibration": qinfo[
                    "accumulator_bits_calibration"],
                "accumulator_absmax_calibration": qinfo[
                    "accumulator_absmax_calibration"],
                "activation_max": int(private_net.A),
                "message_max": int(private_oracle.message_max),
            },
        })
        stage_progress(stage_handle, "oracle-ready", started)
        ready_connection.send_bytes(canonical_json({
            "status": "ready",
            "manifest": manifest,
            "public_manifest_sha256": manifest_hash,
        }))
        ready_connection.close()

        active_session = None
        while True:
            try:
                payload = connection.recv_bytes()
            except EOFError:
                report["status"] = "client_eof"
                break
            op = payload[0] if payload else -1
            tracked = op in (OP_NEW_SESSION, OP_ROUND)
            if tracked:
                transcript_update(transcript, b"Q", payload)
                request_bytes += len(payload)
                request_messages += 1
            try:
                if op == OP_NEW_SESSION:
                    active_session = private_oracle.session()
                    response = bytes([RESP_NONE])
                elif op == OP_ROUND:
                    if active_session is None:
                        raise RuntimeError("round requested before session")
                    read, vectors = decode_round(payload)
                    answer = active_session.round(vectors, read=read)
                    response = (bytes([RESP_NONE]) if answer is None
                                else encode_array(answer))
                elif op == OP_STATS:
                    response = encode_json_response({
                        "n_sessions": int(private_oracle.n_sessions),
                        "n_round_evaluations": int(
                            private_oracle.n_round_evaluations),
                        "n_replies_read": int(private_oracle.n_replies_read),
                        "cache_hits": int(private_oracle.cache_hits),
                        "rounding_exact": bool(private_oracle.rounding_exact),
                        "n_rounding_failures": int(
                            private_oracle.n_rounding_failures),
                        "inadmissible_entries": int(
                            private_oracle.inadmissible_entries),
                    })
                elif op == OP_CLOSE:
                    close_stats = {
                        "status": "closed",
                        "transcript_sha256": transcript.hexdigest(),
                        "request_bytes": int(request_bytes),
                        "response_bytes": int(response_bytes),
                        "request_messages": int(request_messages),
                        "response_messages": int(response_messages),
                    }
                    response = encode_json_response(close_stats)
                    connection.send_bytes(response)
                    report["status"] = "closed"
                    break
                else:
                    raise ValueError("unknown opcode %r" % op)
            except Exception as exc:
                response = encode_error(exc)
            if tracked:
                transcript_update(transcript, b"R", response)
                response_bytes += len(response)
                response_messages += 1
            connection.send_bytes(response)
    except Exception as exc:
        report.update({
            "status": "error",
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
        try:
            ready_connection.send_bytes(canonical_json({
                "status": "error", "error": report["error"]}))
        except Exception:
            pass
    finally:
        if private_oracle is not None:
            report["oracle_counters"] = {
                "n_sessions": int(private_oracle.n_sessions),
                "n_round_evaluations": int(
                    private_oracle.n_round_evaluations),
                "n_replies_read": int(private_oracle.n_replies_read),
                "cache_hits": int(private_oracle.cache_hits),
                "rounding_failures": int(private_oracle.n_rounding_failures),
                "inadmissible_entries": int(private_oracle.inadmissible_entries),
            }
        report.update({
            "transcript_sha256": transcript.hexdigest(),
            "request_bytes": int(request_bytes),
            "response_bytes": int(response_bytes),
            "request_messages": int(request_messages),
            "response_messages": int(response_messages),
            "wall_time_sec": round(time.time() - started, 3),
        })
        if config["trace_arithmetic"]:
            try:
                file_digest, content_digest = write_canonical_gzip_ndjson(
                    config["arithmetic_trace"], arithmetic_rows)
                report["arithmetic"] = arithmetic_summary(arithmetic_rows)
                report["arithmetic_trace_sha256"] = file_digest
                report["arithmetic_trace_file_sha256"] = file_digest
                report["arithmetic_trace_content_sha256"] = content_digest
                report["arithmetic_trace_canonical_encoding"] = (
                    "UTF-8 canonical NDJSON; gzip filename empty; mtime=0")
            except Exception as exc:
                report["arithmetic_trace_error"] = "%s: %s" % (
                    type(exc).__name__, exc)
        try:
            with open(config["oracle_report"], "w", encoding="utf-8") as handle:
                json.dump(jsonable(report), handle, indent=2, sort_keys=True)
                handle.write("\n")
        finally:
            try:
                connection.close()
            except Exception:
                pass
            stage_progress(stage_handle, "oracle-stop", started,
                           status=report.get("status"))
            close_stage_diagnostics(stage_handle)


class RpcSession(object):
    def __init__(self, oracle):
        self.oracle = oracle
        self.r = 0

    def round(self, vectors, read=True):
        payload = encode_round(vectors, read)
        response = self.oracle._exchange(payload, tracked=True)
        self.oracle.n_round_evaluations += 1
        self.r += 1
        if not read:
            if response != bytes([RESP_NONE]):
                raise RuntimeError("expected an empty unread-round response")
            return None
        self.oracle.n_replies_read += 1
        return decode_array(response)


class RpcOracleView(object):
    """PartialOracle-compatible public proxy backed by the raw byte channel."""

    def __init__(self, connection, rounds, A):
        self.connection = connection
        self.rounds = rounds
        self.A = int(A)
        self.R = len(rounds)
        self.n_sessions = 0
        self.n_round_evaluations = 0
        self.n_replies_read = 0
        self.transcript = hashlib.sha256()
        self.closed = False

    def _exchange(self, payload, tracked=False):
        if tracked:
            transcript_update(self.transcript, b"Q", payload)
        self.connection.send_bytes(payload)
        response = self.connection.recv_bytes()
        if tracked:
            transcript_update(self.transcript, b"R", response)
        if response and response[0] == RESP_ERROR:
            raise RuntimeError(response[1:].decode("utf-8", errors="replace"))
        return response

    def _stats(self):
        return decode_json_response(
            self._exchange(bytes([OP_STATS]), tracked=False))

    def session(self):
        response = self._exchange(bytes([OP_NEW_SESSION]), tracked=True)
        if response != bytes([RESP_NONE]):
            raise RuntimeError("invalid new-session acknowledgement")
        self.n_sessions += 1
        return RpcSession(self)

    @property
    def cache_hits(self):
        return int(self._stats()["cache_hits"])

    @property
    def rounding_exact(self):
        return bool(self._stats()["rounding_exact"])

    @property
    def n_rounding_failures(self):
        return int(self._stats()["n_rounding_failures"])

    @property
    def inadmissible_entries(self):
        return int(self._stats()["inadmissible_entries"])

    def close(self):
        if self.closed:
            return {}
        server = decode_json_response(
            self._exchange(bytes([OP_CLOSE]), tracked=False))
        self.closed = True
        server["attacker_transcript_sha256"] = self.transcript.hexdigest()
        server["transcript_hash_match"] = bool(
            server["transcript_sha256"] == self.transcript.hexdigest())
        self.connection.close()
        return server


def install_data_guard(forbidden_roots):
    if isinstance(forbidden_roots, (str, bytes, os.PathLike)):
        forbidden_roots = [forbidden_roots]
    roots = [os.path.realpath(root) for root in forbidden_roots if root]
    state = {"forbidden_open_attempts": 0, "sample": []}

    def audit(event, args):
        if event != "open" or not args:
            return
        candidate = args[0]
        if not isinstance(candidate, (str, bytes, os.PathLike)):
            return
        try:
            path = os.path.realpath(os.fsdecode(candidate))
            inside = any(
                os.path.commonpath([root, path]) == root for root in roots)
        except Exception:
            return
        if inside:
            state["forbidden_open_attempts"] += 1
            if len(state["sample"]) < 5:
                state["sample"].append(path)
            raise PermissionError("attacker process cannot open data path")

    sys.addaudithook(audit)
    return state


def attacker_worker(connection, manifest, config):
    started = time.time()
    stage_handle = open_stage_diagnostics(config["stage_log"])
    stage_progress(stage_handle, "attacker-start", started)
    report = {
        **config["run_binding"],
        "schema": "p050-rpc-attacker-v1",
        "status": "initialising",
        "pid": os.getpid(),
        "start_method": "spawn",
    }
    proxy = None
    original_oracle = None
    try:
        from lib import fmap_partial as fp
        from lib.lta_run import summarize_recovery_records
        from lib.models import env_info

        view_audit = audit_attacker_view(config, globals())

        public_net = zero_network_from_manifest(manifest)
        public_rounds, _ = fp.build_r3_rounds(public_net, 32)
        if secret_nonzero_count(public_net) != 0:
            raise AssertionError("public network contains a nonzero secret entry")
        if sha256_bytes(canonical_json(manifest)) != config[
                "public_manifest_sha256"]:
            raise AssertionError("public manifest hash mismatch")

        guard = install_data_guard(config["forbidden_roots"])
        original_oracle = fp.PartialOracle
        holder = {}

        def progress(stage, **fields):
            stage_progress(stage_handle, stage, started, **fields)

        def rpc_factory(rounds, A, noise_fn, rng, longdouble=True,
                        message_max=None):
            del noise_fn, rng, longdouble
            if int(A) != int(manifest["A"]):
                raise AssertionError("public activation alphabet changed")
            view = RpcOracleView(connection, rounds, A)
            view.message_max = int(A if message_max is None else message_max)
            holder["proxy"] = view
            return view

        fp.PartialOracle = rpc_factory
        try:
            records, extracted, attack_summary = fp.extract_chain_partial(
                public_net,
                T=config["T"],
                seed=config["attack_seed"],
                log=lambda *args: None,
                deadline=time.time() + config["budget"],
                diagnostics=config["diagnostics"],
                repair_attempts=3,
                max_records=config.get("max_records", 0),
                probe_range_bits=config.get("probe_range_bits", 0),
                weight_bits=config.get("weight_bits", 8),
                progress=progress,
            )
        finally:
            fp.PartialOracle = original_oracle

        proxy = holder.get("proxy")
        if extracted is None:
            # Preserve the public-transcript-side evidence that led to a
            # fail-closed stop.  Without it, an unsuccessful run reports only a
            # layer count and forces another multi-minute execution merely to
            # identify the first uncertified record.  These records contain no
            # checkpoint bytes or oracle-side arrays: the attacker was built
            # from the zero-valued public manifest above.
            partial_certificate = summarize_recovery_records(records)
            report.update({
                "status": "partial",
                "environment": env_info(),
                "public_manifest_sha256": config["public_manifest_sha256"],
                "public_secret_nonzero_entries": secret_nonzero_count(public_net),
                "forbidden_open_attempts": int(guard["forbidden_open_attempts"]),
                "forbidden_open_sample": guard["sample"],
                "attacker_view_audit": view_audit,
                "records_total": len(records),
                "client_certified_records": partial_certificate[
                    "records_certified"],
                "lta_certificate_summary": partial_certificate,
                "diagnostics": bool(config["diagnostics"]),
                "attack_summary": jsonable(attack_summary),
                "records": jsonable(records),
            })
            smoke_success = bool(
                config.get("smoke_mode")
                and config.get("max_records", 0) > 0
                and len(records) == int(config["max_records"])
                and partial_certificate["success"]
                and guard["forbidden_open_attempts"] == 0
                and attack_summary["inadmissible_query_entries"] == 0
                and attack_summary["oracle_rounding_failures"] == 0
                and attack_summary["isolation_failures"] == 0
                and attack_summary["probe_multiset_failures"] == 0
                and attack_summary["missing_coordinate_events"] == 0)
            if smoke_success:
                server_close = proxy.close()
                report.update({
                    "status": "smoke_complete",
                    "success": bool(server_close.get("transcript_hash_match")),
                    "server_close": server_close,
                })
                raise SystemExit(0 if report["success"] else 1)
            raise RuntimeError(
                "attack did not produce a recovered network: records=%d/%d, "
                "stopped_reason=%r"
                % (len(records), attack_summary.get("layers_total", 0),
                   attack_summary.get("stopped_reason"))
            )
        save_network(extracted, config["recovered_arrays"],
                     config["recovered_meta"])
        recovered_model_sha256 = model_digest(extracted)
        certificate = summarize_recovery_records(records)
        server_close = proxy.close()
        report.update({
            "status": "complete",
            "environment": env_info(),
            "public_manifest_sha256": config["public_manifest_sha256"],
            "public_secret_nonzero_entries": secret_nonzero_count(public_net),
            "forbidden_open_attempts": int(guard["forbidden_open_attempts"]),
            "forbidden_open_sample": guard["sample"],
            "attacker_view_audit": view_audit,
            "records_total": len(records),
            "client_certified_records": certificate["records_certified"],
            "lta_certificate_summary": certificate,
            "diagnostics": bool(config["diagnostics"]),
            "attack_summary": jsonable(attack_summary),
            "records": jsonable(records),
            "recovered_model_sha256": recovered_model_sha256,
            "recovered_arrays_sha256": sha256_file(config["recovered_arrays"]),
            "recovered_meta_sha256": sha256_file(config["recovered_meta"]),
            "server_close": server_close,
        })
        expected_records = 2 + 3 * len(public_net.blocks)
        success = bool(
            len(records) == expected_records
            and certificate["success"]
            and certificate["records_certified"] == expected_records
            and secret_nonzero_count(public_net) == 0
            and guard["forbidden_open_attempts"] == 0
            and attack_summary["inadmissible_query_entries"] == 0
            and attack_summary["oracle_rounding_failures"] == 0
            and attack_summary["isolation_failures"] == 0
            and attack_summary["probe_multiset_failures"] == 0
            and attack_summary["missing_coordinate_events"] == 0
            and server_close.get("transcript_hash_match")
        )
        report["success"] = success
    except Exception as exc:
        report.update({
            "status": "error",
            "success": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
        if original_oracle is not None:
            try:
                from lib import fmap_partial as fp
                fp.PartialOracle = original_oracle
            except Exception:
                pass
        if proxy is not None:
            try:
                report["server_close"] = proxy.close()
            except Exception:
                pass
    finally:
        report["wall_time_sec"] = round(time.time() - started, 3)
        with open(config["attacker_report"], "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle, indent=2, sort_keys=True)
            handle.write("\n")
        try:
            connection.close()
        except Exception:
            pass
        stage_progress(stage_handle, "attacker-stop", started,
                       status=report.get("status"))
        close_stage_diagnostics(stage_handle)
    raise SystemExit(0 if report.get("success") else 1)


def evaluator_worker(config):
    started = time.time()
    stage_handle = open_stage_diagnostics(config["stage_log"])
    stage_progress(stage_handle, "evaluator-start", started)
    report = {
        **config["run_binding"],
        "schema": "p050-rpc-evaluator-v1",
        "status": "initialising",
        "pid": os.getpid(),
        "start_method": "spawn",
    }
    try:
        from lib import cifar10
        from lib.fmap import (accumulator_range_report, forward_fmap_batched,
                              forward_fmap_parallel, quantise_resnet_fmap)
        from lib.models import env_info
        from lib.resnet20 import load_resnet_cifar

        data = cifar10.load(
            config["cifar"], expected_sha256=config["dataset_sha256"],
            dataset_id=config["dataset_id"])
        X, labels = data["test_batch"]
        if config.get("integer_model_arrays"):
            private_net = load_network(
                config["integer_model_arrays"], config["integer_model_meta"])
            checkpoint_info = {
                "architecture": str(config["model_arch"]),
                "checkpoint_format": "exported-integer-simulator",
                "checkpoint_sha256": config["checkpoint_sha256"],
            }
            range_report = accumulator_range_report(private_net)
            qinfo = {
                "accumulator_bits_calibration": range_report[
                    "minimum_signed_bits"],
                "accumulator_absmax_calibration": range_report["global_absmax"],
            }
        else:
            model, checkpoint_info = load_resnet_cifar(
                config["checkpoint"], config["model_arch"],
                config["checkpoint_sha256"], config["num_classes"])
            default_mean, default_std = cifar10.normalisation(
                config["dataset_id"])
            mean = checkpoint_info.get("normalise_mean") or default_mean
            std = checkpoint_info.get("normalise_std") or default_std
            private_net, qinfo = quantise_resnet_fmap(
                model,
                config["w_bits"],
                config["w_bits"],
                X[:64],
                normalise=(mean, std),
            )
        private_net.model_name = str(config["model_arch"])
        recovered = load_network(
            config["recovered_arrays"], config["recovered_meta"])
        evaluated = X[:config["n_test"]]
        truth = forward_fmap_parallel(private_net, evaluated, workers=4)
        candidate = forward_fmap_parallel(recovered, evaluated, workers=4)
        crosscheck_n = min(4, int(config["n_test"]))
        batched_truth = forward_fmap_batched(
            private_net, evaluated[:crosscheck_n])
        batched_candidate = forward_fmap_batched(
            recovered, evaluated[:crosscheck_n])
        parallel_batched_exact = bool(
            np.array_equal(truth[:crosscheck_n], batched_truth)
            and np.array_equal(candidate[:crosscheck_n], batched_candidate))
        equal = np.all(truth == candidate, axis=1)
        calibration_count = min(64, int(config["n_test"]))
        post_truth = truth[calibration_count:]
        post_candidate = candidate[calibration_count:]
        post_labels = labels[calibration_count:config["n_test"]]
        post_equal = np.all(post_truth == post_candidate, axis=1)
        report.update({
            "status": "complete",
            "environment": env_info(),
            "checkpoint_loader": checkpoint_info,
            "n_images": int(config["n_test"]),
            "identical_logit_vectors": int(np.sum(equal)),
            "identical_logit_fraction": float(np.mean(equal)),
            "identical_argmax_fraction": float(np.mean(
                truth.argmax(1) == candidate.argmax(1))),
            "max_abs_logit_difference": int(
                np.abs(truth - candidate).max()),
            "accuracy_private": 100.0 * float(np.mean(
                truth.argmax(1) == labels[:config["n_test"]])),
            "accuracy_recovered": 100.0 * float(np.mean(
                candidate.argmax(1) == labels[:config["n_test"]])),
            "accuracy_scope": (
                "descriptive score on all n_images; the first 64 images were "
                "also used only to calibrate the public integer range"),
            "calibration_images": int(calibration_count),
            "accuracy_images_overlapping_calibration": int(calibration_count),
            "post_calibration_images": int(post_truth.shape[0]),
            "post_calibration_identical_logit_vectors": int(
                np.sum(post_equal)),
            "post_calibration_identical_logit_fraction": float(
                np.mean(post_equal)) if post_equal.size else None,
            "post_calibration_accuracy_private": (
                100.0 * float(np.mean(
                    post_truth.argmax(1) == post_labels))
                if post_truth.shape[0] else None),
            "post_calibration_accuracy_recovered": (
                100.0 * float(np.mean(
                    post_candidate.argmax(1) == post_labels))
                if post_candidate.shape[0] else None),
            "forward_implementation": "exact-integer threaded reference v1",
            "forward_workers": 4,
            "batched_crosscheck_images": int(crosscheck_n),
            "parallel_batched_exact": parallel_batched_exact,
            "private_model_sha256": model_digest(private_net),
            "recovered_model_sha256": model_digest(recovered),
            "quantisation": {
                "accumulator_bits_calibration": qinfo[
                    "accumulator_bits_calibration"],
                "accumulator_absmax_calibration": qinfo[
                    "accumulator_absmax_calibration"],
            },
        })
        report["success"] = bool(
            report["identical_logit_vectors"] == config["n_test"]
            and report["post_calibration_identical_logit_vectors"]
                == report["post_calibration_images"]
            and report["max_abs_logit_difference"] == 0
            and report["parallel_batched_exact"]
        )
    except Exception as exc:
        report.update({
            "status": "error",
            "success": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
    finally:
        report["wall_time_sec"] = round(time.time() - started, 3)
        with open(config["evaluator_report"], "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle, indent=2, sort_keys=True)
            handle.write("\n")
        stage_progress(stage_handle, "evaluator-stop", started,
                       status=report.get("status"))
        close_stage_diagnostics(stage_handle)
    raise SystemExit(0 if report.get("success") else 1)


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    started = time.time()
    os.makedirs(OUT_DIR, exist_ok=False)
    legacy_seed = os.environ.get("TDSC_RPC_SEED")
    attack_seed = int(os.environ.get(
        "TDSC_RPC_ATTACK_SEED", legacy_seed or "20260923"))
    oracle_seed = int(os.environ.get(
        "TDSC_RPC_ORACLE_SEED", legacy_seed or "20260924"))
    expected_model_sha256 = os.environ.get(
        "TDSC_RPC_EXPECT_MODEL_SHA256", "")
    run_binding = run_binding_from_environment()
    dataset_id = os.environ.get("TDSC_DATASET_ID", "").lower()
    if dataset_id not in ("cifar10", "cifar100"):
        raise ValueError("TDSC_DATASET_ID must be cifar10 or cifar100")
    num_classes = int(os.environ.get("TDSC_NUM_CLASSES", "0"))
    expected_classes = 10 if dataset_id == "cifar10" else 100
    if num_classes != expected_classes:
        raise ValueError(
            "%s requires %d classes, got %d" %
            (dataset_id, expected_classes, num_classes))
    checkpoint = os.path.abspath(os.environ["TDSC_MODEL_CHECKPOINT"])
    checkpoint_sha256 = os.environ["TDSC_MODEL_CHECKPOINT_SHA256"].lower()
    if checkpoint_sha256 != run_binding["checkpoint_sha256"]:
        raise ValueError("checkpoint digest differs from run binding")
    cifar = os.path.abspath(os.environ["TDSC_DATASET_ARCHIVE"])
    dataset_sha256 = os.environ["TDSC_DATASET_SHA256"].lower()
    paths = {
        "oracle_report": os.path.join(OUT_DIR, "oracle.json"),
        "attacker_report": os.path.join(OUT_DIR, "attacker.json"),
        "evaluator_report": os.path.join(OUT_DIR, "evaluator.json"),
        "recovered_arrays": os.path.join(OUT_DIR, "recovered.npz"),
        "recovered_meta": os.path.join(OUT_DIR, "recovered.json"),
        "arithmetic_trace": os.path.join(OUT_DIR, "arithmetic.ndjson.gz"),
        "oracle_stage_log": os.path.join(OUT_DIR, "oracle-stage.log"),
        "attacker_stage_log": os.path.join(OUT_DIR, "attacker-stage.log"),
        "evaluator_stage_log": os.path.join(OUT_DIR, "evaluator-stage.log"),
        "result": os.path.join(OUT_DIR, "result.json"),
    }
    integer_arrays = (os.path.join(INTEGER_MODEL_DIR, "integer_model.npz")
                      if INTEGER_MODEL_DIR else "")
    integer_meta = (os.path.join(INTEGER_MODEL_DIR, "integer_model.json")
                    if INTEGER_MODEL_DIR else "")
    if INTEGER_MODEL_DIR and not (
            os.path.isfile(integer_arrays) and os.path.isfile(integer_meta)):
        raise ValueError("integer model export is incomplete: %s" % INTEGER_MODEL_DIR)
    integer_digests = None
    if INTEGER_MODEL_DIR:
        arrays_digest = verify_file_sha256(
            integer_arrays, os.environ.get(
                "TDSC_INTEGER_MODEL_ARRAYS_SHA256", ""),
            "integer_model.npz")
        meta_digest = verify_file_sha256(
            integer_meta, os.environ.get(
                "TDSC_INTEGER_MODEL_META_SHA256", ""),
            "integer_model.json")
        integer_digests = {
            "arrays_sha256": arrays_digest,
            "meta_sha256": meta_digest,
        }
    oracle_config = {
        "run_binding": run_binding,
        "checkpoint": checkpoint,
        "model_arch": MODEL_ARCH,
        "num_classes": num_classes,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "integer_model_arrays": integer_arrays,
        "integer_model_meta": integer_meta,
        "checkpoint_sha256": checkpoint_sha256,
        "cifar": cifar,
        "oracle_seed": oracle_seed,
        "w_bits": W_BITS,
        "probe_range_bits": PROBE_RANGE_BITS,
        "trace_arithmetic": TRACE_ARITHMETIC,
        "stage_log": paths["oracle_stage_log"],
        "oracle_report": paths["oracle_report"],
        "arithmetic_trace": paths["arithmetic_trace"],
    }
    attacker_config = {
        "run_binding": run_binding,
        "attack_seed": attack_seed,
        "budget": BUDGET,
        "T": T_STEPS,
        "forbidden_roots": forbidden_attacker_roots(
            DATA, checkpoint, cifar, INTEGER_MODEL_DIR, paths),
        "diagnostics": DIAGNOSTICS,
        "max_records": MAX_RECORDS,
        "smoke_mode": SMOKE_MODE,
        "probe_range_bits": PROBE_RANGE_BITS,
        "weight_bits": W_BITS,
        "stage_log": paths["attacker_stage_log"],
        "attacker_report": paths["attacker_report"],
        "recovered_arrays": paths["recovered_arrays"],
        "recovered_meta": paths["recovered_meta"],
    }
    evaluator_config = {
        "run_binding": run_binding,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "model_arch": MODEL_ARCH,
        "num_classes": num_classes,
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "integer_model_arrays": integer_arrays,
        "integer_model_meta": integer_meta,
        "cifar": cifar,
        "w_bits": W_BITS,
        "n_test": N_TEST,
        "stage_log": paths["evaluator_stage_log"],
        "recovered_arrays": paths["recovered_arrays"],
        "recovered_meta": paths["recovered_meta"],
        "evaluator_report": paths["evaluator_report"],
    }
    ctx = mp.get_context("spawn")
    rpc_attacker, rpc_oracle = ctx.Pipe(duplex=True)
    ready_parent, ready_oracle = ctx.Pipe(duplex=True)
    oracle = ctx.Process(
        name="p050-oracle",
        target=oracle_worker,
        args=(rpc_oracle, ready_oracle, oracle_config),
    )
    oracle.start()
    rpc_oracle.close()
    ready_oracle.close()

    if not ready_parent.poll(600):
        terminate_child(oracle)
        raise RuntimeError("oracle did not publish a public manifest")
    ready = json.loads(ready_parent.recv_bytes().decode("utf-8"))
    ready_parent.close()
    if ready.get("status") != "ready":
        raise RuntimeError("oracle setup failed: %s" % ready.get("error"))
    attacker_config["public_manifest_sha256"] = ready[
        "public_manifest_sha256"]

    attacker = ctx.Process(
        name="p050-attacker",
        target=attacker_worker,
        args=(rpc_attacker, ready["manifest"], attacker_config),
    )
    saved_private_environment = remove_private_environment_for_spawn()
    try:
        attacker.start()
    finally:
        restore_private_environment(saved_private_environment)
    rpc_attacker.close()
    wait_for_child(
        attacker, BUDGET + 600, "attacker", companions=(oracle,))
    wait_for_child(
        oracle, 120, "oracle", companions=(attacker,))

    evaluator_exit = None
    if (not SKIP_EVALUATOR
            and attacker.exitcode == 0 and oracle.exitcode == 0):
        evaluator = ctx.Process(
            name="p050-evaluator", target=evaluator_worker,
            args=(evaluator_config,))
        evaluator.start()
        wait_for_child(
            evaluator, EVAL_TIMEOUT, "evaluator",
            companions=(attacker, oracle))
        evaluator_exit = evaluator.exitcode

    attacker_report = (read_json(paths["attacker_report"])
                       if os.path.exists(paths["attacker_report"]) else {})
    oracle_report = (read_json(paths["oracle_report"])
                     if os.path.exists(paths["oracle_report"]) else {})
    evaluator_report = (read_json(paths["evaluator_report"])
                        if os.path.exists(paths["evaluator_report"]) else {})
    evaluator_success = bool(
        SKIP_EVALUATOR
        or (evaluator_exit == 0 and evaluator_report.get("success")))
    arithmetic = oracle_report.get("arithmetic", {})
    width_success = bool(
        not ACCUMULATOR_BITS
        or (
            arithmetic.get("minimum_signed_bits", ACCUMULATOR_BITS + 1)
                <= ACCUMULATOR_BITS
            and arithmetic.get("candidate_signed_widths", {}).get(
                str(ACCUMULATOR_BITS), {}).get("overflow_evaluations") == 0
        )
    )
    arithmetic_success = bool(
        not TRACE_ARITHMETIC
        or (
            oracle_report.get("arithmetic_trace_sha256")
            and not oracle_report.get("arithmetic_trace_error")
            and arithmetic.get("trace_rows")
                == oracle_report.get("oracle_counters", {}).get(
                    "n_round_evaluations")
            and arithmetic.get("input_below_zero") == 0
            and arithmetic.get("input_above_message_max") == 0
            and width_success
        )
    )
    post_attack_expected_digest_match = bool(
        not expected_model_sha256
        or attacker_report.get("recovered_model_sha256")
            == expected_model_sha256
    )
    success = bool(
        attacker.exitcode == 0
        and oracle.exitcode == 0
        and attacker_report.get("success")
        and oracle_report.get("status") == "closed"
        and evaluator_success
        and arithmetic_success
        and post_attack_expected_digest_match
        and (SKIP_EVALUATOR
             or attacker_report.get("recovered_model_sha256")
                == evaluator_report.get("recovered_model_sha256"))
        and (SKIP_EVALUATOR
             or oracle_report.get("private_model_sha256")
                == evaluator_report.get("private_model_sha256"))
    )
    result = {
        **run_binding,
        "schema": "p050-tdsc-rpc-isolated-regression-v2",
        "run_name": RUN_NAME,
        "success": success,
        "start_method": "spawn",
        "parent_loaded_private_model": False,
        "diagnostics": DIAGNOSTICS,
        "evaluation_skipped": SKIP_EVALUATOR,
        "arithmetic_trace_enabled": TRACE_ARITHMETIC,
        "arithmetic_trace_success": arithmetic_success,
        "accumulator_bits": ACCUMULATOR_BITS or None,
        "width_success": width_success,
        "probe_range_bits": PROBE_RANGE_BITS or None,
        "extractor_change": bool(PROBE_RANGE_BITS),
        "expected_model_sha256": expected_model_sha256 or None,
        "post_attack_expected_digest_match": post_attack_expected_digest_match,
        "checkpoint_name": os.path.basename(checkpoint),
        "checkpoint_path": checkpoint,
        "dataset_archive": cifar,
        "dataset_sha256": dataset_sha256,
        "num_classes": num_classes,
        "integer_model_digests": integer_digests,
        "truth_digest_comparison_stage": "parent after attacker exit",
        "truth_digest_disclosed_to_attacker": False,
        "transport": (
            "raw length-prefixed little-endian int64 arrays over "
            "Connection.send_bytes/recv_bytes; no recv/pickle"
        ),
        "attack_seed": attack_seed,
        "oracle_seed": oracle_seed,
        "seed_disclosed_to_attacker": False,
        "model_arch": MODEL_ARCH,
        "integer_model_dir": INTEGER_MODEL_DIR or None,
        "max_records": MAX_RECORDS,
        "smoke_mode": SMOKE_MODE,
        "w_bits": W_BITS,
        "T": T_STEPS,
        "budget_sec": BUDGET,
        "n_test": N_TEST,
        "process_exit_codes": {
            "oracle": oracle.exitcode,
            "attacker": attacker.exitcode,
            "evaluator": evaluator_exit,
        },
        "public_manifest_sha256": ready["public_manifest_sha256"],
        "source_sha256": sha256_file(os.path.abspath(__file__)),
        "oracle": oracle_report,
        "attacker": attacker_report,
        "evaluator": evaluator_report,
        "wall_time_sec": round(time.time() - started, 3),
    }
    with open(paths["result"], "w", encoding="utf-8") as handle:
        json.dump(jsonable(result), handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "output": paths["result"],
        "success": success,
        "process_exit_codes": result["process_exit_codes"],
        "client_certified_records": attacker_report.get(
            "client_certified_records"),
        "sessions_total": attacker_report.get(
            "attack_summary", {}).get("sessions_total"),
        "identical_logit_fraction": evaluator_report.get(
            "identical_logit_fraction"),
        "transcript_hash_match": attacker_report.get(
            "server_close", {}).get("transcript_hash_match"),
        "forbidden_open_attempts": attacker_report.get(
            "forbidden_open_attempts"),
        "evaluation_skipped": SKIP_EVALUATOR,
        "recovered_model_sha256": attacker_report.get(
            "recovered_model_sha256"),
        "minimum_signed_bits": oracle_report.get(
            "arithmetic", {}).get("minimum_signed_bits"),
    }, sort_keys=True), flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
