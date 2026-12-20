#!/usr/bin/env python3
"""Strict evaluator-only path for E2 clones that need no completion."""
import json
import multiprocessing as mp
import os
import time

from _bootstrap import RESULTS
from run_completion import evaluator_worker
from run_extraction import (
    run_binding_from_environment, sha256_file, verify_file_sha256)


def build_evaluator_config(
        architecture, source_dir, out_dir, n_test, dataset_id, num_classes,
        checkpoint, checkpoint_sha256, dataset_archive, dataset_sha256,
        run_binding, integer_model_dir="", w_bits=8):
    return {
        "run_binding": dict(run_binding),
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_sha256": str(checkpoint_sha256).lower(),
        "model_arch": architecture,
        "dataset_id": str(dataset_id).lower(),
        "dataset_sha256": str(dataset_sha256).lower(),
        "num_classes": int(num_classes),
        "integer_model_arrays": (
            os.path.join(integer_model_dir, "integer_model.npz")
            if integer_model_dir else ""),
        "integer_model_meta": (
            os.path.join(integer_model_dir, "integer_model.json")
            if integer_model_dir else ""),
        "cifar": os.path.abspath(dataset_archive),
        "w_bits": int(w_bits),
        "n_test": int(n_test),
        "stage_log": os.path.join(out_dir, "evaluator-stage.log"),
        "completed_arrays": os.path.join(source_dir, "recovered.npz"),
        "completed_meta": os.path.join(source_dir, "recovered.json"),
        "evaluator_report": os.path.join(out_dir, "evaluator.json"),
    }


def main():
    started = time.time()
    architecture = os.environ["TDSC_MODEL_ARCH"].lower()
    source_run = os.environ["TDSC_E2_SOURCE_RUN"]
    run_name = os.environ["TDSC_E2_EVAL_RUN"]
    timeout = float(os.environ.get("TDSC_E2_EVAL_TIMEOUT", "7200"))
    n_test = int(os.environ.get("TDSC_E2_NTEST", "10000"))
    integer_model_dir = os.environ.get("TDSC_INTEGER_MODEL_DIR", "")
    w_bits = int(os.environ.get("TDSC_E2_WBITS", "8"))
    run_binding = run_binding_from_environment()
    dataset_id = os.environ["TDSC_DATASET_ID"].lower()
    num_classes = int(os.environ["TDSC_NUM_CLASSES"])
    checkpoint = os.environ["TDSC_MODEL_CHECKPOINT"]
    checkpoint_sha256 = os.environ["TDSC_MODEL_CHECKPOINT_SHA256"]
    dataset_archive = os.environ["TDSC_DATASET_ARCHIVE"]
    dataset_sha256 = os.environ["TDSC_DATASET_SHA256"]
    integer_digests = None
    if integer_model_dir:
        integer_digests = {
            "arrays_sha256": verify_file_sha256(
                os.path.join(integer_model_dir, "integer_model.npz"),
                os.environ.get("TDSC_INTEGER_MODEL_ARRAYS_SHA256", ""),
                "integer_model.npz"),
            "meta_sha256": verify_file_sha256(
                os.path.join(integer_model_dir, "integer_model.json"),
                os.environ.get("TDSC_INTEGER_MODEL_META_SHA256", ""),
                "integer_model.json"),
        }
    out_dir = os.path.join(RESULTS, "provenance", run_name)
    source_dir = os.path.join(RESULTS, "provenance", source_run)
    os.makedirs(out_dir, exist_ok=False)
    evaluator_path = os.path.join(out_dir, "evaluator.json")
    source_result = os.path.join(source_dir, "result.json")
    with open(source_result, "r", encoding="utf-8") as handle:
        source = json.load(handle)
    config = build_evaluator_config(
        architecture, source_dir, out_dir, n_test,
        dataset_id=dataset_id, num_classes=num_classes,
        checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256,
        dataset_archive=dataset_archive, dataset_sha256=dataset_sha256,
        run_binding=run_binding, integer_model_dir=integer_model_dir,
        w_bits=w_bits)
    process = mp.get_context("spawn").Process(target=evaluator_worker, args=(config,))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join(30)
        status = "orchestration_timeout"
        success = False
        evaluator = {"status": status, "success": False}
    elif process.exitcode not in (0, 1):
        status = "evaluator_abnormal_exit"
        success = False
        evaluator = {"status": status, "success": False}
    elif os.path.exists(evaluator_path):
        try:
            with open(evaluator_path, "r", encoding="utf-8") as handle:
                evaluator = json.load(handle)
        except (OSError, ValueError) as error:
            evaluator = {
                "status": "evaluator_report_parse_failure",
                "success": False,
                "report_error": "%s: %s" % (type(error).__name__, error),
            }
        if process.exitcode != 0 and evaluator.get("success") is True:
            status = "evaluator_abnormal_exit"
            success = False
        else:
            status = ("complete" if evaluator.get("status") == "complete"
                      else "evaluator_failed")
            success = bool(evaluator.get("success"))
    else:
        status = "evaluator_failed_without_report"
        success = False
        evaluator = {"status": status, "success": False}
    result = {
        **run_binding,
        "schema": "p050-e2-evaluator-only-v1",
        "run_name": run_name,
        "source_run": source_run,
        "model_arch": architecture,
        "num_classes": num_classes,
        "checkpoint_path": os.path.abspath(checkpoint),
        "dataset_archive": os.path.abspath(dataset_archive),
        "dataset_sha256": dataset_sha256.lower(),
        "integer_model_digests": integer_digests,
        "status": status,
        "success": success,
        "evaluator_timeout_sec": timeout,
        "process_exit_code": process.exitcode,
        "evaluator_report_sha256": sha256_file(evaluator_path)
            if os.path.exists(evaluator_path) else None,
        "attacker": {
            **run_binding,
            "forbidden_open_attempts": (source.get("attacker") or {}).get(
                "forbidden_open_attempts"),
            "attacker_view_audit": (source.get("attacker") or {}).get(
                "attacker_view_audit"),
        },
        "evaluator": evaluator,
        "wall_time_sec": round(time.time() - started, 3),
    }
    result_path = os.path.join(out_dir, "result.json")
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "result": result_path, "status": status, "success": success
    }, sort_keys=True))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
