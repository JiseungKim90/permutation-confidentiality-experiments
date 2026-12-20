#!/usr/bin/env python3
"""Synthetic end-to-end regressions for the fixed E2 wrapper outcomes."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import run_e2_evaluator as evaluator_only
import run_e2_job as job
import verify_e2_run as verify
from lib.models import build_cifar_resnet


ARCH = "resnet32"
EXPECTED = job.EXPECTED_RECORDS[ARCH]
BINDING = {
    "run_id": "synthetic-run-id",
    "checkpoint_sha256": "a" * 64,
    "dataset_id": "cifar10",
    "configuration_hash": "b" * 64,
    "code_commit": "synthetic-head",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def extraction_result(success=True):
    return {
        **BINDING,
        "schema": "p050-rpc-extraction-v7",
        "model_arch": ARCH,
        "success": success,
        "attacker": {
            **BINDING,
            "client_certified_records": EXPECTED,
            "records_total": EXPECTED,
            "forbidden_open_attempts": 0,
            "attacker_view_audit": {
                "private_config_keys_present": [],
                "private_environment_keys_present": [],
                "private_imported_globals_present": [],
            },
        },
        "oracle": {**BINDING},
        "evaluator": {
            **BINDING,
            "identical_logit_vectors": job.EXPECTED_IMAGES,
            "n_images": job.EXPECTED_IMAGES,
        },
    }


def synthetic_omission_edges():
    common = {
        "source_layer": "conv1", "source_channel": 10,
        "owner": "block", "block_index": 0, "stride": 1,
        "source_shape": [16, 32, 32], "output_shape": [16, 32, 32],
        "shortcut_type": "identity", "pooling": None,
        "dependency_set": [],
    }
    return [
        {
            **common,
            "edge_id": "conv1:10->layer1.0.conv1:W1[90:99]",
            "consumer_edge": "layer1.0.conv1", "parameter": "W1",
            "column_start": 90, "column_stop": 99,
            "expected_coefficient_count": 144, "kernel": 3, "padding": 1,
        },
        {
            **common,
            "edge_id": "conv1:10->layer1.0.shortcut:S[10:11]",
            "consumer_edge": "layer1.0.shortcut", "parameter": "S",
            "column_start": 10, "column_stop": 11,
            "expected_coefficient_count": 16, "kernel": 1, "padding": 0,
        },
    ]


def structural_result(successful, identical=None, schema="p050-class-aware-completion-v3"):
    if identical is None:
        identical = job.EXPECTED_IMAGES
    return {
        **BINDING,
        "schema": schema,
        "model_arch": ARCH,
        "status": "complete",
        "success": successful == EXPECTED,
        "attacker": {
            **BINDING,
            "forbidden_open_attempts": 0,
            "attacker_view_audit": {
                "private_config_keys_present": [],
                "private_environment_keys_present": [],
            },
            "success": True,
            "completion_coverage": {
                "success": True,
                "uncovered_pairs": [],
            },
            "extraction_inventory_reconciliation": {
                "success": True,
                "missing_edges": [],
                "unexpected_edges": [],
                "duplicate_edges": [],
            },
            "deterministic_completion_closure": {
                "success": True,
                "missing_edges": [],
                "unexpected_edges": [],
                "duplicate_edges": [],
                "uncertified_edges": [],
            },
            "completed_clone_closure_audit": {"success": True},
        },
        "oracle": {**BINDING},
        "evaluator": {
            **BINDING,
            "status": "complete",
            "n_images": job.EXPECTED_IMAGES,
            "identical_logit_vectors": identical,
            "structural_certificate": {
                "parameter_records_checked": EXPECTED,
                "parameter_records_successful": successful,
            },
        },
    }


def launch_result(exit_code=0, wrapper_timeout=False, termination_signal=None,
                  timeout_sec=1):
    return {
        "exit_code": exit_code,
        "wrapper_timeout": wrapper_timeout,
        "termination_signal": termination_signal,
        "timeout_sec": timeout_sec,
    }


def wrapper_configuration_hash(root):
    root = Path(root)
    budgets = {
        "extraction": job.EXTRACTION_BUDGET_SEC,
        "extraction_evaluation": job.EVALUATOR_TIMEOUT_SEC,
        "completion_attacker_join": job.COMPLETION_TIMEOUT_DEFAULT_SEC,
        "completion_evaluator_join": job.COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC,
    }
    return job.hash_configuration({
        "architecture": ARCH,
        "dataset_id": "cifar10",
        "num_classes": 10,
        "checkpoint_path": str(root / "checkpoint.pt"),
        "checkpoint_sha256": "a" * 64,
        "dataset_archive": str(root / "cifar-10-python.tar.gz"),
        "dataset_sha256": "c" * 64,
        "integer_model_dir": None,
        "integer_model_arrays_sha256": None,
        "integer_model_meta_sha256": None,
        "w_bits": 8,
        "reply_bits": 0,
        "completion_controls": job.DEFAULT_COMPLETION_CONTROLS_8BIT,
        "aggregate_carriers": job.DEFAULT_AGGREGATE_CARRIERS_8BIT,
        "budgets_sec": budgets,
        "expected_records": EXPECTED,
        "expected_images": job.EXPECTED_IMAGES,
        "code_commit": "synthetic-head",
    })


class SyntheticRun:
    def __init__(self, root, route="completion", successful=EXPECTED,
                 identical=None, extraction_failure=None,
                 forced_stage_failure=None, empty_verifier=False):
        self.root = Path(root)
        self.route = route
        self.successful = successful
        self.identical = identical
        self.extraction_failure = extraction_failure
        self.forced_stage_failure = forced_stage_failure
        self.empty_verifier = empty_verifier
        self.child_environments = []

    def stage_result(self, stage, success, timeout_sec):
        if self.forced_stage_failure == stage:
            return launch_result(
                -15, wrapper_timeout=True, termination_signal=15,
                timeout_sec=timeout_sec)
        return launch_result(0 if success else 1, timeout_sec=timeout_sec)

    @staticmethod
    def bind(value, env):
        binding = {
            "run_id": env["TDSC_RUN_ID"],
            "checkpoint_sha256": env["TDSC_MODEL_CHECKPOINT_SHA256"],
            "dataset_id": env["TDSC_DATASET_ID"],
            "configuration_hash": env["TDSC_CONFIGURATION_HASH"],
            "code_commit": env["TDSC_CODE_COMMIT"],
        }
        value.update(binding)
        for name in ("attacker", "oracle", "evaluator"):
            if isinstance(value.get(name), dict):
                value[name].update(binding)
        return value

    def scan(self, repo):
        return {
            "utc": "2026-12-16T00:00:00Z",
            "available_memory_bytes": 120 * 1024 ** 3,
            "load_average": [3.5, 3.0, 2.5],
            "free_g": "synthetic",
            "top_cpu_with_current_processor": [],
            "git_head": "synthetic-head",
            "git_status_porcelain": [],
        }

    def launch(self, repo, command, env, stdout_path, stderr_path, timeout_sec):
        self.child_environments.append(job.receipt_environment(env))
        Path(stdout_path).write_text("synthetic\n", encoding="utf-8")
        if any(str(value).endswith("verify_e2_run.py") for value in command):
            structural = structural_result(self.successful, self.identical)
            outcome = ("b_strict_structural_full"
                       if structural["success"]
                       else "c_structural_partial_tied_classes")
            report = {"outcome_class": outcome,
                      "pass": outcome == "b_strict_structural_full"}
            if self.empty_verifier:
                Path(stdout_path).write_text("", encoding="utf-8")
            else:
                write_json(Path(stdout_path), report)
            Path(stderr_path).write_text("", encoding="utf-8")
            return self.stage_result(
                "verifier", report["pass"], timeout_sec)
        script = command[-1]
        if script.endswith("run_extraction.py"):
            if self.extraction_failure == "timebox":
                Path(stderr_path).write_text(
                    "attacker exceeded orchestration timeout\n", encoding="utf-8")
                return launch_result(1, timeout_sec=timeout_sec)
            if self.extraction_failure == "missing":
                Path(stderr_path).write_text(
                    "FileNotFoundError: missing checkpoint\n", encoding="utf-8")
                return launch_result(1, timeout_sec=timeout_sec)
            if self.extraction_failure == "signal":
                Path(stderr_path).write_text("terminated\n", encoding="utf-8")
                return launch_result(-15, termination_signal=15,
                                     timeout_sec=timeout_sec)
            Path(stderr_path).write_text("", encoding="utf-8")
            run = env["TDSC_RPC_RUN"]
            out = self.root / "repo/tdsc/results/provenance" / run
            result = self.bind(extraction_result(), env)
            if self.extraction_failure == "attacker":
                result["success"] = False
                result["attacker"]["error"] = (
                    "layer2.1.conv1 exceeded the time box")
            write_json(out / "result.json", result)
            attacker = extraction_result()["attacker"]
            dead = self.route == "completion"
            attacker["records"] = [{
                "layer": "conv1",
                "C_out": 16,
                "output_channels_dead": int(dead),
                "dead_output_channels": [10] if dead else [],
                "omission_metadata": synthetic_omission_edges() if dead else [],
            }]
            write_json(out / "attacker.json", attacker)
            return self.stage_result("extraction", True, timeout_sec)
        if script.endswith("run_e2_evaluator.py"):
            Path(stderr_path).write_text("", encoding="utf-8")
            run = env["TDSC_E2_EVAL_RUN"]
            out = self.root / "repo/tdsc/results/provenance" / run
            write_json(out / "result.json", self.bind(structural_result(
                self.successful, self.identical, "p050-e2-evaluator-only-v1"),
                env))
            return self.stage_result(
                "evaluator", self.successful == EXPECTED, timeout_sec)
        if script.endswith("run_completion.py"):
            Path(stderr_path).write_text("", encoding="utf-8")
            run = env["TDSC_CLASS_RUN"]
            out = self.root / "repo/tdsc/results/provenance" / run
            write_json(out / "result.json", self.bind(structural_result(
                self.successful, self.identical), env))
            return self.stage_result(
                "completion", self.successful == EXPECTED, timeout_sec)
        raise AssertionError(script)


class E2WrapperSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "repo/tdsc/results/provenance").mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def run_wrapper(self, synthetic, suffix="", scan=None, run_tag=""):
        argv = [
            "run_e2_job.py", ARCH, "--run-root", str(self.root),
            "--cores", "16-19", "--dataset", "cifar10",
            "--num-classes", "10",
            "--checkpoint", str(self.root / "checkpoint.pt"),
            "--checkpoint-sha256", "a" * 64,
            "--dataset-archive", str(self.root / "cifar-10-python.tar.gz"),
            "--dataset-sha256", "c" * 64,
        ]
        if run_tag:
            argv.extend(["--run-tag", run_tag])
        if suffix:
            argv.extend(["--run-suffix", suffix])
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(job, "scan", scan or synthetic.scan), \
                mock.patch.object(job, "launch", synthetic.launch), \
                mock.patch.object(job, "run_text", return_value="synthetic-head\n"), \
                mock.patch.dict(os.environ, {
                    "TDSC_UNEXPECTED": "must-not-propagate",
                    "TDSC_CLASS_ATTACK_TIMEOUT": "1800",
                    "TDSC_CLASS_EVAL_TIMEOUT": "1800",
                }, clear=False):
            code = job.main()
        suffix_parts = [value for value in (run_tag, suffix) if value]
        name = "phase1b-resnet32%s.json" % (
            "-" + "-".join(suffix_parts) if suffix_parts else "")
        receipt = json.loads((self.root / "receipts" / name).read_text())
        return code, receipt

    def test_frozen_inputs_are_explicit_and_support_100_classes(self):
        model = build_cifar_resnet(ARCH, num_classes=100)
        self.assertEqual(model.fc.out_features, 100)
        source_dir = self.root / "source"
        out_dir = self.root / "structural"
        config = evaluator_only.build_evaluator_config(
            ARCH, str(source_dir), str(out_dir), job.EXPECTED_IMAGES,
            dataset_id="cifar100", num_classes=100,
            checkpoint="/models/heldout.pt", checkpoint_sha256="a" * 64,
            dataset_archive="/data/cifar-100-python.tar.gz",
            dataset_sha256="c" * 64, run_binding=BINDING)
        self.assertEqual(config["dataset_id"], "cifar100")
        self.assertEqual(config["num_classes"], 100)
        self.assertEqual(config["checkpoint"], "/models/heldout.pt")
        self.assertEqual(config["checkpoint_sha256"], "a" * 64)

    def test_evaluator_only_config_covers_worker_inputs(self):
        source_dir = self.root / "source"
        out_dir = self.root / "structural"
        config = evaluator_only.build_evaluator_config(
            ARCH, str(source_dir), str(out_dir), job.EXPECTED_IMAGES,
            dataset_id="cifar10", num_classes=10,
            checkpoint="/models/development.pt", checkpoint_sha256="a" * 64,
            dataset_archive="/data/cifar-10-python.tar.gz",
            dataset_sha256="c" * 64, run_binding=BINDING)
        self.assertEqual(set(config), {
            "run_binding", "checkpoint", "checkpoint_sha256", "model_arch",
            "dataset_id", "dataset_sha256", "num_classes",
            "integer_model_arrays", "integer_model_meta", "cifar", "w_bits",
            "n_test", "stage_log", "completed_arrays", "completed_meta",
            "evaluator_report",
        })
        self.assertEqual(
            config["stage_log"], str(out_dir / "evaluator-stage.log"))
        self.assertEqual(
            config["evaluator_report"], str(out_dir / "evaluator.json"))
        self.assertEqual(
            config["completed_arrays"], str(source_dir / "recovered.npz"))
        self.assertEqual(
            config["completed_meta"], str(source_dir / "recovered.json"))
        integer_dir = self.root / "integer"
        low_bit = evaluator_only.build_evaluator_config(
            "resnet20", str(source_dir), str(out_dir), job.EXPECTED_IMAGES,
            dataset_id="cifar10", num_classes=10,
            checkpoint="/models/development.pt", checkpoint_sha256="a" * 64,
            dataset_archive="/data/cifar-10-python.tar.gz",
            dataset_sha256="c" * 64, run_binding=BINDING,
            integer_model_dir=str(integer_dir), w_bits=4)
        self.assertEqual(
            low_bit["integer_model_arrays"], str(integer_dir / "integer_model.npz"))
        self.assertEqual(
            low_bit["integer_model_meta"], str(integer_dir / "integer_model.json"))
        self.assertEqual(low_bit["w_bits"], 4)

    def test_environment_does_not_supply_budgets_and_hash_seed_is_pinned(self):
        clean, removed = job.sanitized_base_environment({
            "PATH": os.environ.get("PATH", ""),
            "TDSC_CLASS_ATTACK_TIMEOUT": "1",
            "TDSC_CLASS_EVAL_TIMEOUT": "2",
        }, str(self.root))
        self.assertEqual(clean["PYTHONHASHSEED"], "0")
        self.assertNotIn("TDSC_CLASS_ATTACK_TIMEOUT", clean)
        self.assertNotIn("TDSC_CLASS_EVAL_TIMEOUT", clean)
        self.assertEqual(removed, [
            "TDSC_CLASS_ATTACK_TIMEOUT", "TDSC_CLASS_EVAL_TIMEOUT"])
        self.assertGreaterEqual(job.COMPLETION_TIMEOUT_DEFAULT_SEC, 5400)

    def test_stage_scan_rejects_head_drift(self):
        scan = SyntheticRun(self.root).scan(str(self.root / "repo"))
        self.assertEqual(
            job.scan_failure(scan, expected_head="other-head"),
            "git head differs from receipt head")

    def test_dead_channel_discovery_scans_every_clone_record(self):
        attacker = self.root / "attacker.json"
        write_json(attacker, {"records": [
            {"layer": "conv1", "output_channels_dead": 0,
             "dead_output_channels": []},
            {"layer": "layer2.5.conv1", "output_channels_dead": 1,
             "dead_output_channels": [3]},
        ]})
        self.assertEqual(job.extraction_dead_channels(str(attacker)), [{
            "layer": "layer2.5.conv1", "channels": [3]}])

    def test_completion_classification_requires_closure_audit(self):
        result = structural_result(EXPECTED)
        result["attacker"]["completed_clone_closure_audit"]["success"] = False
        outcome, _successful, checks = job.classify_structural(
            result, ARCH, require_closure=True)
        self.assertEqual(outcome, "d_time_box_or_unresolved_failure")
        self.assertFalse(checks["completion_closure_audit"])

    def test_class_a_then_b_evaluator_only_with_high_recorded_load(self):
        synthetic = SyntheticRun(self.root, route="evaluator", successful=EXPECTED)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["stage_outcomes"], [
            "a_extraction_records_and_logits", "b_strict_structural_full"])
        self.assertFalse(receipt["infrastructure_failure"])
        self.assertTrue(all("TDSC_UNEXPECTED" not in env
                            for env in synthetic.child_environments))
        self.assertEqual(
            receipt["resource_limits"]["address_space_bytes_per_process"],
            60 * 1024 ** 3)

    def test_class_b_completion_path(self):
        synthetic = SyntheticRun(self.root, route="completion", successful=EXPECTED)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["outcome_class"], "b_strict_structural_full")
        marker = self.root / "markers/phase1b-resnet32.done"
        self.assertTrue(marker.is_file())
        self.assertEqual(
            json.loads(marker.read_text())["outcome_class"],
            "b_strict_structural_full")

    def test_saved_success_does_not_override_completion_timeout(self):
        synthetic = SyntheticRun(
            self.root, forced_stage_failure="completion")
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["outcome_class"],
                         "d_time_box_or_unresolved_failure")
        self.assertEqual(receipt["failure_cause"], "time box")

    def test_empty_verifier_output_writes_terminal_class_d_marker(self):
        synthetic = SyntheticRun(self.root, empty_verifier=True)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["outcome_class"],
                         "d_time_box_or_unresolved_failure")
        marker = self.root / "markers/phase1b-resnet32.done"
        self.assertTrue(marker.is_file())

    def test_partial_completion_preserves_class_c(self):
        synthetic = SyntheticRun(self.root, successful=EXPECTED - 3)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["outcome_class"],
                         "c_structural_partial_tied_classes")
        self.assertFalse(receipt["verifier"]["pass"])

    def test_partial_direct_path_preserves_class_c(self):
        synthetic = SyntheticRun(
            self.root, route="evaluator", successful=EXPECTED - 2)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["outcome_class"],
                         "c_structural_partial_tied_classes")
        self.assertFalse(receipt["verifier"]["pass"])

    def test_partial_with_wrong_logits_is_class_d(self):
        synthetic = SyntheticRun(
            self.root, successful=EXPECTED - 3, identical=9999)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["outcome_class"],
                         "d_time_box_or_unresolved_failure")
        self.assertIn(
            "identical_logit_vectors",
            receipt["failure_cause"]["failed_checks"])

    def test_evaluator_only_class_d_records_failed_check(self):
        synthetic = SyntheticRun(
            self.root, route="evaluator", successful=EXPECTED - 1,
            identical=9999)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertIn(
            "identical_logit_vectors",
            receipt["failure_cause"]["failed_checks"])

    def test_orchestration_timeout_is_class_d_not_infrastructure(self):
        synthetic = SyntheticRun(self.root, extraction_failure="timebox")
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["failure_cause"], "time box")
        self.assertFalse(receipt["infrastructure_failure"])

    def test_missing_input_is_infrastructure(self):
        synthetic = SyntheticRun(self.root, extraction_failure="missing")
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["failure_cause"], "missing input files")
        self.assertTrue(receipt["infrastructure_failure"])

    def test_signal_is_infrastructure(self):
        synthetic = SyntheticRun(self.root, extraction_failure="signal")
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["failure_cause"], "signal termination")
        self.assertTrue(receipt["infrastructure_failure"])

    def test_attacker_error_records_failure_layer(self):
        synthetic = SyntheticRun(self.root, extraction_failure="attacker")
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 1)
        self.assertEqual(receipt["failure_layer"], "layer2.1.conv1")
        self.assertFalse(receipt["infrastructure_failure"])

    def test_launch_enforces_wrapper_timeout(self):
        tdsc = self.root / "repo/tdsc"
        stdout = self.root / "timeout.stdout"
        stderr = self.root / "timeout.stderr"
        result = job.launch(
            str(self.root / "repo"),
            [sys.executable, "-c", "import time; time.sleep(10)"],
            os.environ.copy(), str(stdout), str(stderr), 0.05)
        self.assertTrue(result["wrapper_timeout"])
        self.assertIsNotNone(result["termination_signal"])

    def test_existing_output_refusal_writes_receipt(self):
        (self.root / "repo/tdsc/results/provenance/e2-resnet32-extraction").mkdir()
        synthetic = SyntheticRun(self.root)
        code, receipt = self.run_wrapper(synthetic)
        self.assertEqual(code, 2)
        self.assertEqual(receipt["failure_cause"], "existing output directory")
        self.assertTrue(receipt["infrastructure_failure"])
        self.assertEqual(synthetic.child_environments, [])

    def test_dirty_prelaunch_refusal_is_infrastructure(self):
        synthetic = SyntheticRun(self.root)
        def dirty(repo):
            value = synthetic.scan(repo)
            value["git_status_porcelain"] = [" M file"]
            return value
        code, receipt = self.run_wrapper(synthetic, scan=dirty)
        self.assertEqual(code, 2)
        self.assertEqual(receipt["failure_cause"], "dirty git tree")
        self.assertTrue(receipt["infrastructure_failure"])
        self.assertEqual(synthetic.child_environments, [])

    def test_low_memory_prelaunch_refusal_is_infrastructure(self):
        synthetic = SyntheticRun(self.root)
        def low_memory(repo):
            value = synthetic.scan(repo)
            value["available_memory_bytes"] = 39 * 1024 ** 3
            return value
        code, receipt = self.run_wrapper(synthetic, scan=low_memory)
        self.assertEqual(code, 2)
        self.assertEqual(
            receipt["failure_cause"], "less than 40 GiB available memory")
        self.assertTrue(receipt["infrastructure_failure"])
        self.assertEqual(synthetic.child_environments, [])

    def test_infrastructure_rerun_requires_same_head_and_budgets(self):
        budgets = {
            "extraction": job.EXTRACTION_BUDGET_SEC,
            "extraction_evaluation": job.EVALUATOR_TIMEOUT_SEC,
            "completion_attacker_join": job.COMPLETION_TIMEOUT_DEFAULT_SEC,
            "completion_evaluator_join": job.COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC,
        }
        write_json(self.root / "receipts/phase1b-resnet32.json", {
            "infrastructure_failure": True,
            "git_head": "synthetic-head",
            "budgets_sec": budgets,
            "configuration_hash": wrapper_configuration_hash(self.root),
            "run_id": "original-run",
        })
        synthetic = SyntheticRun(self.root, route="evaluator")
        code, receipt = self.run_wrapper(synthetic, "infra-rerun-1")
        self.assertEqual(code, 0)
        self.assertEqual(receipt["rerun_kind"], "infra-rerun-1")

    def test_tagged_infrastructure_rerun_uses_tagged_base_receipt(self):
        budgets = {
            "extraction": job.EXTRACTION_BUDGET_SEC,
            "extraction_evaluation": job.EVALUATOR_TIMEOUT_SEC,
            "completion_attacker_join": job.COMPLETION_TIMEOUT_DEFAULT_SEC,
            "completion_evaluator_join": job.COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC,
        }
        write_json(self.root / "receipts/phase1b-resnet32-frozen.json", {
            "infrastructure_failure": True,
            "git_head": "synthetic-head",
            "budgets_sec": budgets,
            "configuration_hash": wrapper_configuration_hash(self.root),
            "run_id": "original-tagged-run",
        })
        synthetic = SyntheticRun(self.root, route="evaluator")
        code, receipt = self.run_wrapper(
            synthetic, "infra-rerun-1", run_tag="frozen")
        self.assertEqual(code, 0)
        self.assertEqual(receipt["run_id"], "original-tagged-run")

    def test_infrastructure_rerun_refuses_head_mismatch(self):
        write_json(self.root / "receipts/phase1b-resnet32.json", {
            "infrastructure_failure": True,
            "git_head": "different-head",
            "budgets_sec": {
                "extraction": job.EXTRACTION_BUDGET_SEC,
                "extraction_evaluation": job.EVALUATOR_TIMEOUT_SEC,
                "completion_attacker_join": job.COMPLETION_TIMEOUT_DEFAULT_SEC,
                "completion_evaluator_join": job.COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC,
            },
        })
        synthetic = SyntheticRun(self.root)
        with self.assertRaisesRegex(RuntimeError, "git head differs"):
            self.run_wrapper(synthetic, "infra-rerun-1")

    def test_infrastructure_rerun_refuses_budget_mismatch(self):
        write_json(self.root / "receipts/phase1b-resnet32.json", {
            "infrastructure_failure": True,
            "git_head": "synthetic-head",
            "budgets_sec": {
                "extraction": 1,
                "extraction_evaluation": 2,
                "completion_attacker_join": 3,
                "completion_evaluator_join": 4,
            },
        })
        synthetic = SyntheticRun(self.root)
        with self.assertRaisesRegex(RuntimeError, "budgets differ"):
            self.run_wrapper(synthetic, "infra-rerun-1")

    def test_verifier_class_c_requires_every_other_check(self):
        extraction_path = self.root / "extraction.json"
        structural_path = self.root / "structural.json"
        write_json(extraction_path, extraction_result())
        write_json(structural_path, structural_result(EXPECTED - 1))
        argv = ["verify_e2_run.py", ARCH, str(extraction_path),
                "--structural-result", str(structural_path)]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        self.assertIn("c_structural_partial_tied_classes", output.getvalue())
        broken = structural_result(EXPECTED - 1, identical=9999)
        write_json(structural_path, broken)
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        self.assertIn("d_time_box_or_unresolved_failure", output.getvalue())

    def test_verifier_rejects_missing_attacker_view_audit(self):
        extraction_path = self.root / "extraction.json"
        value = extraction_result()
        value["attacker"].pop("attacker_view_audit")
        write_json(extraction_path, value)
        argv = ["verify_e2_run.py", ARCH, str(extraction_path)]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        report = json.loads(output.getvalue())
        self.assertFalse(
            report["extraction_checks"]["attacker_view_audit_present"])

    def test_verifier_rejects_mismatched_run_binding(self):
        extraction_path = self.root / "extraction.json"
        structural_path = self.root / "structural.json"
        write_json(extraction_path, extraction_result())
        structural = structural_result(EXPECTED)
        structural["run_id"] = "different-run-id"
        write_json(structural_path, structural)
        argv = ["verify_e2_run.py", ARCH, str(extraction_path),
                "--structural-result", str(structural_path)]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["outcome_class"],
                         "d_time_box_or_unresolved_failure")
        self.assertFalse(report["binding_checks"]["run_id"])

    def test_verifier_rejects_mismatched_nested_evaluator_binding(self):
        extraction_path = self.root / "extraction.json"
        structural_path = self.root / "structural.json"
        write_json(extraction_path, extraction_result())
        structural = structural_result(EXPECTED)
        structural["evaluator"]["run_id"] = "different-evaluator-run"
        write_json(structural_path, structural)
        argv = ["verify_e2_run.py", ARCH, str(extraction_path),
                "--structural-result", str(structural_path)]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        report = json.loads(output.getvalue())
        self.assertFalse(report["binding_checks"]["structural_evaluator"])

    def test_verifier_rejects_full_counts_with_false_result_success(self):
        extraction_path = self.root / "extraction.json"
        structural_path = self.root / "structural.json"
        write_json(extraction_path, extraction_result())
        structural = structural_result(EXPECTED)
        structural["success"] = False
        write_json(structural_path, structural)
        argv = ["verify_e2_run.py", ARCH, str(extraction_path),
                "--structural-result", str(structural_path)]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(verify.main(), 1)
        self.assertIn("d_time_box_or_unresolved_failure", output.getvalue())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        E2WrapperSyntheticTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({
        "schema": "p050-e2-synthetic-orchestration-tests-v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "success": result.wasSuccessful(),
    }, sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
