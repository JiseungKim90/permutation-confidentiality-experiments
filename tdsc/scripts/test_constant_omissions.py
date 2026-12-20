#!/usr/bin/env python3
"""Positive-constant omissions defer logit agreement to completion."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import run_e2_job as job

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = "resnet20"
EXPECTED = 29
BINDING = {
    "run_id": "run", "checkpoint_sha256": "a" * 64, "dataset_id": "cifar10",
    "configuration_hash": "b" * 64, "code_commit": "c" * 40}


def audit():
    return {"private_config_keys_present": [],
            "private_environment_keys_present": []}


def extraction_result(identical=9, success=False, attacker_exit=0):
    return dict(BINDING, **{
        "success": success,
        "model_arch": ARCH,
        "process_exit_codes": {"attacker": attacker_exit, "oracle": 0,
                               "evaluator": 1},
        "width_success": True,
        "arithmetic_trace_success": True,
        "post_attack_expected_digest_match": True,
        "attacker": dict(BINDING, client_certified_records=EXPECTED,
                         records_total=EXPECTED, forbidden_open_attempts=0,
                         attacker_view_audit=audit()),
        "oracle": dict(BINDING),
        "evaluator": dict(BINDING, identical_logit_vectors=identical,
                          n_images=10000),
    })


def attacker_report(constant):
    return {"records": [{
        "layer": "layer1.0.conv1", "output_channels_dead": 1,
        "dead_output_channels": [12],
        "dead_output_channel_constant_activation": [constant]}]}


def structural_result():
    return dict(BINDING, **{
        "schema": "synthetic", "status": "complete", "success": True,
        "model_arch": ARCH,
        "attacker": dict(BINDING, forbidden_open_attempts=0,
                         attacker_view_audit=audit()),
        "oracle": dict(BINDING),
        "evaluator": dict(BINDING, status="complete",
                          identical_logit_vectors=10000, n_images=10000,
                          structural_certificate={
                              "parameter_records_checked": EXPECTED,
                              "parameter_records_successful": EXPECTED}),
    })


class DriverConstantOmissionTests(unittest.TestCase):
    def test_constant_omission_defers_logits(self):
        ok, checks = job.classify_extraction(
            extraction_result(), ARCH,
            [{"layer": "layer1.0.conv1", "channel": 12,
              "constant_activation": 1}])
        self.assertTrue(ok, checks)
        self.assertNotIn("identical_logit_vectors", checks)

    def test_constant_omission_still_requires_attacker_exit(self):
        ok, checks = job.classify_extraction(
            extraction_result(attacker_exit=1), ARCH,
            [{"layer": "layer1.0.conv1", "channel": 12,
              "constant_activation": 1}])
        self.assertFalse(ok)
        self.assertFalse(checks["attacker_exit"])

    def test_without_constant_omission_logits_are_required(self):
        ok, checks = job.classify_extraction(extraction_result(), ARCH)
        self.assertFalse(ok)
        self.assertFalse(checks["identical_logit_vectors"])

    def test_parser_reports_only_positive_constants(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "attacker.json")
            with open(path, "w") as handle:
                json.dump(attacker_report(1), handle)
            self.assertEqual(job.positive_constant_omissions(path), [{
                "layer": "layer1.0.conv1", "channel": 12,
                "constant_activation": 1}])
            with open(path, "w") as handle:
                json.dump(attacker_report(0), handle)
            self.assertEqual(job.positive_constant_omissions(path), [])


class VerifierConstantOmissionTests(unittest.TestCase):
    def run_verifier(self, constant, with_structural):
        with tempfile.TemporaryDirectory() as root:
            extraction_dir = os.path.join(root, "extraction")
            os.makedirs(extraction_dir)
            extraction_path = os.path.join(extraction_dir, "result.json")
            with open(extraction_path, "w") as handle:
                json.dump(extraction_result(), handle)
            with open(os.path.join(extraction_dir, "attacker.json"),
                      "w") as handle:
                json.dump(attacker_report(constant), handle)
            command = [sys.executable, os.path.join(HERE, "verify_e2_run.py"),
                       ARCH, extraction_path]
            if with_structural:
                structural_path = os.path.join(root, "structural.json")
                with open(structural_path, "w") as handle:
                    json.dump(structural_result(), handle)
                command += ["--structural-result", structural_path]
            output = subprocess.run(command, capture_output=True, text=True)
            return json.loads(output.stdout)["outcome_class"]

    def test_constant_source_with_completion_reaches_class_b(self):
        self.assertEqual(self.run_verifier(1, True),
                         "b_strict_structural_full")

    def test_constant_source_without_completion_is_class_d(self):
        self.assertEqual(self.run_verifier(1, False),
                         "d_time_box_or_unresolved_failure")

    def test_zero_constant_keeps_extraction_logit_requirement(self):
        self.assertEqual(self.run_verifier(0, True),
                         "d_time_box_or_unresolved_failure")


if __name__ == "__main__":
    unittest.main(verbosity=2)
