#!/usr/bin/env python3
"""Fixed E2 orchestration with receipts, time boxes, and outcome classes."""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import subprocess
import uuid


EXPECTED_RECORDS = {
    "resnet20": 29, "resnet32": 47, "resnet44": 65, "resnet56": 83}
E2_ARCHITECTURES = tuple(sorted(EXPECTED_RECORDS))
EXTRACTION_BUDGET_SEC = 21600
EVALUATOR_TIMEOUT_SEC = 7200
COMPLETION_TIMEOUT_DEFAULT_SEC = 6000
COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC = 2400
DEFAULT_COMPLETION_CONTROLS_8BIT = "1,2,4,8,16,32,64,128,255"
DEFAULT_COMPLETION_CONTROLS_LOW_BIT = "1,2,4,8,15"
DEFAULT_AGGREGATE_CARRIERS_8BIT = 16
DEFAULT_AGGREGATE_CARRIERS_LOW_BIT = 4
WRAPPER_TIMEOUT_MARGIN_SEC = 300
MEMORY_LIMIT_BYTES = 60 * 1024 ** 3
MIN_AVAILABLE_MEMORY_BYTES = 40 * 1024 ** 3
EXPECTED_IMAGES = 10000
RECEIPT_ENV_KEYS = {
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "PYTHONHASHSEED", "PYTHONPATH", "HF_HOME", "TORCH_HOME",
    "PIP_CACHE_DIR"}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_text(command, cwd=None):
    return subprocess.run(command, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_configuration(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_sha256(value, label):
    value = str(value).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("%s must be 64 hexadecimal digits" % label)
    return value


def available_memory_bytes():
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is absent from /proc/meminfo")


def scan(repo):
    return {
        "utc": utc_now(),
        "available_memory_bytes": available_memory_bytes(),
        "load_average": list(os.getloadavg()),
        "free_g": run_text(["free", "-g"]),
        "top_cpu_with_current_processor": run_text([
            "ps", "-eo", "pid,user,psr,ni,pcpu,pmem,rss,etime,comm,args",
            "--sort=-pcpu"]).splitlines()[:16],
        "git_head": run_text(["git", "rev-parse", "HEAD"], repo).strip(),
        "git_status_porcelain": run_text(
            ["git", "status", "--porcelain"], repo).splitlines(),
    }


def scan_failure(scan_result, expected_head=None):
    if scan_result["git_status_porcelain"]:
        return "dirty git tree"
    if expected_head and scan_result.get("git_head") != expected_head:
        return "git head differs from receipt head"
    if scan_result["available_memory_bytes"] < MIN_AVAILABLE_MEMORY_BYTES:
        return "less than 40 GiB available memory"
    return None


def sanitized_base_environment(environ, run_root):
    removed = sorted(key for key in environ if key.startswith("TDSC_"))
    clean = {
        key: value for key, value in environ.items()
        if not key.startswith("TDSC_")}
    clean.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
        "PYTHONPATH": "scripts:.",
        "HF_HOME": os.path.join(run_root, "cache", "hf"),
        "TORCH_HOME": os.path.join(run_root, "cache", "torch"),
        "PIP_CACHE_DIR": os.path.join(run_root, "cache", "pip"),
    })
    return clean, removed


def receipt_environment(env):
    return {
        key: env[key] for key in sorted(env)
        if key.startswith("TDSC_") or key in RECEIPT_ENV_KEYS}


def command_text(command, env):
    assigned = ["%s=%s" % (key, env[key]) for key in sorted(env)]
    return " ".join(assigned + command)


def launch(repo, command, env, stdout_path, stderr_path, timeout_sec):
    """Run one stage in its own process group and enforce a wrapper deadline."""
    wrapper_timeout = False
    termination_signal = None
    with open(stdout_path, "w", encoding="utf-8") as stdout_handle, open(
            stderr_path, "w", encoding="utf-8") as stderr_handle:
        try:
            process = subprocess.Popen(
                command, cwd=os.path.join(repo, "tdsc"), env=env,
                stdout=stdout_handle, stderr=stderr_handle,
                start_new_session=True)
        except OSError as error:
            stderr_handle.write("%s: %s\n" % (type(error).__name__, error))
            return {
                "exit_code": 127,
                "wrapper_timeout": False,
                "termination_signal": None,
                "timeout_sec": timeout_sec,
            }
        try:
            process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            wrapper_timeout = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        if process.returncode is not None and process.returncode < 0:
            termination_signal = -process.returncode
    return {
        "exit_code": process.returncode,
        "wrapper_timeout": wrapper_timeout,
        "termination_signal": termination_signal,
        "timeout_sec": timeout_sec,
    }


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_read_json(path):
    try:
        return read_json(path), None
    except (OSError, ValueError) as error:
        return None, "%s: %s" % (type(error).__name__, error)


def completed_stage_json(launch_result, path):
    """Reject timeout/abnormal success while preserving a deliberate class-c exit."""
    if (launch_result.get("wrapper_timeout")
            or launch_result.get("termination_signal") is not None
            or launch_result.get("exit_code") not in (0, 1)):
        return None, None
    if not os.path.exists(path):
        return (None, "missing result JSON") if (
            launch_result.get("exit_code") == 0) else (None, None)
    data, parse_error = safe_read_json(path)
    if data is None:
        return None, parse_error
    if launch_result.get("exit_code") != 0 and data.get("success") is True:
        return None, "nonzero exit contradicted saved success JSON"
    return data, None


def extraction_dead_channels(attacker_path):
    """Discover every certified dead output channel from the public clone."""
    attacker = read_json(attacker_path)
    records = attacker.get("records") or []
    if not records:
        raise RuntimeError("extraction attacker report has no records")
    discovered = []
    for record in records:
        count = int(record.get("output_channels_dead", 0))
        channels = [int(value) for value in
                    record.get("dead_output_channels", [])]
        if count != len(channels):
            raise RuntimeError(
                "dead-channel count mismatch at %s" % record.get("layer"))
        if channels:
            discovered.append({
                "layer": str(record.get("layer")),
                "channels": channels,
            })
    return discovered


def extraction_omission_metadata(attacker_path):
    """Collect extraction-owned omitted-column records exactly once."""
    attacker = read_json(attacker_path)
    records = attacker.get("records") or []
    if not records:
        raise RuntimeError("extraction attacker report has no records")
    omissions = []
    identifiers = set()
    summary_edges = (attacker.get("attack_summary") or {}).get(
        "omission_metadata")
    containers = ([{"omission_metadata": summary_edges}]
                  if summary_edges is not None else records)
    for record in containers:
        for edge in record.get("omission_metadata", []):
            edge = dict(edge)
            edge_id = str(edge.get("edge_id", ""))
            if not edge_id:
                raise RuntimeError("omission metadata has no edge identifier")
            if edge_id in identifiers:
                raise RuntimeError("duplicate omission edge %s" % edge_id)
            identifiers.add(edge_id)
            expected = int(edge.get("expected_coefficient_count", -1))
            width = int(edge.get("column_stop", 0)) - int(
                edge.get("column_start", 0))
            output_rows = int(record.get(
                "C_out", record.get("m", expected // width
                                     if width > 0 else 0)))
            if width <= 0 or expected != output_rows * width:
                raise RuntimeError(
                    "omission coefficient count mismatch at %s" % edge_id)
            omissions.append(edge)
    return sorted(omissions, key=lambda edge: edge["edge_id"])


def failure_details(result):
    error = (result.get("attacker") or {}).get("error")
    if isinstance(error, dict):
        return error.get("layer"), error
    if isinstance(error, str):
        match = re.search(
            r"\b(conv1|fc|layer[123]\.\d+(?:\.[A-Za-z0-9_+.-]+)?)\b",
            error)
        return (match.group(1) if match else None), error
    return None, error


def stderr_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def classify_failed_stage(launch_result, stderr_path):
    text = stderr_text(stderr_path)
    lower = text.lower()
    if (launch_result.get("wrapper_timeout")
            or "exceeded orchestration timeout" in lower):
        return False, "time box"
    if launch_result.get("termination_signal") is not None:
        return True, "signal termination"
    missing_markers = (
        "filenotfounderror", "no such file or directory", "missing input",
        "missing checkpoint", "missing source")
    if any(marker in lower for marker in missing_markers):
        return True, "missing input files"
    return False, "stage failed without a result"


def positive_constant_omissions(attacker_path):
    """Omitted sources whose public constant activation is positive.

    Their outgoing columns contribute a nonzero constant, so the extraction
    clone cannot match the private logits before completion.
    """
    attacker = read_json(attacker_path)
    found = []
    for record in attacker.get("records") or []:
        channels = record.get("dead_output_channels") or []
        values = record.get("dead_output_channel_constant_activation") or []
        if len(values) not in (0, len(channels)):
            raise RuntimeError(
                "constant-activation count mismatch at %s" %
                record.get("layer"))
        for channel, value in zip(channels, values):
            if int(value) > 0:
                found.append({"layer": str(record.get("layer")),
                              "channel": int(channel),
                              "constant_activation": int(value)})
    return found


def classify_extraction(result, architecture, constant_omissions=()):
    expected = EXPECTED_RECORDS[architecture]
    attacker = result.get("attacker") or {}
    evaluator = result.get("evaluator") or {}
    audit = attacker.get("attacker_view_audit")
    if constant_omissions:
        # Logit agreement is deferred to the strict post-completion check;
        # every attacker, oracle, arithmetic and audit condition still holds.
        exit_codes = result.get("process_exit_codes") or {}
        stage_checks = {
            "attacker_exit": exit_codes.get("attacker") == 0,
            "oracle_exit": exit_codes.get("oracle") == 0,
            "width_success": result.get("width_success") is True,
            "arithmetic_trace_success": (
                result.get("arithmetic_trace_success") is not False),
            "post_attack_expected_digest_match": (
                result.get("post_attack_expected_digest_match") is True),
            "logits_deferred_to_completion": True,
        }
    else:
        stage_checks = {
            "success": result.get("success") is True,
            "identical_logit_vectors": evaluator.get(
                "identical_logit_vectors") == EXPECTED_IMAGES,
        }
    checks = dict(stage_checks)
    checks.update({
        "model_arch": result.get("model_arch") == architecture,
        "certified_records": attacker.get("client_certified_records") == expected,
        "records_total": attacker.get("records_total") == expected,
        "evaluation_images": evaluator.get("n_images") == EXPECTED_IMAGES,
        "attacker_forbidden_open_attempts": attacker.get(
            "forbidden_open_attempts") == 0,
        "attacker_view_audit_present": isinstance(audit, dict),
        "private_config_keys": bool(
            isinstance(audit, dict)
            and audit.get("private_config_keys_present") == []),
        "private_environment_keys": bool(
            isinstance(audit, dict)
            and audit.get("private_environment_keys_present") == []),
    })
    return all(checks.values()), checks


def classify_structural(result, architecture, require_closure=False):
    expected = EXPECTED_RECORDS[architecture]
    evaluator = result.get("evaluator") or {}
    certificate = evaluator.get("structural_certificate") or {}
    successful = certificate.get("parameter_records_successful")
    attacker = result.get("attacker") or {}
    audit = attacker.get("attacker_view_audit")
    checks_except_successful = {
        "model_arch": result.get("model_arch") == architecture,
        "result_status_complete": result.get("status") == "complete",
        "evaluator_status_complete": evaluator.get("status") == "complete",
        "parameter_records_checked": certificate.get(
            "parameter_records_checked") == expected,
        "identical_logit_vectors": evaluator.get(
            "identical_logit_vectors") == EXPECTED_IMAGES,
        "evaluation_images": evaluator.get("n_images") == EXPECTED_IMAGES,
        "attacker_forbidden_open_attempts": attacker.get(
            "forbidden_open_attempts") == 0,
        "attacker_view_audit_present": isinstance(audit, dict),
        "private_config_keys": bool(
            isinstance(audit, dict)
            and audit.get("private_config_keys_present") == []),
        "private_environment_keys": bool(
            isinstance(audit, dict)
            and audit.get("private_environment_keys_present") == []),
    }
    if require_closure:
        checks_except_successful["completion_closure_audit"] = bool(
            ((result.get("attacker") or {}).get(
                "completed_clone_closure_audit") or {}).get("success") is True)
        checks_except_successful["completion_columns_certified"] = bool(
            (result.get("attacker") or {}).get("success") is True)
    other_checks_pass = all(checks_except_successful.values())
    if (other_checks_pass and successful == expected
            and result.get("success") is True):
        outcome = "b_strict_structural_full"
    elif (other_checks_pass and isinstance(successful, int)
          and 0 <= successful < expected):
        outcome = "c_structural_partial_tied_classes"
    else:
        outcome = "d_time_box_or_unresolved_failure"
    checks = dict(checks_except_successful)
    checks["parameter_records_successful"] = successful == expected
    return outcome, successful, checks


def completion_acceptance_checks(result, reply_bits):
    attacker = result.get("attacker") or {}
    recovery = attacker.get("recovery") or {}
    coverage = attacker.get("completion_coverage") or {}
    inventory = attacker.get("extraction_inventory_reconciliation") or {}
    closure = attacker.get("deterministic_completion_closure") or {}
    checks = {
        "driver_dead_set_fully_covered": bool(
            coverage.get("success") is True
            and coverage.get("uncovered_pairs") == []),
        "verifier_owned_inventory_matches_extraction": bool(
            inventory.get("success") is True
            and inventory.get("missing_edges") == []
            and inventory.get("unexpected_edges") == []
            and inventory.get("duplicate_edges") == []),
        "deterministic_edge_closure": bool(
            closure.get("success") is True
            and closure.get("missing_edges") == []
            and closure.get("unexpected_edges") == []
            and closure.get("duplicate_edges") == []
            and closure.get("uncertified_edges") == []),
    }
    if int(reply_bits):
        overflow = (((result.get("oracle") or {}).get("arithmetic") or {})
                    .get("candidate_signed_widths", {})
                    .get(str(int(reply_bits)), {})
                    .get("overflow_evaluations"))
        checks["declared_reply_width_overflow_zero"] = overflow == 0
    if recovery.get("mode") in (
            "per-member-tied-class-v1", "labelled-impulse-tied-class-v2",
            "labelled-impulse-tied-classes-v2"):
        attempts = recovery.get("isolated_attempts")
        attempt_bound = result.get("tied_attempt_bound")
        sessions = ((result.get("attacker") or {}).get(
            "oracle_stats_before_close") or {}).get("n_sessions")
        session_bound = recovery.get("session_bound")
        checks.update({
            "isolated_attempt_bound": bool(
                isinstance(attempts, int) and isinstance(attempt_bound, int)
                and attempts <= attempt_bound),
            "declared_session_bound": bool(
                isinstance(sessions, int) and isinstance(session_bound, int)
                and sessions <= session_bound),
            "member_identity_certificate": (
                recovery.get("member_identity_certificate")
                == "identity-shortcut-bijection"),
            "coefficient_singletons": bool(
                isinstance(recovery.get(
                    "coefficient_candidate_size_histogram"), dict)
                and set(recovery["coefficient_candidate_size_histogram"]) == {"1"}
                and recovery["coefficient_candidate_size_histogram"]["1"]
                    == 9 * int(recovery.get("w1_expected_output_rows", -1))),
        })
    return checks


def structural_failure_cause(checks):
    failed = sorted(key for key, value in (checks or {}).items() if not value)
    return {
        "kind": "structural_check_failure",
        "failed_checks": failed,
    }


def write_receipt(path, receipt, final=True):
    if final:
        receipt["end_utc"] = utc_now()
    marker_path = receipt.get("_marker_path") if final else None
    public_receipt = {
        key: value for key, value in receipt.items()
        if not key.startswith("_")}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(public_receipt, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if marker_path:
        os.makedirs(os.path.dirname(marker_path), exist_ok=True)
        temporary = "%s.tmp.%d" % (marker_path, os.getpid())
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({
                "outcome_class": public_receipt.get("outcome_class"),
                "receipt": path,
                "status": public_receipt.get("status"),
                "utc": public_receipt["end_utc"],
            }, handle, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, marker_path)


def stage_event(kind, start, launch_result, command, env, result_path):
    return {
        "kind": kind,
        "utc_start": start,
        "utc_end": utc_now(),
        "exit_code": launch_result["exit_code"],
        "wrapper_timeout": launch_result["wrapper_timeout"],
        "termination_signal": launch_result["termination_signal"],
        "wrapper_timeout_sec": launch_result["timeout_sec"],
        "command": command_text(command, receipt_environment(env)),
        "child_environment": receipt_environment(env),
        "child_environment_scope": (
            "complete TDSC, thread-control, path, and cache variables; "
            "unrelated inherited host variables omitted"),
        "result_json_sha256": sha256_file(result_path)
        if os.path.exists(result_path) else None,
    }


def run_verifier(repo, python, architecture, extraction_result,
                 structural_result, cores, env, logs, run_name, run_binding):
    stdout_path = os.path.join(logs, run_name + ".json")
    stderr_path = os.path.join(logs, run_name + ".time.log")
    command = [
        "nice", "-n", "10", "taskset", "-c", cores,
        "prlimit", "--as=%d" % MEMORY_LIMIT_BYTES,
        python, "scripts/verify_e2_run.py", architecture,
        extraction_result, "--structural-result", structural_result,
        "--run-id", run_binding["run_id"],
        "--checkpoint-sha256", run_binding["checkpoint_sha256"],
        "--dataset-id", run_binding["dataset_id"],
        "--configuration-hash", run_binding["configuration_hash"],
        "--code-commit", run_binding["code_commit"]]
    started = utc_now()
    launched = launch(
        repo, command, env, stdout_path, stderr_path,
        WRAPPER_TIMEOUT_MARGIN_SEC)
    report = None
    parse_error = None
    if (not launched.get("wrapper_timeout")
            and launched.get("termination_signal") is None
            and launched.get("exit_code") in (0, 1)):
        report, parse_error = safe_read_json(stdout_path)
    return (started, launched, report, parse_error, stdout_path,
            stderr_path, command)


def verifier_agrees(launch_result, report, parse_error, outcome):
    if parse_error or report is None:
        return False
    expected_pass = outcome == "b_strict_structural_full"
    expected_exit = 0 if expected_pass else 1
    return bool(
        not launch_result.get("wrapper_timeout")
        and launch_result.get("termination_signal") is None
        and launch_result.get("exit_code") == expected_exit
        and report.get("outcome_class") == outcome
        and report.get("pass") is expected_pass)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=E2_ARCHITECTURES)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--repo", default="")
    parser.add_argument("--venv", default="")
    parser.add_argument("--receipts-dir", default="")
    parser.add_argument("--logs-dir", default="")
    parser.add_argument("--markers-dir", default="")
    parser.add_argument("--cores", required=True)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--dataset", required=True, choices=("cifar10", "cifar100"))
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--dataset-archive", required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--integer-model-dir", default="")
    parser.add_argument("--integer-model-arrays-sha256", default="")
    parser.add_argument("--integer-model-meta-sha256", default="")
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--reply-bits", type=int, default=0)
    parser.add_argument("--completion-timeout", type=int,
                        default=COMPLETION_TIMEOUT_DEFAULT_SEC)
    parser.add_argument("--completion-evaluator-timeout", type=int,
                        default=COMPLETION_EVALUATOR_TIMEOUT_DEFAULT_SEC)
    parser.add_argument("--completion-controls", default="")
    parser.add_argument("--aggregate-carriers", type=int, default=0)
    parser.add_argument(
        "--force-contaminated-plan", action="store_true",
        help="development-only D3 gate: disable the clean planner return")
    parser.add_argument("--prediction", default="")
    parser.add_argument("--run-suffix", default="",
                        choices=("", "infra-rerun-1"))
    args = parser.parse_args()

    run_root = os.path.abspath(args.run_root)
    repo = os.path.abspath(args.repo or os.path.join(run_root, "repo"))
    architecture = args.architecture
    expected_classes = 10 if args.dataset == "cifar10" else 100
    if args.num_classes != expected_classes:
        raise ValueError(
            "%s requires --num-classes %d" % (args.dataset, expected_classes))
    checkpoint = os.path.abspath(args.checkpoint)
    checkpoint_sha256 = require_sha256(
        args.checkpoint_sha256, "checkpoint SHA-256")
    dataset_archive = os.path.abspath(args.dataset_archive)
    dataset_sha256 = require_sha256(
        args.dataset_sha256, "dataset SHA-256")
    if args.integer_model_dir:
        require_sha256(
            args.integer_model_arrays_sha256,
            "integer_model.npz SHA-256")
        require_sha256(
            args.integer_model_meta_sha256,
            "integer_model.json SHA-256")
    elif (args.integer_model_arrays_sha256
          or args.integer_model_meta_sha256):
        raise ValueError("integer model digests require --integer-model-dir")
    low_bit = bool(args.w_bits < 8 or args.reply_bits)
    completion_controls = args.completion_controls or (
        DEFAULT_COMPLETION_CONTROLS_LOW_BIT if low_bit
        else DEFAULT_COMPLETION_CONTROLS_8BIT)
    aggregate_carriers = args.aggregate_carriers or (
        DEFAULT_AGGREGATE_CARRIERS_LOW_BIT if low_bit
        else DEFAULT_AGGREGATE_CARRIERS_8BIT)
    if args.completion_timeout < 5400:
        raise ValueError(
            "completion timeout must be at least 5400 seconds for 65536 attempts")
    if args.completion_evaluator_timeout <= 0:
        raise ValueError("completion evaluator timeout must be positive")
    if args.run_tag and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_tag):
        raise ValueError("run tag contains unsupported characters")
    suffix_parts = [value for value in (args.run_tag, args.run_suffix) if value]
    suffix = ("-" + "-".join(suffix_parts)) if suffix_parts else ""
    base_suffix = ("-" + args.run_tag) if args.run_tag else ""
    extraction_run = "e2-%s-extraction%s" % (architecture, suffix)
    completion_run = "e2-%s-completion%s" % (architecture, suffix)
    evaluator_run = "e2-%s-evaluator-only%s" % (architecture, suffix)
    verifier_run = "e2-%s-verifier%s" % (architecture, suffix)
    result_root = os.path.join(repo, "tdsc", "results", "provenance")
    extraction_dir = os.path.join(result_root, extraction_run)
    completion_dir = os.path.join(result_root, completion_run)
    evaluator_dir = os.path.join(result_root, evaluator_run)
    receipts_dir = os.path.abspath(
        args.receipts_dir or os.path.join(run_root, "receipts"))
    os.makedirs(receipts_dir, exist_ok=True)
    receipt_path = os.path.join(
        receipts_dir, "phase1b-%s%s.json" % (architecture, suffix))
    markers_dir = os.path.abspath(
        args.markers_dir or os.path.join(run_root, "markers"))
    marker_path = os.path.join(
        markers_dir, "phase1b-%s%s.done" % (architecture, suffix))
    base_receipt_path = os.path.join(
        receipts_dir, "phase1b-%s%s.json" % (architecture, base_suffix))
    if os.path.exists(receipt_path):
        raise FileExistsError("refusing existing E2 receipt")
    existing_outputs = [
        path for path in (extraction_dir, completion_dir, evaluator_dir)
        if os.path.exists(path)]

    base_env, removed_tdsc = sanitized_base_environment(os.environ, run_root)
    completion_attacker_timeout = int(args.completion_timeout)
    completion_evaluator_timeout = int(args.completion_evaluator_timeout)
    budgets = {
        "extraction": EXTRACTION_BUDGET_SEC,
        "extraction_evaluation": EVALUATOR_TIMEOUT_SEC,
        "completion_attacker_join": completion_attacker_timeout,
        "completion_evaluator_join": completion_evaluator_timeout,
    }
    current_head = run_text(["git", "rev-parse", "HEAD"], repo).strip()
    configuration = {
        "architecture": architecture,
        "dataset_id": args.dataset,
        "num_classes": int(args.num_classes),
        "checkpoint_path": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_archive": dataset_archive,
        "dataset_sha256": dataset_sha256,
        "integer_model_dir": os.path.abspath(args.integer_model_dir)
        if args.integer_model_dir else None,
        "integer_model_arrays_sha256": (
            args.integer_model_arrays_sha256.lower() or None),
        "integer_model_meta_sha256": (
            args.integer_model_meta_sha256.lower() or None),
        "w_bits": int(args.w_bits),
        "reply_bits": int(args.reply_bits),
        "completion_controls": completion_controls,
        "aggregate_carriers": int(aggregate_carriers),
        "budgets_sec": budgets,
        "expected_records": EXPECTED_RECORDS[architecture],
        "expected_images": EXPECTED_IMAGES,
        "code_commit": current_head,
    }
    if args.force_contaminated_plan:
        # Present only when set, so ordinary configurations keep their hash.
        configuration["force_contaminated_plan"] = True
    configuration_hash = hash_configuration(configuration)
    if args.run_suffix:
        if not os.path.exists(base_receipt_path):
            raise RuntimeError("infrastructure rerun requires the base receipt")
        base_receipt = read_json(base_receipt_path)
        if base_receipt.get("infrastructure_failure") is not True:
            raise RuntimeError("rerun is allowed only after an infrastructure failure")
        if base_receipt.get("git_head") != current_head:
            raise RuntimeError("rerun git head differs from the base receipt")
        if base_receipt.get("budgets_sec") != budgets:
            raise RuntimeError("rerun budgets differ from the base receipt")
        if base_receipt.get("configuration_hash") != configuration_hash:
            raise RuntimeError("rerun configuration differs from the base receipt")
        run_id = base_receipt.get("run_id")
        if not run_id:
            raise RuntimeError("base receipt has no run_id")
    else:
        run_id = str(uuid.uuid4())
    run_binding = {
        "run_id": run_id,
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_id": args.dataset,
        "configuration_hash": configuration_hash,
        "code_commit": current_head,
    }
    binding_environment = {
        "TDSC_RUN_ID": run_id,
        "TDSC_MODEL_CHECKPOINT": checkpoint,
        "TDSC_MODEL_CHECKPOINT_SHA256": checkpoint_sha256,
        "TDSC_DATASET_ID": args.dataset,
        "TDSC_NUM_CLASSES": str(int(args.num_classes)),
        "TDSC_DATASET_ARCHIVE": dataset_archive,
        "TDSC_DATASET_SHA256": dataset_sha256,
        "TDSC_CONFIGURATION_HASH": configuration_hash,
        "TDSC_CODE_COMMIT": current_head,
    }
    cores = args.cores
    receipt = {
        "_marker_path": marker_path,
        **run_binding,
        "schema": "p050-e2-job-receipt-v3",
        "architecture": architecture,
        "num_classes": int(args.num_classes),
        "checkpoint_path": checkpoint,
        "dataset_archive": dataset_archive,
        "dataset_sha256": dataset_sha256,
        "expected_records": EXPECTED_RECORDS[architecture],
        "expected_images": EXPECTED_IMAGES,
        "cpu_affinity": cores,
        "git_head": current_head,
        "repo": repo,
        "prediction": args.prediction or None,
        "branch_logic": (
            "discover dead output channels from certified clone records; run "
            "completion and require its closure audit iff the set is nonempty; "
            "otherwise evaluate recovered parameters directly; always run the "
            "strict evaluator and final verifier"),
        "model_configuration": {
            "integer_model_dir": os.path.abspath(args.integer_model_dir)
            if args.integer_model_dir else None,
            "w_bits": int(args.w_bits),
            "reply_bits": int(args.reply_bits),
            "completion_controls": completion_controls,
            "aggregate_carriers": int(aggregate_carriers),
            "force_contaminated_plan": bool(args.force_contaminated_plan),
            "integer_model_arrays_sha256": (
                args.integer_model_arrays_sha256.lower() or None),
            "integer_model_meta_sha256": (
                args.integer_model_meta_sha256.lower() or None),
        },
        "budgets_sec": budgets,
        "configuration": configuration,
        "resource_limits": {
            "address_space_bytes_per_process": MEMORY_LIMIT_BYTES,
            "kind": "per-process RLIMIT_AS via prlimit",
            "aggregate_memory_cap": False,
            "calibration_note": "prior measured peak RSS was about 1 GiB per process",
        },
        "removed_inherited_tdsc_variables": removed_tdsc,
        "start_utc": utc_now(),
        "extraction_run": extraction_run,
        "completion_run": completion_run,
        "settings_frozen_after_resnet32_smoke": True,
        "rerun_kind": args.run_suffix or None,
        "events": [],
        "stage_outcomes": [],
    }
    if existing_outputs:
        receipt["status"] = "prelaunch_refused"
        receipt["infrastructure_failure"] = True
        receipt["failure_cause"] = "existing output directory"
        receipt["existing_outputs"] = existing_outputs
        write_receipt(receipt_path, receipt)
        return 2
    python = os.path.abspath(
        args.venv or os.path.join(run_root, "venv", "bin", "python"))
    logs = os.path.abspath(args.logs_dir or os.path.join(run_root, "logs"))
    os.makedirs(logs, exist_ok=True)

    extraction_env = base_env.copy()
    extraction_env.update(binding_environment)
    extraction_env.update({
        "TDSC_MODEL_ARCH": architecture,
        "TDSC_RPC_RUN": extraction_run,
        "TDSC_RPC_NTEST": str(EXPECTED_IMAGES),
        "TDSC_RPC_BUDGET": str(EXTRACTION_BUDGET_SEC),
        "TDSC_RPC_EVAL_TIMEOUT": str(EVALUATOR_TIMEOUT_SEC),
        "TDSC_RPC_ATTACK_SEED": "20260923",
        "TDSC_RPC_ORACLE_SEED": "20260924",
        "TDSC_RPC_WBITS": str(int(args.w_bits)), "TDSC_RPC_T": "3",
        "TDSC_RPC_TRACE_ARITHMETIC": "1",
        "TDSC_RPC_PROBE_RANGE_BITS": str(int(args.reply_bits)),
        "TDSC_RPC_ACCUMULATOR_BITS": str(int(args.reply_bits)),
    })
    if args.integer_model_dir:
        extraction_env["TDSC_INTEGER_MODEL_DIR"] = os.path.abspath(
            args.integer_model_dir)
        extraction_env["TDSC_INTEGER_MODEL_ARRAYS_SHA256"] = (
            args.integer_model_arrays_sha256.lower())
        extraction_env["TDSC_INTEGER_MODEL_META_SHA256"] = (
            args.integer_model_meta_sha256.lower())
    extraction_command = [
        "nice", "-n", "10", "taskset", "-c", cores,
        "prlimit", "--as=%d" % MEMORY_LIMIT_BYTES,
        "/usr/bin/time", "-v", python, "scripts/run_extraction.py"]
    extraction_scan = scan(repo)
    receipt["events"].append({"kind": "extraction_scan", "scan": extraction_scan})
    extraction_scan_failure = scan_failure(
        extraction_scan, expected_head=current_head)
    if extraction_scan_failure:
        receipt["status"] = "prelaunch_refused"
        receipt["infrastructure_failure"] = True
        receipt["failure_cause"] = extraction_scan_failure
        write_receipt(receipt_path, receipt)
        return 2

    receipt["status"] = "extraction_launching"
    write_receipt(receipt_path, receipt, final=False)
    extraction_stdout = os.path.join(logs, extraction_run + ".log")
    extraction_stderr = os.path.join(logs, extraction_run + ".time.log")
    extraction_start = utc_now()
    extraction_launch = launch(
        repo, extraction_command, extraction_env, extraction_stdout,
        extraction_stderr,
        EXTRACTION_BUDGET_SEC + EVALUATOR_TIMEOUT_SEC
        + WRAPPER_TIMEOUT_MARGIN_SEC)
    extraction_result = os.path.join(extraction_dir, "result.json")
    receipt["events"].append(stage_event(
        "extraction", extraction_start, extraction_launch, extraction_command,
        extraction_env, extraction_result))
    extraction_data, extraction_parse_error = completed_stage_json(
        extraction_launch, extraction_result)
    constant_omissions = []
    extraction_attacker_report = os.path.join(extraction_dir, "attacker.json")
    if extraction_data is not None and os.path.exists(
            extraction_attacker_report):
        try:
            constant_omissions = positive_constant_omissions(
                extraction_attacker_report)
        except Exception as error:
            receipt["constant_omission_error"] = "%s: %s" % (
                type(error).__name__, error)
            constant_omissions = []
    receipt["positive_constant_omissions"] = constant_omissions
    extraction_ok, extraction_checks = (
        classify_extraction(extraction_data, architecture,
                            constant_omissions)
        if extraction_data is not None else (False, None))
    receipt["extraction_checks"] = extraction_checks
    if not extraction_ok:
        receipt["status"] = "extraction_failed_completion_skipped"
        receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
        receipt["stage_outcomes"].append(receipt["outcome_class"])
        if extraction_data is not None:
            receipt["failure_layer"], receipt["failure_cause"] = failure_details(
                extraction_data)
            receipt["infrastructure_failure"] = False
        else:
            infrastructure, cause = classify_failed_stage(
                extraction_launch, extraction_stderr)
            receipt["infrastructure_failure"] = infrastructure
            receipt["failure_cause"] = (
                "result JSON parse failure: %s" % extraction_parse_error
                if extraction_parse_error else cause)
        write_receipt(receipt_path, receipt)
        return 1

    receipt["stage_outcomes"].append(
        "a_extraction_records_constant_sources_pending" if constant_omissions
        else "a_extraction_records_and_logits")
    try:
        extraction_attacker_path = os.path.join(
            extraction_dir, "attacker.json")
        dead_channels = extraction_dead_channels(extraction_attacker_path)
        omission_metadata = extraction_omission_metadata(
            extraction_attacker_path)
    except Exception as error:
        receipt["status"] = "dead_channel_discovery_failed"
        receipt["infrastructure_failure"] = False
        receipt["failure_cause"] = "%s: %s" % (
            type(error).__name__, error)
        receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
        receipt["stage_outcomes"].append(receipt["outcome_class"])
        write_receipt(receipt_path, receipt)
        return 1
    receipt["clone_dead_channels"] = dead_channels
    receipt["extraction_omission_metadata"] = omission_metadata
    receipt["completion_required"] = bool(dead_channels)
    if bool(dead_channels) != bool(omission_metadata):
        receipt["status"] = "omission_metadata_incomplete"
        receipt["infrastructure_failure"] = False
        receipt["failure_cause"] = (
            "dead source set and omission metadata disagree on emptiness")
        receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
        receipt["stage_outcomes"].append(receipt["outcome_class"])
        write_receipt(receipt_path, receipt)
        return 1
    if not dead_channels:
        evaluator_env = base_env.copy()
        evaluator_env.update(binding_environment)
        evaluator_env.update({
            "TDSC_MODEL_ARCH": architecture,
            "TDSC_E2_SOURCE_RUN": extraction_run,
            "TDSC_E2_EVAL_RUN": evaluator_run,
            "TDSC_E2_EVAL_TIMEOUT": str(EVALUATOR_TIMEOUT_SEC),
            "TDSC_E2_NTEST": str(EXPECTED_IMAGES),
            "TDSC_E2_WBITS": str(int(args.w_bits)),
        })
        if args.integer_model_dir:
            evaluator_env["TDSC_INTEGER_MODEL_DIR"] = os.path.abspath(
                args.integer_model_dir)
            evaluator_env["TDSC_INTEGER_MODEL_ARRAYS_SHA256"] = (
                args.integer_model_arrays_sha256.lower())
            evaluator_env["TDSC_INTEGER_MODEL_META_SHA256"] = (
                args.integer_model_meta_sha256.lower())
        evaluator_command = [
            "nice", "-n", "10", "taskset", "-c", cores,
            "prlimit", "--as=%d" % MEMORY_LIMIT_BYTES,
            "/usr/bin/time", "-v", python, "scripts/run_e2_evaluator.py"]
        evaluator_scan = scan(repo)
        receipt["events"].append({
            "kind": "evaluator_only_scan", "scan": evaluator_scan})
        evaluator_scan_failure = scan_failure(
            evaluator_scan, expected_head=current_head)
        if evaluator_scan_failure:
            receipt["status"] = "evaluator_only_prelaunch_refused"
            receipt["infrastructure_failure"] = True
            receipt["failure_cause"] = evaluator_scan_failure
            receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
            receipt["stage_outcomes"].append(receipt["outcome_class"])
            write_receipt(receipt_path, receipt)
            return 2
        evaluator_stdout = os.path.join(logs, evaluator_run + ".log")
        evaluator_stderr = os.path.join(logs, evaluator_run + ".time.log")
        evaluator_start = utc_now()
        evaluator_launch = launch(
            repo, evaluator_command, evaluator_env, evaluator_stdout,
            evaluator_stderr, EVALUATOR_TIMEOUT_SEC + WRAPPER_TIMEOUT_MARGIN_SEC)
        evaluator_result = os.path.join(evaluator_dir, "result.json")
        receipt["events"].append(stage_event(
            "evaluator_only", evaluator_start, evaluator_launch,
            evaluator_command, evaluator_env, evaluator_result))
        evaluator_data, evaluator_parse_error = completed_stage_json(
            evaluator_launch, evaluator_result)
        if evaluator_data is None:
            outcome = "d_time_box_or_unresolved_failure"
            successful = None
            checks = None
            infrastructure, cause = classify_failed_stage(
                evaluator_launch, evaluator_stderr)
            receipt["infrastructure_failure"] = infrastructure
            receipt["failure_cause"] = (
                "result JSON parse failure: %s" % evaluator_parse_error
                if evaluator_parse_error else cause)
        else:
            outcome, successful, checks = classify_structural(
                evaluator_data, architecture)
            receipt["infrastructure_failure"] = False
            if outcome == "d_time_box_or_unresolved_failure":
                receipt["failure_cause"] = structural_failure_cause(checks)
        receipt["structural_records_successful"] = successful
        receipt["structural_checks"] = checks
        receipt["evaluator_run"] = evaluator_run
        verifier_scan = scan(repo)
        receipt["events"].append({
            "kind": "verifier_scan", "scan": verifier_scan})
        verifier_scan_failure = scan_failure(
            verifier_scan, expected_head=current_head)
        if verifier_scan_failure:
            receipt["status"] = "verifier_prelaunch_refused"
            receipt["infrastructure_failure"] = True
            receipt["failure_cause"] = verifier_scan_failure
            receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
            receipt["stage_outcomes"].append(receipt["outcome_class"])
            write_receipt(receipt_path, receipt)
            return 2
        verifier_start, verifier_launch, verifier_data, verifier_parse_error, \
            verifier_path, verifier_stderr, verifier_command = run_verifier(
                repo, python, architecture, extraction_result,
                evaluator_result, cores, base_env, logs, verifier_run,
                run_binding)
        receipt["events"].append(stage_event(
            "verifier", verifier_start, verifier_launch, verifier_command,
            base_env, verifier_path))
        verifier_valid = verifier_agrees(
            verifier_launch, verifier_data, verifier_parse_error, outcome)
        verifier_pass = bool(
            verifier_valid and verifier_data.get("pass") is True)
        if not verifier_valid:
            outcome = "d_time_box_or_unresolved_failure"
            verifier_failure = (
                "verifier JSON parse failure: %s" % verifier_parse_error
                if verifier_parse_error else verifier_data
                if verifier_data is not None
                else classify_failed_stage(verifier_launch, verifier_stderr)[1])
            receipt["verifier_failure"] = verifier_failure
            receipt.setdefault("failure_cause", verifier_failure)
        receipt["status"] = (
            "complete" if outcome == "b_strict_structural_full"
            else "structural_limitation" if outcome ==
            "c_structural_partial_tied_classes" else "evaluator_only_failed")
        receipt["outcome_class"] = outcome
        receipt["stage_outcomes"].append(outcome)
        receipt["verifier"] = verifier_data
        write_receipt(receipt_path, receipt)
        return 0 if verifier_pass and outcome == "b_strict_structural_full" else 1

    completion_env = base_env.copy()
    completion_env.update(binding_environment)
    completion_env.update({
        "TDSC_MODEL_ARCH": architecture,
        "TDSC_CLASS_RUN": completion_run,
        "TDSC_CLASS_SOURCE": extraction_run,
        "TDSC_CLASS_ATTACK_SEED": "20260923",
        "TDSC_CLASS_ORACLE_SEED": "20260925",
        "TDSC_CLASS_WBITS": str(int(args.w_bits)),
        "TDSC_CLASS_NTEST": str(EXPECTED_IMAGES),
        "TDSC_CLASS_SEARCH": "256", "TDSC_CLASS_COVER": "2",
        "TDSC_CLASS_SREPEATS": "2",
        "TDSC_CLASS_VALUES": completion_controls,
        "TDSC_CLASS_REPLY_BITS": str(int(args.reply_bits)),
        "TDSC_TIED_AGGREGATE_CARRIERS": str(int(aggregate_carriers)),
        "TDSC_EXPECTED_DEAD_CHANNELS_JSON": json.dumps(
            dead_channels, sort_keys=True, separators=(",", ":")),
        "TDSC_EXPECTED_OMISSION_LEDGER_JSON": json.dumps(
            omission_metadata, sort_keys=True, separators=(",", ":")),
        "TDSC_CLASS_TRACE": "1", "TDSC_CLASS_SKIP_EVAL": "0",
        "TDSC_CLASS_ATTACK_TIMEOUT": str(completion_attacker_timeout),
        "TDSC_CLASS_EVAL_TIMEOUT": str(completion_evaluator_timeout),
        "TDSC_FORCE_CONTAMINATED_PLAN": (
            "1" if args.force_contaminated_plan else "0"),
    })
    if args.integer_model_dir:
        completion_env["TDSC_INTEGER_MODEL_DIR"] = os.path.abspath(
            args.integer_model_dir)
        completion_env["TDSC_INTEGER_MODEL_ARRAYS_SHA256"] = (
            args.integer_model_arrays_sha256.lower())
        completion_env["TDSC_INTEGER_MODEL_META_SHA256"] = (
            args.integer_model_meta_sha256.lower())
    completion_command = [
        "nice", "-n", "10", "taskset", "-c", cores,
        "prlimit", "--as=%d" % MEMORY_LIMIT_BYTES,
        "/usr/bin/time", "-v", python, "scripts/run_completion.py"]
    completion_scan = scan(repo)
    receipt["events"].append({"kind": "completion_scan", "scan": completion_scan})
    completion_scan_failure = scan_failure(
        completion_scan, expected_head=current_head)
    if completion_scan_failure:
        receipt["status"] = "completion_prelaunch_refused"
        receipt["infrastructure_failure"] = True
        receipt["failure_cause"] = completion_scan_failure
        receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
        receipt["stage_outcomes"].append(receipt["outcome_class"])
        write_receipt(receipt_path, receipt)
        return 2
    completion_stdout = os.path.join(logs, completion_run + ".log")
    completion_stderr = os.path.join(logs, completion_run + ".time.log")
    completion_start = utc_now()
    completion_launch = launch(
        repo, completion_command, completion_env, completion_stdout,
        completion_stderr,
        completion_attacker_timeout + completion_evaluator_timeout
        + WRAPPER_TIMEOUT_MARGIN_SEC)
    completion_result = os.path.join(completion_dir, "result.json")
    receipt["events"].append(stage_event(
        "completion", completion_start, completion_launch, completion_command,
        completion_env, completion_result))
    completion_data, completion_parse_error = completed_stage_json(
        completion_launch, completion_result)
    if completion_data is None:
        outcome = "d_time_box_or_unresolved_failure"
        successful = None
        checks = None
        infrastructure, cause = classify_failed_stage(
            completion_launch, completion_stderr)
        receipt["infrastructure_failure"] = infrastructure
        receipt["failure_cause"] = (
            "result JSON parse failure: %s" % completion_parse_error
            if completion_parse_error else cause)
    else:
        outcome, successful, checks = classify_structural(
            completion_data, architecture, require_closure=True)
        acceptance_checks = completion_acceptance_checks(
            completion_data, args.reply_bits)
        checks.update(acceptance_checks)
        receipt["completion_acceptance_checks"] = acceptance_checks
        if acceptance_checks and not all(acceptance_checks.values()):
            outcome = "d_time_box_or_unresolved_failure"
        receipt["infrastructure_failure"] = False
        if outcome == "d_time_box_or_unresolved_failure":
            layer, cause = failure_details(completion_data)
            receipt["failure_layer"] = layer
            receipt["failure_cause"] = (
                cause if cause is not None else structural_failure_cause(checks))
    receipt["structural_records_successful"] = successful
    receipt["structural_checks"] = checks
    verifier_data = None
    verifier_pass = False
    if completion_data is not None:
        verifier_scan = scan(repo)
        receipt["events"].append({
            "kind": "verifier_scan", "scan": verifier_scan})
        verifier_scan_failure = scan_failure(
            verifier_scan, expected_head=current_head)
        if verifier_scan_failure:
            receipt["status"] = "verifier_prelaunch_refused"
            receipt["infrastructure_failure"] = True
            receipt["failure_cause"] = verifier_scan_failure
            receipt["outcome_class"] = "d_time_box_or_unresolved_failure"
            receipt["stage_outcomes"].append(receipt["outcome_class"])
            write_receipt(receipt_path, receipt)
            return 2
        verifier_start, verifier_launch, verifier_data, verifier_parse_error, \
            verifier_path, verifier_stderr, verifier_command = run_verifier(
                repo, python, architecture, extraction_result,
                completion_result, cores, base_env, logs, verifier_run,
                run_binding)
        receipt["events"].append(stage_event(
            "verifier", verifier_start, verifier_launch, verifier_command,
            base_env, verifier_path))
        verifier_valid = verifier_agrees(
            verifier_launch, verifier_data, verifier_parse_error, outcome)
        verifier_pass = bool(
            verifier_valid and verifier_data.get("pass") is True)
        if not verifier_valid:
            outcome = "d_time_box_or_unresolved_failure"
            verifier_failure = (
                "verifier JSON parse failure: %s" % verifier_parse_error
                if verifier_parse_error else verifier_data
                if verifier_data is not None
                else classify_failed_stage(verifier_launch, verifier_stderr)[1])
            receipt["verifier_failure"] = verifier_failure
            receipt.setdefault("failure_cause", verifier_failure)
    receipt["status"] = (
        "complete" if outcome == "b_strict_structural_full"
        else "structural_limitation" if outcome ==
        "c_structural_partial_tied_classes" else "completion_failed")
    receipt["outcome_class"] = outcome
    receipt["stage_outcomes"].append(outcome)
    receipt["verifier"] = verifier_data
    write_receipt(receipt_path, receipt)
    return 0 if verifier_pass and outcome == "b_strict_structural_full" else 1


if __name__ == "__main__":
    raise SystemExit(main())
