"""Check a measured CPU control without measuring new timings or running saved source."""
from __future__ import annotations

import hashlib
import json

from . import control
from .promotion import cpu_reference_identity, evidence_identity
from .records import WorkloadSpec, snapshot_record, validate_record
from .statistics import summarize


def _same(actual, expected, label):
    # bool, integer and floating-point claims must retain their JSON types.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError(f"{label} differs from the reproduced CPU control")


def _sample_vector(values, repeats, label):
    if not isinstance(values, list) or len(values) != repeats:
        raise ValueError(f"{label} needs exactly {repeats} samples")
    return values


def _pair(phase, repeats, seed, label):
    left = _sample_vector(phase.get("baseline_us"), repeats, label)
    right = _sample_vector(phase.get("candidate_us"), repeats, label)
    return control.measured_pair(left, right, seed)


def replay_control(record):
    """Detach a record, rerun numerical cases and recalculate its recorded decisions."""
    record = snapshot_record(record)
    try:
        return _replay(record)
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f"Malformed CPU control: {exc}") from exc


def _replay(record):
    import numpy as np

    if record["evidence_kind"] != "cpu_control":
        raise ValueError("Replay requires a NumPy CPU control")
    provenance = record["provenance"]
    saved = provenance.get("cpu_protocol")
    if not isinstance(saved, dict) or saved.get("version") != 1:
        raise ValueError("No supported input recipe. Inspect older CPU evidence with kd show --historical-cpu")
    selection = record.get("selection")
    if not isinstance(selection, dict) or selection.get("method") != "exhaustive_cpu_control":
        raise ValueError("CPU selection method must be exhaustive_cpu_control")
    validate_record(record)
    spec = WorkloadSpec.from_dict(record["workload"])
    batches, repeats = saved["batches"], saved["repeats"]
    settings = control.protocol(spec, batches, repeats)
    _same(saved, settings, "Input protocol or control source")
    _same(record["environment"]["numpy"], np.__version__, "NumPy version")
    _same(record["budget"]["max_candidates"], len(batches), "Candidate budget")
    _same(record["budget"]["used_candidates"], len(batches), "Attempt count")
    _same(len(record["experiments"]), len(batches), "Experiment count")
    source, digest = cpu_reference_identity()
    _same(provenance["source_sha256"], digest, "CPU source")
    _same(provenance["gpu_execution"], False, "Execution kind")
    _same(provenance["timing_mode"], "host_cpu", "Timing mode")
    _same(provenance["measurement"], "perf_counter_ns", "Clock")
    full = control._draw(spec, "full_shape_random", spec.seed)
    _same(record["workload"]["actual_strides"], control._strides(full), "Workload strides")
    samples = _sample_vector(record["baseline"]["samples_us"], repeats, "Baseline")
    _same(record["baseline"], {
        "name": "numpy_float64_reference", "samples_us": samples,
        "summary": summarize(samples), "input_sha256": control._digest(full),
    }, "Baseline input or summary")

    attempts = []
    pairs = 0
    for index, (batch, exp) in enumerate(zip(batches, record["experiments"], strict=True)):
        name = f"cpu-{batch}"
        _same(exp["id"], name, "Batch identifier")
        _same(exp["config"], {"block_size": batch, "num_warps": 1}, name + " configuration")
        _same(exp["intervention"], "numpy_row_batch", name + " intervention")
        _same(exp["source"], source, name + " source")
        checks = control.discovery(spec, batch, settings, full)
        _same(exp["correctness"], checks, name + " numerical checks")
        if checks["passed"]:
            timing = _pair(exp["timing"], repeats, spec.seed + index, name)
            timing["evidence_identity"] = evidence_identity(record, exp)
            _same(exp["timing"], timing, name + " paired discovery")
            pairs += repeats
        elif "timing" in exp:
            raise ValueError(f"{name} has timings despite invalid discovery output")
        attempts.append({
            "id": name, "cases": len(checks["tests"]), "correct": checks["passed"],
            "max_abs_error": checks["max_abs_error"],
            "discovery_gate": timing["comparison"]["accepted"] if checks["passed"] else None,
        })

    # All discovery inputs, decisions and raw sample statistics now match.
    best = control.select(record["experiments"])
    winner, holdout = None, None
    for batch, exp in zip(batches, record["experiments"], strict=True):
        name = exp["id"]
        status = "rejected" if exp["correctness"]["passed"] else "invalid"
        if exp is best:
            _, check = control.confirmation(spec, batch, settings)
            if check["correctness_passed"]:
                check.update(_pair(exp["confirmation"], repeats, spec.seed + 7001, name + " confirmation"))
                pairs += repeats
                if check["comparison"]["accepted"]:
                    status, winner = "accepted", name
            else:
                status = "invalid"
            check["evidence_identity"] = evidence_identity(record, exp)
            _same(exp["confirmation"], check, name + " confirmation")
            holdout = {
                "id": name, "seed": check["seed"], "input_sha256": check["correctness"]["input_sha256"],
                "correct": check["correctness_passed"], "max_abs_error": check["correctness"]["max_abs_error"],
                "timing_gate": check.get("comparison", {}).get("accepted"),
            }
        elif "confirmation" in exp:
            raise ValueError(f"{name} has confirmation without selection")
        _same(exp["status"], status, name + " status")
    _same(record["winner_id"], winner, "Winner")
    _same(record["status"], "accepted" if winner else "no_improvement", "Run status")
    return {
        "id": record["id"], "evidence_kind": "cpu_control", "numerical_replay_matches": True,
        "selection_method": selection["method"],
        "attempts": attempts, "confirmation": holdout, "status": record["status"], "winner_id": winner,
        "recorded_pairs_reanalyzed": pairs, "new_timings": 0, "execution_attested": False,
        "scope": "Current NumPy cases and decisions from saved pairs. No verification of timing collection or GPU performance.",
    }


def replay_file(path):
    """Admit the bounded, duplicate-strict JSON and its numerical record together."""
    from .records import read_record_file

    # read_record_file passes its private, decoded value to the validator once.
    result = {}

    def validate_and_replay(record):
        result.update(replay_control(record))

    _, raw = read_record_file(path, validator=validate_and_replay, with_bytes=True)
    return {**result, "record_sha256": hashlib.sha256(raw).hexdigest()}
