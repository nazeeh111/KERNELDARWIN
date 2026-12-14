"""Actual NumPy CPU experiments for testing the evidence and learning path.

These are never presented as CUDA optimizations or GPU-training evidence.
The intervention changes NumPy row batch size, not a GPU launch parameter.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import time

from .engine import new_record
from .hypotheses import diagnose
from .statistics import compare_paired, summarize


def reference(family,x,eps):
    import numpy as np
    # Higher precision independent reference then cast to declared output dtype.
    value=x.astype(np.float64)
    if family=='sum':out=value.sum(axis=1)
    elif family=='softmax':
        e=np.exp(value-value.max(axis=1,keepdims=True));out=e/e.sum(axis=1,keepdims=True)
    elif family=='layernorm':
        mean=value.mean(axis=1,keepdims=True);diff=value-mean
        out=diff/np.sqrt((diff*diff).mean(axis=1,keepdims=True)+eps)
    elif family=='fused':out=np.maximum(value*1.5+.25,0)
    else:raise ValueError('Unsupported family')
    return out.astype(x.dtype)


def batched(family,x,eps,batch):
    import numpy as np
    out=np.empty(x.shape[0] if family=='sum' else x.shape,dtype=x.dtype)
    for start in range(0,x.shape[0],batch):
        value=x[start:start+batch].astype(np.float32)
        if family=='sum':part=value.sum(axis=1)
        elif family=='softmax':
            e=np.exp(value-value.max(axis=1,keepdims=True));part=e/e.sum(axis=1,keepdims=True)
        elif family=='layernorm':
            diff=value-value.mean(axis=1,keepdims=True);part=diff/np.sqrt((diff*diff).mean(axis=1,keepdims=True)+eps)
        elif family=='fused':part=np.maximum(value*1.5+.25,0)
        else:raise ValueError('Unsupported family')
        out[start:start+batch]=part
    return out


def time_pairs(a,b,repeats,seed):
    for _ in range(5):a();b()
    rng=random.Random(seed);left=[];right=[]
    for _ in range(repeats):
        order=[0,1];rng.shuffle(order);times={}
        for which in order:
            start=time.perf_counter_ns();output=(a if which==0 else b)();times[which]=(time.perf_counter_ns()-start)/1000
            del output
        left.append(times[0]);right.append(times[1])
    return left,right


_PATTERNS = ("random", "zero", "constant", "large", "ramp", "full_shape_random")


def protocol(spec, batches, repeats):
    """Bound both measurement and replay before constructing any arrays."""
    from pathlib import Path

    spec.validate()
    if spec.dtype == "bfloat16":
        raise ValueError("NumPy CPU control supports float32/float16 only")
    if type(repeats) is not int or not 20 <= repeats <= 1000:
        raise ValueError("CPU controls require 20..1000 pairs")
    elements = spec.shape[0] * spec.shape[1] * spec.stride
    if elements > 100_000_000:
        raise ValueError("CPU control input exceeds the element budget")
    if (not isinstance(batches, (list, tuple)) or not 1 <= len(batches) <= 64
            or any(type(n) is not int or not 1 <= n <= 2**31 - 1 for n in batches)
            or len(set(batches)) != len(batches)):
        raise ValueError("Expected 1..64 distinct positive row batch sizes")
    if elements * len(batches) > 300_000_000:
        raise ValueError("CPU control exceeds the aggregate candidate element budget")
    tolerance = .03 if spec.dtype == "float16" else .0002
    return {
        "version": 1, "generator": "numpy.Generator(PCG64)", "batches": list(batches),
        "repeats": repeats, "atol": tolerance, "rtol": tolerance,
        # Include every input, numerical check and timing helper in this file.
        "control_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _seeds(root):
    """Use the same case inputs for every candidate and a disjoint holdout."""
    import numpy as np

    seeds = {"full_shape_random": root}
    for tag, name in enumerate((*_PATTERNS[:-1], "confirmation"), 1):
        # Derive distinct streams from the root, independent of search order.
        # Keep generated seeds exactly representable in the JSON reader.
        seed = int(np.random.SeedSequence([tag, root]).generate_state(1, np.uint64)[0]) % (1 << 52)
        while seed in seeds.values() or root <= seed <= root + 7001:
            seed += 1
        seeds[name] = seed
    return seeds


def _draw(spec, pattern, seed):
    import numpy as np

    rows, columns = spec.shape
    if pattern not in ("full_shape_random", "confirmation"):
        rows = min(rows, 17)
    rng = np.random.Generator(np.random.PCG64(seed))
    values = rng.normal(size=(rows, columns * spec.stride)).astype(spec.dtype)[:, ::spec.stride]
    if pattern == "zero":
        values.fill(0)
    elif pattern == "constant":
        values.fill(3.25)
    elif pattern == "large":
        values *= 20
    elif pattern == "ramp":
        values[:] = np.linspace(-4, 4, columns)
    values.flags.writeable = False
    return values


def _strides(values):
    return [v // values.itemsize for v in values.strides]


def _digest(values):
    import numpy as np

    # Hash logical values in row-major order, excluding padding between columns.
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def _check(spec, batch, settings, values, pattern, seed):
    import numpy as np

    before = _digest(values)
    expected = reference(spec.family, values, spec.eps)
    actual = batched(spec.family, values, spec.eps, batch)
    # allclose permits broadcasting, so check the output contract separately.
    checks = {
        "shape": actual.shape == expected.shape,
        "dtype": actual.dtype == expected.dtype == values.dtype,
        "fresh_storage": not np.shares_memory(actual, values),
        "input_unchanged": _digest(values) == before,
        "finite": bool(np.isfinite(actual).all() and np.isfinite(expected).all()),
    }
    comparable = checks["shape"] and checks["finite"]
    error = float(np.max(np.abs(actual.astype(float) - expected.astype(float)))) if comparable else None
    checks["within_tolerance"] = bool(comparable and np.allclose(
        actual, expected, atol=settings["atol"], rtol=settings["rtol"]))
    return {
        "pattern": pattern, "seed": seed, "shape": list(values.shape), "dtype": str(values.dtype),
        "actual_strides": _strides(values), "input_sha256": before, "checks": checks,
        "max_abs_error": error, "passed": all(checks.values()),
    }


def discovery(spec, batch, settings, full):
    seeds = _seeds(spec.seed)
    tests = [
        _check(spec, batch, settings, full if name == "full_shape_random" else _draw(spec, name, seeds[name]),
               name, seeds[name])
        for name in _PATTERNS
    ]
    return {
        "passed": all(test["passed"] for test in tests),
        "tests": tests,
        "max_abs_error": max((t["max_abs_error"] for t in tests if t["max_abs_error"] is not None), default=None),
        "independent_float64_reference": True,
    }


def confirmation(spec, batch, settings):
    seed = _seeds(spec.seed)["confirmation"]
    values = _draw(spec, "confirmation", seed)
    check = _check(spec, batch, settings, values, "confirmation", seed)
    return values, {
        "seed": seed, "actual_strides": _strides(values), "correctness": check,
        "correctness_passed": check["passed"],
    }


def select(experiments):
    eligible = (e for e in experiments if e["correctness"]["passed"] and e["timing"]["comparison"]["accepted"])
    return max(eligible, key=lambda e: e["timing"]["comparison"]["ci_low"], default=None)


def measured_pair(left, right, seed):
    return {
        "baseline_us": left, "candidate_us": right, "summary": summarize(right),
        "comparison": compare_paired(left, right, seed=seed),
        "samples_sha256": hashlib.sha256(json.dumps([left, right], allow_nan=False).encode()).hexdigest(),
    }


def run_control(spec, *, repeats=40, batches=(32, 128, 512)):
    """Measure NumPy controls with replayable correctness and independent confirmation."""
    import numpy as np

    from .promotion import cpu_reference_identity, evidence_identity

    settings = protocol(spec, batches, repeats)
    start = time.monotonic()
    source, digest = cpu_reference_identity()
    record = new_record(spec, "cpu_control", {
        "kind": "cpu", "name": platform.machine(), "processor": platform.processor(),
    })
    record["environment"]["numpy"] = np.__version__
    record["provenance"].update(source_sha256=digest, cpu_protocol=settings)
    full = _draw(spec, "full_shape_random", spec.seed)
    record["workload"]["actual_strides"] = _strides(full)

    def baseline():
        return reference(spec.family, full, spec.eps)

    samples, _ = time_pairs(baseline, baseline, repeats, spec.seed)
    record["baseline"] = {
        "name": "numpy_float64_reference", "samples_us": samples, "summary": summarize(samples),
        "input_sha256": _digest(full),
    }
    record["hypotheses"] = diagnose(spec.to_dict(), record["baseline"], record["device"])
    record["selection"] = {
        "method": "exhaustive_cpu_control",
        "note": "block_size is rows per NumPy batch. num_warps is unused. Never transfer this CPU policy to CUDA.",
    }
    for index, batch in enumerate(settings["batches"]):
        exp_start = time.monotonic()
        checks = discovery(spec, batch, settings, full)
        experiment = {
            "id": f"cpu-{batch}", "parent_id": None, "config": {"block_size": batch, "num_warps": 1},
            "intervention": "numpy_row_batch", "status": "rejected" if checks["passed"] else "invalid",
            "correctness": checks, "source": source.copy(), "compile_us": 0,
            "safety": {"status": "not_applicable", "reason": "CPU NumPy control"},
        }
        if checks["passed"]:
            left, right = time_pairs(
                baseline, lambda batch=batch: batched(spec.family, full, spec.eps, batch),
                repeats, spec.seed + index + 10)
            experiment["timing"] = measured_pair(left, right, spec.seed + index)
        experiment["cost_seconds"] = time.monotonic() - exp_start
        record["experiments"].append(experiment)

    best = select(record["experiments"])
    if best:
        batch = best["config"]["block_size"]
        holdout, check = confirmation(spec, batch, settings)
        best["confirmation"] = check
        if check["correctness_passed"]:
            left, right = time_pairs(
                lambda: reference(spec.family, holdout, spec.eps),
                lambda: batched(spec.family, holdout, spec.eps, batch),
                repeats, spec.seed + 7001)
            check.update(measured_pair(left, right, spec.seed + 7001))
            if check["comparison"]["accepted"]:
                best["status"] = "accepted"
                record["winner_id"] = best["id"]
        else:
            best["status"] = "invalid"

    record["status"] = "accepted" if record["winner_id"] else "no_improvement"
    record["diagnosis"] = {
        "summary": "Measured CPU control: NumPy row batching compared with an independent higher-precision reference. This is not a GPU benchmark.",
        "limitations": [
            "These CPU measurements cannot establish GPU optimization gains or selector transfer.",
            "Reference float64 and candidate float32 intermediates are compared at the declared tolerances.",
            "These finite checks cover the recorded cases only. No hardware counters or GPU trace available.",
        ],
    }
    record["budget"] = {
        "max_candidates": len(settings["batches"]), "used_candidates": len(record["experiments"]),
        "wall_seconds": time.monotonic() - start,
    }
    for experiment in record["experiments"]:
        for phase in ("timing", "confirmation"):
            if phase in experiment:
                experiment[phase]["evidence_identity"] = evidence_identity(record, experiment)
    return record
