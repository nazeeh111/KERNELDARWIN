"""Real NumPy calculations. Synthetic timings only drive deterministic selection tests."""
import copy
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kerneldarwin import control
from kerneldarwin.cli import main
from kerneldarwin.cpu_replay import replay_control
from kerneldarwin.records import ExperimentStore, WorkloadSpec


def measurements(first, second, repeats, seed, *, improvement=True):
    first()
    second()
    return [10.0] * repeats, [2.0 if improvement else 12.0] * repeats


@unittest.skipUnless(importlib.util.find_spec("numpy"), "install .[control] for NumPy")
class ReplayTests(unittest.TestCase):
    def run_fixture(self, batches=(1, 4), *, improvement=True):
        with patch.object(control, "time_pairs", side_effect=lambda *args: measurements(*args, improvement=improvement)):
            return control.run_control(
                WorkloadSpec("softmax", (19, 17), seed=13, stride=2), repeats=20, batches=batches)

    def test_confirmation_is_exactly_recoverable_without_discovery_calls(self):
        import numpy as np

        inputs = []
        for batches in ((1,), (1, 4), (4, 1)):
            record = self.run_fixture(batches)
            check = record["experiments"][0]["confirmation"]
            expected = np.random.Generator(np.random.PCG64(check["seed"])).normal(
                size=(19, 34)).astype("float32")[:, ::2]
            digest = hashlib.sha256(expected.tobytes()).hexdigest()
            self.assertEqual(check["correctness"]["input_sha256"], digest)
            self.assertEqual(check["actual_strides"], [34, 2])
            inputs.append(digest)
            for exp in record["experiments"]:
                cases = exp["correctness"]["tests"]
                self.assertEqual(len(cases), 6)
                self.assertNotIn(check["seed"], {case["seed"] for case in cases})
                self.assertNotIn(digest, {case["input_sha256"] for case in cases})
                self.assertEqual([case["input_sha256"] for case in cases],
                                 [case["input_sha256"] for case in record["experiments"][0]["correctness"]["tests"]])
        self.assertEqual(len(set(inputs)), 1)

    def test_full_shape_included_in_discovery_maximum(self):
        import numpy as np
        batched = control.batched

        def displaced(family, values, eps, batch):
            result = batched(family, values, eps, batch)
            if len(values) == 19:
                result.flat[0] += np.float32(.0001)
            return result

        with patch.object(control, "batched", displaced):
            record = self.run_fixture()
            check = record["experiments"][0]["correctness"]
            self.assertGreater(check["max_abs_error"], .00009)
            self.assertEqual(check["max_abs_error"], check["tests"][-1]["max_abs_error"])
            self.assertTrue(replay_control(record)["numerical_replay_matches"])

    def test_broadcastable_shape_or_wrong_dtype_cannot_pass(self):
        import numpy as np
        batched = control.batched

        for change in ("shape", "dtype"):
            def wrong(family, values, eps, batch, change=change):
                result = batched(family, values, eps, batch)
                return result[None, ...] if change == "shape" else result.astype(np.float64)

            with self.subTest(change=change), patch.object(control, "batched", wrong):
                record = self.run_fixture()
                first = record["experiments"][0]
                self.assertFalse(first["correctness"]["passed"])
                self.assertFalse(first["correctness"]["tests"][0]["checks"][change])
                self.assertNotIn("timing", first)
                self.assertEqual(replay_control(record)["recorded_pairs_reanalyzed"], 0)

    def test_positive_and_negative_replay_without_retiming_or_modification(self):
        for selected in (True, False):
            record = self.run_fixture(improvement=selected)
            saved = copy.deepcopy(record)
            with self.subTest(selected=selected), patch.object(control, "time_pairs") as timer:
                result = replay_control(record)
                timer.assert_not_called()
                self.assertEqual(record, saved)
                self.assertEqual(result["new_timings"], 0)
                self.assertFalse(result["execution_attested"])
                self.assertEqual(result["winner_id"], "cpu-1" if selected else None)
                self.assertEqual(result["recorded_pairs_reanalyzed"], 60 if selected else 40)
                self.assertEqual(result["confirmation"] is not None, selected)
                self.assertEqual(result["status"], "accepted" if selected else "no_improvement")

    def test_selection_method_is_required_for_positive_and_negative_results(self):
        for selected in (True, False):
            record = self.run_fixture(improvement=selected)
            record["selection"]["note"] = "Human explanation only"
            self.assertEqual(replay_control(record)["selection_method"], "exhaustive_cpu_control")
            for selection in (None, {}, {"method": "first_passing"}, {"method": True}):
                changed = copy.deepcopy(record)
                if selection is None:
                    del changed["selection"]
                else:
                    changed["selection"] = selection
                with self.subTest(selected=selected, selection=selection), patch.object(control, "_draw") as draw:
                    with self.assertRaisesRegex(ValueError, "selection method"):
                        replay_control(changed)
                    draw.assert_not_called()

    def test_replay_rejects_changed_cases_and_negative_claims(self):
        saved = self.run_fixture(improvement=False)
        for change in ("digest", "seed", "omitted", "tolerance", "runtime", "status", "ratio", "samples", "source"):
            record = copy.deepcopy(saved)
            exp = record["experiments"][1]
            cases = exp["correctness"]["tests"]
            if change == "digest":
                cases[-1]["input_sha256"] = "0" * 64
            elif change == "seed":
                cases[0]["seed"] += 1
            elif change == "omitted":
                cases.pop()
            elif change == "tolerance":
                record["provenance"]["cpu_protocol"]["rtol"] = 1
            elif change == "runtime":
                record["environment"]["numpy"] = "different"
            elif change == "status":
                exp["status"] = "invalid"
            elif change == "ratio":
                exp["timing"]["comparison"]["speedup"] = 2
            elif change == "samples":
                exp["timing"]["candidate_us"][0] += 1
            else:
                exp["source"]["candidate"] += "changed"
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay_control(record)

    def test_replay_rejects_absent_confirmation_and_excessive_inputs(self):
        record = self.run_fixture()
        best = record["experiments"][0]
        best.pop("confirmation")
        best["status"] = "rejected"
        record.update(status="no_improvement", winner_id=None)
        with self.assertRaisesRegex(ValueError, "confirmation"):
            replay_control(record)
        record = self.run_fixture(improvement=False)
        record["workload"]["shape"] = [100_000_001, 1]
        with patch.object(control, "_draw") as draw, self.assertRaisesRegex(ValueError, "budget"):
            replay_control(record)
        draw.assert_not_called()

    def test_cli_identifies_its_input_and_reports_both_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            for selected in (True, False):
                path = ExperimentStore(folder).save(self.run_fixture(improvement=selected))
                before = path.read_bytes()
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(["replay-control", str(path)]), 0)
                result = json.loads(out.getvalue())
                self.assertEqual(result["record_sha256"], hashlib.sha256(before).hexdigest())
                self.assertEqual(result["status"], "accepted" if selected else "no_improvement")
                self.assertEqual(path.read_bytes(), before)


class HistoricalViewTests(unittest.TestCase):
    def test_unmodified_accepted_archive_is_readable_outside_current_promotion(self):
        root = Path(__file__).resolve().parents[1] / "evidence/cpu-2026-10-26/records"
        path = root / "1667064a503b487eb7d34c49c451f7a5.json"
        data = path.read_bytes()
        out, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(errors):
            self.assertEqual(main(["show", "--historical-cpu", str(path)]), 0)
            self.assertEqual(main(["validate", str(path)]), 1)
        viewed = json.loads(out.getvalue())
        self.assertEqual(viewed["record"], json.loads(data))
        self.assertEqual(viewed["admission"], "historical_cpu_only")
        self.assertFalse(viewed["current_promotion_checked"])
        self.assertFalse(viewed["numerical_replay_performed"])
        self.assertFalse(viewed["execution_attested"])
        self.assertEqual(path.read_bytes(), data)
