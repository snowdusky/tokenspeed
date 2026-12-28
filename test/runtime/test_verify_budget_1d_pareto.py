"""Pure-Python contracts for split verification calibration."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"


def _load(name: str, relative: str):
    path = PYTHON_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


calibration = _load(
    "verify_calibration_for_1d_tests",
    "tokenspeed/runtime/execution/drafter/verify_calibration.py",
)


class CalibrationTests(unittest.TestCase):
    def profiles(self):
        target = calibration.TargetVerifyCalibration.measure(
            min_context=1,
            max_context=100,
            verify_width=6,
            variant="sharded",
            index_cols=2,
            target_samples={6: [3.0, 2.0, 4.0], 12: [5.0, 5.0, 7.0]},
            minimum_samples=2,
        )
        draft = calibration.DraftVerifyCalibration.measure(
            verify_width=6,
            draft_samples={1: [1.0, 3.0], 2: [2.0, 4.0]},
            minimum_samples=2,
        )
        return target, draft

    def test_profiles_measure_and_helpers(self):
        target, draft = self.profiles()
        self.assertEqual(target.cost_map(), {6: 3.0, 12: 5.0})
        self.assertTrue(target.covers(min_context=10, max_context=90))
        self.assertTrue(target.covers(min_context=10, max_context=90, variant="sharded"))
        self.assertFalse(target.covers(min_context=10, max_context=90, variant="default"))
        self.assertEqual(draft.cost_for(2), 3.0)
        self.assertIsNone(draft.cost_for(8))

    def test_split_cache_round_trip_corruption_overlap_and_identity_miss(self):
        target, draft = self.profiles()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cache = calibration.SplitVerifyCalibrationCache(path, identity={"m": 1})
            cache.save((target,), draft)
            self.assertEqual(cache.load(), ((target,), draft))

            cache.path.write_text("not json")
            self.assertIsNone(cache.load())
            cache.save((target,), draft)
            raw = json.loads(cache.path.read_text())
            raw["identity_sha256"] = "wrong"
            cache.path.write_text(json.dumps(raw))
            self.assertIsNone(cache.load())

            other = calibration.TargetVerifyCalibration(
                50, 150, 6, "sharded", 2, ((6, 3.0),), 2
            )
            with self.assertRaises(ValueError):
                cache.save((target, other), draft)

            mismatched = calibration.TargetVerifyCalibration(
                200, 300, 5, "other", 2, ((6, 3.0),), 2
            )
            with self.assertRaises(ValueError):
                cache.save((target, mismatched), draft)

            mismatch = calibration.SplitVerifyCalibrationCache(path, identity={"m": 2})
            self.assertIsNone(mismatch.load())


if __name__ == "__main__":
    unittest.main()
