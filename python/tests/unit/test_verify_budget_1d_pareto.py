"""Pure-Python contracts for 1D additive verification budgeting."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PYTHON_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    path = PYTHON_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


budget = _load(
    "verify_budget_for_1d_tests",
    "tokenspeed/runtime/execution/drafter/verify_budget.py",
)
calibration = _load(
    "verify_calibration_for_1d_tests",
    "tokenspeed/runtime/execution/drafter/verify_calibration.py",
)


class VerifyBudgetAdditiveTests(unittest.TestCase):
    def test_uniform_batches_width_four_and_six(self):
        scores4 = [[10.0, 10.0, 10.0] for _ in range(2)]
        policy4 = budget.VerifyBudgetPolicy(True, 1, 4, 0.0)
        self.assertEqual(
            policy4.select_distributed_additive(
                (scores4, scores4),
                graph_batch_size=2,
                target_step_ms_by_q={2: 1.0, 4: 1.0, 6: 2.0, 8: 4.0},
                draft_step_ms=1.0,
            ),
            4,
        )

        scores6 = [[10.0] * 5 for _ in range(2)]
        policy6 = budget.VerifyBudgetPolicy(True, 1, 6, 0.0)
        self.assertEqual(
            policy6.select_distributed_additive(
                (scores6, scores6),
                graph_batch_size=2,
                target_step_ms_by_q={2: 1.0, 6: 1.0, 8: 2.0, 12: 4.0},
                draft_step_ms=1.0,
            ),
            6,
        )

    def test_full_draft_survival_curve_matches_legacy_distributed(self):
        # Regression test: every draft position j=0..W-2 must contribute its
        # cumulative survival probability, not just the terminal product.
        import math

        def logit(p: float) -> float:
            return math.log(p / (1.0 - p))

        target_ms = {12: 25.5, 16: 26.5, 20: 27.3, 30: 31.2, 40: 34.9, 48: 37.5, 60: 41.8}
        draft_ms = 3.7
        policy = budget.VerifyBudgetPolicy(True, 4, 6, 0.0)

        # High confidence (p=0.90 across all 5 drafts -> expected tau=4.69):
        # MUST verify full width Q=60, never collapse to Q<=20!
        high_scores = ([[logit(0.90)] * 5 for _ in range(10)],)
        self.assertEqual(
            policy.select_distributed_additive(
                high_scores,
                graph_batch_size=10,
                target_step_ms_by_q=target_ms,
                draft_step_ms=draft_ms,
            ),
            60,
        )
        # Exact parity with legacy select_distributed for identical total costs.
        for probs in (
            [0.90, 0.85, 0.80, 0.75, 0.70],
            [0.80, 0.65, 0.45, 0.25, 0.15],
            [0.60, 0.40, 0.20, 0.10, 0.05],
        ):
            rank_scores = ([[logit(p) for p in probs] for _ in range(10)],)
            q_add = policy.select_distributed_additive(
                rank_scores,
                graph_batch_size=10,
                target_step_ms_by_q=target_ms,
                draft_step_ms=draft_ms,
            )
            q_leg = policy.select_distributed(
                rank_scores,
                graph_batch_size=10,
                native_step_ms=target_ms[60] + draft_ms,
                adaptive_step_ms={q: c + draft_ms for q, c in target_ms.items() if q < 60},
                policy_ms=0.0,
            )
            self.assertEqual(q_add, q_leg, probs)

    def test_skewed_ep32_idle_and_light_loaded_bonus(self):
        policy = budget.VerifyBudgetPolicy(True, 1, 4, 0.0)
        rank_scores = (
            [[8.0, 8.0, 8.0] for _ in range(3)],
            [[8.0, 8.0, 8.0]],
            [],
        )
        # q=4 earns 3 anchors plus one draft on rank 0, one anchor plus three
        # drafts on rank 1, and no reward from the idle rank.
        self.assertEqual(
            policy.select_distributed_additive(
                rank_scores,
                graph_batch_size=3,
                target_step_ms_by_q={3: 1.0, 4: 1.0, 6: 5.0, 12: 20.0},
                draft_step_ms=1.0,
            ),
            4,
        )

    def test_zero_min_gain_is_pure_argmax_and_subset_bridge(self):
        scores = ([[2.0, 2.0, 2.0]],)
        policy = budget.VerifyBudgetPolicy(True, 1, 4, 0.0)
        # The lower bucket wins on rate even though it is below full width.
        self.assertEqual(
            policy.select_distributed_additive(
                scores,
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 2: 1.0, 4: 5.0},
                draft_step_ms=1.0,
                active_q_subset=(2,),
            ),
            2,
        )
        # A bridge penalty is part of the additive cost and changes the choice.
        self.assertEqual(
            policy.select_distributed_additive(
                scores,
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 2: 1.0, 4: 8.0},
                draft_step_ms=1.0,
                bridge_ms_by_q={2: 20.0},
            ),
            1,
        )
        self.assertEqual(
            policy.select_distributed_additive(
                scores,
                graph_batch_size=2,
                target_step_ms_by_q={2: 1.0, 4: 1.0},
                draft_step_ms=1.0,
            ),
            4,
        )

    def test_positive_min_gain_keeps_full_when_improvement_is_too_small(self):
        policy = budget.VerifyBudgetPolicy(True, 1, 4, 0.5)
        self.assertEqual(
            policy.select_distributed_additive(
                ([[2.0, 2.0, 2.0]],),
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 4: 1.0},
                draft_step_ms=1.0,
            ),
            4,
        )

    def test_nonfinite_feedback_falls_back_to_full_and_costs_validate(self):
        policy = budget.VerifyBudgetPolicy(True, 1, 4, 0.0)
        self.assertEqual(
            policy.select_distributed_additive(
                ([[float("nan"), 1.0, 1.0]],),
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 4: 2.0},
                draft_step_ms=1.0,
            ),
            4,
        )
        with self.assertRaises(ValueError):
            policy.select_distributed_additive(
                ([[1.0, 1.0, 1.0]],),
                graph_batch_size=1,
                target_step_ms_by_q={1: float("inf"), 4: 2.0},
                draft_step_ms=1.0,
            )

    def test_bounds_zero_reqs_oversized_table_and_nonmonotonic_costs(self):
        policy = budget.VerifyBudgetPolicy(True, 1, 4, 0.0)
        # All-idle batch (num_reqs == 0) returns full physical width safely.
        self.assertEqual(
            policy.select_distributed_additive(
                ([], []),
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 4: 2.0},
                draft_step_ms=1.0,
            ),
            4,
        )
        # Measurements above full physical width (q=5 > full=4) are never returned.
        self.assertEqual(
            policy.select_distributed_additive(
                ([[2.0, 2.0, 2.0]],),
                graph_batch_size=1,
                target_step_ms_by_q={1: 1.0, 5: 1.0},
                draft_step_ms=1.0,
            ),
            1,
        )
        self.assertEqual(
            policy.select_distributed_additive(
                ([[2.0, 2.0, 2.0]],),
                graph_batch_size=1,
                target_step_ms_by_q={5: 1.0, 8: 1.0},
                draft_step_ms=1.0,
            ),
            4,
        )
        # Measurements strictly below live bs fall back to full physical width.
        self.assertEqual(
            policy.select_distributed_additive(
                ([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]],),
                graph_batch_size=2,
                target_step_ms_by_q={1: 1.0},
                draft_step_ms=1.0,
            ),
            8,
        )
        # Non-monotonic step curve: larger Q that is faster strictly dominates.
        self.assertEqual(
            policy.select_distributed_additive(
                ([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]],),
                graph_batch_size=2,
                target_step_ms_by_q={2: 5.0, 4: 4.5, 6: 3.0, 8: 3.0},
                draft_step_ms=1.0,
            ),
            8,
        )
        # Deterministic across identical calls (rank agreement).
        scores = ([[1.5, 0.5, -0.5], [2.0, 1.0, 0.0]], [[0.5, -0.2, -1.0]])
        choices = {
            policy.select_distributed_additive(
                scores,
                graph_batch_size=2,
                target_step_ms_by_q={2: 1.5, 4: 1.8, 6: 2.5, 8: 3.8},
                draft_step_ms=0.8,
            )
            for _ in range(8)
        }
        self.assertEqual(len(choices), 1)


class ParetoTests(unittest.TestCase):
    def test_plateau_cliffs_and_protected_boundaries(self):
        costs = {30: 5.0, 32: 5.0, 48: 4.0, 50: 5.0, 60: 6.0}
        self.assertEqual(
            budget.pareto_prune_capacities(costs, protected=(32, 60)),
            (32, 48, 50, 60),
        )
        self.assertEqual(
            budget.pareto_prune_capacities(
                {30: 5.0, 32: 5.0, 48: 4.0, 50: 5.0, 60: 4.0},
                protected=(32, 60),
            ),
            (32, 60),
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

            mismatch = calibration.SplitVerifyCalibrationCache(path, identity={"m": 2})
            self.assertIsNone(mismatch.load())


if __name__ == "__main__":
    unittest.main()
