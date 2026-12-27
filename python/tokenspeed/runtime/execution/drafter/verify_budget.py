# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Host-side verification budget selection from measured graph-step costs.

The caller owns calibration and request feedback. No tensors, device readbacks,
or distributed operations belong in this policy.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class VerifyBudgetPolicy:
    enabled: bool
    min_batch_size: int
    verify_width: int
    min_gain: float

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.min_batch_size) is not int or self.min_batch_size < 1:
            raise ValueError("min_batch_size must be a positive integer")
        if type(self.verify_width) is not int or self.verify_width < 2:
            raise ValueError("verify_width must include an anchor and a draft token")
        if not math.isfinite(self.min_gain) or not 0 <= self.min_gain < 1:
            raise ValueError("min_gain must be finite and in [0, 1)")

    def admits(self, *, batch_size: int, graph_batch_size: int | None) -> bool:
        """Check admission before reading scores or agreeing across TP ranks.

        Padded batches currently retain native verification. Their cost and
        reward cannot be inferred from a fully occupied graph measurement.
        """
        return (
            self.enabled
            and batch_size >= self.min_batch_size
            and graph_batch_size == batch_size
        )

    def select(
        self,
        scores: Sequence[Sequence[float]],
        *,
        graph_batch_size: int | None,
        native_step_ms: float,
        adaptive_step_ms: Mapping[int, float],
        policy_ms: float,
    ) -> int:
        """Return the physical query budget, including one anchor per request.

        Costs must represent this batch and the selected context bucket and
        include draft, verification, and sampling. Add separately measured host
        policy overhead through policy_ms. Startup wall-clock samples already
        include policy and agreement, so use policy_ms=0 for those samples.
        Missing measurements or non-finite feedback retain full width.
        Full width denotes native execution, not the adaptive full-width graph.
        """
        if not self.admits(batch_size=len(scores), graph_batch_size=graph_batch_size):
            return len(scores) * self.verify_width
        return self.select_distributed(
            (scores,),
            graph_batch_size=graph_batch_size,
            native_step_ms=native_step_ms,
            adaptive_step_ms=adaptive_step_ms,
            policy_ms=policy_ms,
        )

    def select_distributed(
        self,
        rank_scores: Sequence[Sequence[Sequence[float]]],
        *,
        graph_batch_size: int | None,
        native_step_ms: float,
        adaptive_step_ms: Mapping[int, float],
        policy_ms: float,
    ) -> int:
        """Choose a common per-rank capacity using the sum of rank rewards.

        Each rank allocates its own capacity among its own requests. Costs must
        measure the synchronized distributed step, not isolated rank execution.
        Real request counts may differ; padded rows contribute no reward.
        """
        if not rank_scores:
            raise ValueError("distributed verification requires rank scores")
        sizes = [len(scores) for scores in rank_scores]
        bs = max(sizes)
        padded = bs if graph_batch_size is None else graph_batch_size
        if padded < bs:
            raise ValueError("graph batch must cover every rank")
        full = padded * self.verify_width
        if not self.enabled or bs < self.min_batch_size or graph_batch_size is None:
            return full
        if any(
            len(row) != self.verify_width - 1
            for scores in rank_scores
            for row in scores
        ):
            raise ValueError("confidence width must match the draft window")
        if not math.isfinite(native_step_ms) or native_step_ms <= 0:
            return full
        if not math.isfinite(policy_ms) or policy_ms < 0:
            raise ValueError("policy cost must be finite and nonnegative")
        if any(
            not math.isfinite(v)
            for scores in rank_scores
            for row in scores
            for v in row
        ):
            return full
        for q, cost in adaptive_step_ms.items():
            if type(q) is not int or not padded <= q <= full:
                raise ValueError(
                    "query capacity must fit the active verification window"
                )
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("adaptive step costs must be finite and positive")

        # Costs describe the shared physical graph; rewards count only live
        # requests. Padding retains a physical anchor, but earns no reward.
        # An idle rank contributes neither anchors nor draft gains.
        rewards = [float(sum(sizes))] * (full + 1)
        for scores in rank_scores:
            gains = []
            for row in scores:
                survival = 1.0
                for score in row:
                    exp = math.exp(-abs(score))
                    survival *= 1 / (1 + exp) if score >= 0 else exp / (1 + exp)
                    gains.append(survival)
            gains.sort(reverse=True)
            prefix = [0.0]
            for gain in gains:
                prefix.append(prefix[-1] + gain)
            for q in range(padded, full + 1):
                rewards[q] += prefix[min(q - padded, len(gains))]
        native_rate = rewards[-1] / native_step_ms
        best_q = full
        best_rate = native_rate * (1 + self.min_gain)
        for q, step_ms in sorted(adaptive_step_ms.items(), reverse=True):
            if q == full:
                continue
            rate = rewards[q] / (step_ms + policy_ms)
            if rate > best_rate:
                best_q, best_rate = q, rate
        return best_q

    def select_distributed_additive(
        self,
        rank_scores: Sequence[Sequence[Sequence[float]]],
        *,
        graph_batch_size: int | None,
        target_step_ms_by_q: Mapping[int, float],
        draft_step_ms: float,
        bridge_ms_by_q: Mapping[int, float] | None = None,
        policy_ms: float = 0.0,
        active_q_subset: Sequence[int] | None = None,
    ) -> int:
        """Select a common query capacity using additive target and draft costs.

        ``rank_scores`` contains one draft-confidence row per live request on
        each rank.  Every non-empty rank earns one anchor per live request and
        then the best surviving draft tokens up to its share of ``q``.  Empty
        ranks are intentionally free of reward, which keeps the calculation
        aligned with the light-loaded distributed layout.
        """
        if not rank_scores:
            raise ValueError("distributed verification requires rank scores")
        sizes = [len(scores) for scores in rank_scores]
        bs = max(sizes)
        padded = bs if graph_batch_size is None else graph_batch_size
        if padded < bs:
            raise ValueError("graph batch must cover every rank")
        full = padded * self.verify_width

        # A disabled or too-small policy has the same safe physical fallback as
        # the legacy selector.  There is no graph-batch admission for this API.
        if not self.enabled or bs < self.min_batch_size:
            return full
        if any(
            len(row) != self.verify_width - 1
            for scores in rank_scores
            for row in scores
        ):
            raise ValueError("confidence width must match the draft window")
        if not math.isfinite(draft_step_ms) or draft_step_ms <= 0:
            raise ValueError("draft step cost must be finite and positive")
        if not math.isfinite(policy_ms) or policy_ms < 0:
            raise ValueError("policy cost must be finite and nonnegative")
        for q, cost in target_step_ms_by_q.items():
            if type(q) is not int or q < 1:
                raise ValueError("query capacities must be positive integers")
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("target step costs must be finite and positive")
        if bridge_ms_by_q is not None:
            for q, cost in bridge_ms_by_q.items():
                if type(q) is not int or q < 1:
                    raise ValueError("bridge capacities must be positive integers")
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("bridge costs must be finite and nonnegative")

        # Feedback containing a non-finite confidence is not actionable.  Keep
        # native/full-width behavior rather than allowing it to poison rates.
        if any(
            not math.isfinite(value)
            for scores in rank_scores
            for row in scores
            for value in row
        ):
            return full

        candidates = {
            q for q in target_step_ms_by_q if bs <= q <= full
        }
        if active_q_subset is not None:
            subset = tuple(active_q_subset)
            if any(type(q) is not int for q in subset):
                raise ValueError("active query capacities must be integers")
            candidates.intersection_update(subset)

        # Always retain the physical full-width measurement when present so
        # min_gain compares against native full-width verification without ever
        # returning a capacity above ``full`` or below ``bs``.
        if full in target_step_ms_by_q:
            full_q = full
            candidates.add(full_q)
        else:
            feasible = [q for q in target_step_ms_by_q if bs <= q <= full]
            if not feasible:
                return full
            full_q = max(feasible)
            candidates.add(full_q)
        if not candidates:
            return full

        rewards: dict[int, float] = {}
        rank_gains: list[tuple[int, list[float]]] = []
        for scores in rank_scores:
            n_requests = len(scores)
            if n_requests == 0:
                rank_gains.append((0, []))
                continue
            gains: list[float] = []
            for row in scores:
                survival = 1.0
                for score in row:
                    # This is sigmoid(score), written in the same stable form
                    # used by the legacy policy for confidence logits.
                    exp_neg = math.exp(-abs(score))
                    survival *= (
                        1.0 / (1.0 + exp_neg)
                        if score >= 0
                        else exp_neg / (1.0 + exp_neg)
                    )
                    gains.append(survival)
            gains.sort(reverse=True)
            rank_gains.append((n_requests, gains))

        for q in candidates:
            reward = 0.0
            for n_requests, gains in rank_gains:
                if n_requests:
                    count = min(max(q - n_requests, 0), len(gains))
                    reward += n_requests + sum(gains[:count])
            rewards[q] = reward

        def total_cost(q: int) -> float:
            bridge = 0.0 if bridge_ms_by_q is None else bridge_ms_by_q.get(q, 0.0)
            if not math.isfinite(bridge) or bridge < 0:
                raise ValueError("bridge costs must be finite and nonnegative")
            total = target_step_ms_by_q[q] + bridge + draft_step_ms + policy_ms
            if not math.isfinite(total) or total <= 0:
                raise ValueError("total step cost must be finite and positive")
            return total

        rates = {q: rewards[q] / total_cost(q) for q in candidates}
        full_rate = rates.get(full_q)
        if full_rate is None:
            # ``full_q`` is added above, so this only guards malformed mappings
            # that change during iteration.
            return full
        if self.min_gain > 0:
            eligible = [
                q
                for q, rate in rates.items()
                if rate > full_rate * (1.0 + self.min_gain)
            ]
            return max(eligible, key=lambda q: (rates[q], q)) if eligible else full_q
        return max(rates, key=lambda q: (rates[q], q))


def pareto_prune_capacities(
    target_step_ms_by_q: Mapping[int, float],
    *,
    protected: Collection[int] = (),
    tolerance_ms: float = 0.0,
) -> tuple[int, ...]:
    """Remove capacities dominated by a larger, no-slower measured capacity."""
    if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("tolerance_ms must be finite and nonnegative")
    if not target_step_ms_by_q:
        return ()
    protected_set = set(protected)
    if any(type(q) is not int or q < 1 for q in target_step_ms_by_q):
        raise ValueError("query capacities must be positive integers")
    if any(
        not math.isfinite(cost) or cost <= 0
        for cost in target_step_ms_by_q.values()
    ):
        raise ValueError("target step costs must be finite and positive")
    if any(type(q) is not int or q < 1 for q in protected_set):
        raise ValueError("protected capacities must be positive integers")

    capacities = sorted(target_step_ms_by_q)
    survivors: list[int] = []
    # A q is dominated when any larger capacity is within the tolerance of its
    # cost.  Scanning from the right keeps this O(n log n) and deterministic.
    suffix_min = math.inf
    for q in reversed(capacities):
        cost = target_step_ms_by_q[q]
        dominated = q not in protected_set and suffix_min <= cost + tolerance_ms
        if not dominated:
            survivors.append(q)
        suffix_min = min(suffix_min, cost)
    return tuple(reversed(survivors))
