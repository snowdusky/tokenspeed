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

"""Validated graph-step measurements and a versioned local calibration cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

STARTUP_CONTEXT_ENDPOINTS = (8192, 32768, 131072, 524288)
STARTUP_CONTEXT_ENDPOINTS_EXTENDED = (8192, 32768, 131072, 163840, 524288, 819200)
STARTUP_WARMUP_REPLAYS = 2
STARTUP_MEASURED_REPLAYS = 8


def dspark_calibration_model_identity(
    *,
    model,
    revision,
    draft_model,
    draft_revision,
    draft_uses_base,
    enable_output_logprobs,
    draft_quantization,
):
    def checkpoint_identity(model, revision):
        checkpoint = Path(model)
        weights = []
        if checkpoint.is_dir():
            for path in sorted(checkpoint.rglob("*")):
                if (
                    path.suffix not in (".safetensors", ".bin", ".pt")
                    or not path.is_file()
                ):
                    continue
                stat = path.stat()
                weights.append(
                    (
                        str(path.relative_to(checkpoint)),
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                        stat.st_ino,
                    )
                )
        return {"model": model, "revision": revision, "weights": weights}

    return {
        "target": checkpoint_identity(model, revision),
        "draft": (
            checkpoint_identity(draft_model, draft_revision)
            if draft_model and not draft_uses_base
            else None
        ),
        "enable_output_logprobs": enable_output_logprobs,
        "draft_quantization": draft_quantization,
    }


def calibration_source_fingerprint(roots: Sequence[Path]) -> str:
    """Fingerprint installed Python code and native build artifacts once at boot.

    Python contents cover editable installs; native artifact size/mtime covers
    rebuilt extensions without reading multi-gigabyte libraries into memory.
    Missing roots are an error, not a reusable empty software identity.
    """
    digest = hashlib.sha256()
    for index, root_value in enumerate(roots):
        root = Path(root_value).resolve()
        if not root.is_dir():
            raise ValueError(f"calibration source root does not exist: {root}")
        files = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and (
                path.suffix in (".py", ".so", ".h", ".cuh", ".cu", ".asc")
                or path.name == "ts-host"
            )
        )
        if not files:
            raise ValueError(f"calibration source root is empty: {root}")
        for path in files:
            digest.update(f"{index}/{path.relative_to(root)}\0".encode())
            if path.suffix == ".so" or path.name == "ts-host":
                stat = path.stat()
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
                sidecar = path.with_name(f"{path.stem}.json")
                if sidecar.is_file():
                    digest.update(sidecar.read_bytes())
            else:
                digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class VerifyCalibration:
    batch_size: int
    min_context: int
    max_context: int
    verify_width: int
    native_step_ms: float
    adaptive_step_ms: tuple[tuple[int, float], ...]
    sample_count: int

    def __post_init__(self) -> None:
        for value in (
            self.batch_size,
            self.min_context,
            self.max_context,
            self.verify_width,
            self.sample_count,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "calibration dimensions and sample count must be positive integers"
                )
        if self.max_context < self.min_context or self.verify_width < 2:
            raise ValueError("invalid calibration context range or verify width")
        if not math.isfinite(self.native_step_ms) or self.native_step_ms <= 0:
            raise ValueError("native step cost must be finite and positive")
        seen = set()
        for q, cost in self.adaptive_step_ms:
            if (
                type(q) is not int
                or q in seen
                or not self.batch_size <= q < self.batch_size * self.verify_width
            ):
                raise ValueError("invalid or duplicate adaptive query capacity")
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("adaptive step cost must be finite and positive")
            seen.add(q)

    @classmethod
    def measure(
        cls,
        *,
        batch_size: int,
        min_context: int,
        max_context: int,
        verify_width: int,
        native_samples: Sequence[float],
        adaptive_samples: Mapping[int, Sequence[float]],
        minimum_samples: int,
    ) -> VerifyCalibration:
        """Reduce warmed graph-step timings; the caller synchronizes ranks.

        Every sample should use the maximum rank time for the same step. Warmup
        samples must already be excluded. Kernel-time sums are not step timings.
        """
        if type(minimum_samples) is not int or minimum_samples < 1:
            raise ValueError("minimum_samples must be a positive integer")
        samples = [native_samples, *adaptive_samples.values()]
        if any(len(values) < minimum_samples for values in samples):
            raise ValueError("insufficient calibration samples")
        if any(not math.isfinite(v) or v <= 0 for values in samples for v in values):
            raise ValueError("calibration samples must be finite and positive")
        return cls(
            batch_size,
            min_context,
            max_context,
            verify_width,
            median(native_samples),
            tuple(
                (q, median(values)) for q, values in sorted(adaptive_samples.items())
            ),
            min(map(len, samples)),
        )

    def covers(self, *, batch_size: int, min_context: int, max_context: int) -> bool:
        return (
            batch_size == self.batch_size
            and self.min_context <= min_context <= max_context <= self.max_context
        )


class VerifyCalibrationCache:
    """Cache measurements under an exact, caller-supplied runtime identity.

    The identity must include model/code, hardware, topology, kernel backends,
    quantization, graph capacities and calibration settings. The cache does not
    infer compatibility across identities. Only the designated writer publishes;
    publication is atomic and readers treat malformed or stale files as misses.
    Only the identity's SHA-256 digest is persisted, not its configuration values.
    """

    VERSION = 2

    def __init__(self, directory: Path, *, identity: Mapping[str, object]):
        if not identity:
            raise ValueError("calibration cache requires a runtime identity")
        identity_json = json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        self.identity_sha256 = hashlib.sha256(identity_json.encode()).hexdigest()
        self.path = directory / f"verify-{self.identity_sha256}.json"

    @staticmethod
    def _validate(profiles: Sequence[VerifyCalibration]) -> None:
        for i, profile in enumerate(profiles):
            for previous in profiles[:i]:
                if (
                    previous.batch_size == profile.batch_size
                    and previous.verify_width == profile.verify_width
                    and max(previous.min_context, profile.min_context)
                    <= min(previous.max_context, profile.max_context)
                ):
                    raise ValueError("overlapping calibration profiles")

    def load(self) -> tuple[VerifyCalibration, ...] | None:
        try:
            raw = json.loads(self.path.read_text())
            if (
                set(raw) != {"version", "identity_sha256", "profiles"}
                or type(raw["version"]) is not int
                or raw["version"] != self.VERSION
                or raw["identity_sha256"] != self.identity_sha256
                or not isinstance(raw["profiles"], list)
                or not raw["profiles"]
            ):
                return None
            profiles = tuple(
                VerifyCalibration(
                    **{
                        **item,
                        "adaptive_step_ms": tuple(
                            tuple(pair) for pair in item["adaptive_step_ms"]
                        ),
                    }
                )
                for item in raw["profiles"]
            )
            self._validate(profiles)
            return profiles
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None

    def save(self, profiles: Sequence[VerifyCalibration]) -> None:
        if not profiles:
            raise ValueError("cannot cache empty calibration")
        self._validate(profiles)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "identity_sha256": self.identity_sha256,
            "profiles": [asdict(profile) for profile in profiles],
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.path.parent, prefix=".verify-", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(payload, output, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class TargetVerifyCalibration:
    min_context: int
    max_context: int
    verify_width: int
    variant: str
    index_cols: int
    target_step_ms: tuple[tuple[int, float], ...]
    sample_count: int

    def __post_init__(self) -> None:
        if (
            type(self.min_context) is not int
            or type(self.max_context) is not int
            or self.min_context < 1
            or self.max_context < self.min_context
        ):
            raise ValueError("invalid target calibration context range")
        if type(self.verify_width) is not int or self.verify_width < 2:
            raise ValueError("verify width must include an anchor and a draft token")
        if type(self.variant) is not str or not self.variant:
            raise ValueError("calibration variant must be a non-empty string")
        if type(self.index_cols) is not int or self.index_cols < 1:
            raise ValueError("index_cols must be a positive integer")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        if type(self.target_step_ms) is not tuple or not self.target_step_ms:
            raise ValueError("target_step_ms must be a non-empty tuple")
        seen: set[int] = set()
        for pair in self.target_step_ms:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("target_step_ms entries must be (q, cost) tuples")
            q, cost = pair
            if type(q) is not int or q < 1 or q in seen:
                raise ValueError("target capacities must be unique positive integers")
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("target step costs must be finite and positive")
            seen.add(q)

    def covers(
        self, *, min_context: int, max_context: int, variant: str | None = None
    ) -> bool:
        return (
            type(min_context) is int
            and type(max_context) is int
            and self.min_context <= min_context <= max_context <= self.max_context
            and (variant is None or variant == self.variant)
        )

    def cost_map(self) -> dict[int, float]:
        return dict(self.target_step_ms)

    @classmethod
    def measure(
        cls,
        *,
        min_context: int,
        max_context: int,
        verify_width: int,
        variant: str,
        index_cols: int,
        target_samples: Mapping[int, Sequence[float]],
        minimum_samples: int = 1,
    ) -> "TargetVerifyCalibration":
        if type(minimum_samples) is not int or minimum_samples < 1:
            raise ValueError("minimum_samples must be a positive integer")
        if not isinstance(target_samples, Mapping) or not target_samples:
            raise ValueError("target_samples must be a non-empty mapping")
        if any(type(q) is not int or q < 1 for q in target_samples):
            raise ValueError("target capacities must be positive integers")
        reduced: list[tuple[int, float]] = []
        counts: list[int] = []
        for q, values in sorted(target_samples.items()):
            if len(values) < minimum_samples:
                raise ValueError("insufficient calibration samples")
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("calibration samples must be finite and positive")
            reduced.append((q, float(median(values))))
            counts.append(len(values))
        return cls(
            min_context,
            max_context,
            verify_width,
            variant,
            index_cols,
            tuple(reduced),
            min(counts),
        )


@dataclass(frozen=True)
class DraftVerifyCalibration:
    verify_width: int
    draft_step_ms: tuple[tuple[int, float], ...]
    sample_count: int

    def __post_init__(self) -> None:
        if type(self.verify_width) is not int or self.verify_width < 2:
            raise ValueError("verify width must include an anchor and a draft token")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        if type(self.draft_step_ms) is not tuple or not self.draft_step_ms:
            raise ValueError("draft_step_ms must be a non-empty tuple")
        seen: set[int] = set()
        for pair in self.draft_step_ms:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("draft_step_ms entries must be (bs, cost) tuples")
            batch_size, cost = pair
            if type(batch_size) is not int or batch_size < 1 or batch_size in seen:
                raise ValueError("draft batch sizes must be unique positive integers")
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("draft step costs must be finite and positive")
            seen.add(batch_size)

    def cost_for(self, bs: int) -> float | None:
        return dict(self.draft_step_ms).get(bs)

    def cost_map(self) -> dict[int, float]:
        return dict(self.draft_step_ms)

    @classmethod
    def measure(
        cls,
        *,
        verify_width: int,
        draft_samples: Mapping[int, Sequence[float]],
        minimum_samples: int = 1,
    ) -> "DraftVerifyCalibration":
        if type(minimum_samples) is not int or minimum_samples < 1:
            raise ValueError("minimum_samples must be a positive integer")
        if not isinstance(draft_samples, Mapping) or not draft_samples:
            raise ValueError("draft_samples must be a non-empty mapping")
        if any(type(bs) is not int or bs < 1 for bs in draft_samples):
            raise ValueError("draft batch sizes must be positive integers")
        reduced: list[tuple[int, float]] = []
        counts: list[int] = []
        for bs, values in sorted(draft_samples.items()):
            if type(bs) is not int or bs < 1:
                raise ValueError("draft batch sizes must be positive integers")
            if len(values) < minimum_samples:
                raise ValueError("insufficient calibration samples")
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("calibration samples must be finite and positive")
            reduced.append((bs, float(median(values))))
            counts.append(len(values))
        return cls(verify_width, tuple(reduced), min(counts))


class SplitVerifyCalibrationCache:
    """Atomic cache for split target and draft graph timing profiles."""

    VERSION = 1

    def __init__(self, directory: Path, *, identity: Mapping[str, object]):
        if not identity:
            raise ValueError("calibration cache requires a runtime identity")
        identity_json = json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        self.identity_sha256 = hashlib.sha256(identity_json.encode()).hexdigest()
        self.path = directory / f"split-verify-{self.identity_sha256}.json"

    @staticmethod
    def _validate(
        target_profiles: Sequence[TargetVerifyCalibration],
        draft_profile: DraftVerifyCalibration | None = None,
    ) -> None:
        if not target_profiles:
            raise ValueError("cannot cache empty target calibration")
        for profile in target_profiles:
            if not isinstance(profile, TargetVerifyCalibration):
                raise ValueError("target_profiles must contain target calibrations")
        if draft_profile is not None and not isinstance(
            draft_profile, DraftVerifyCalibration
        ):
            raise ValueError("draft_profile must be a draft calibration")
        widths = {profile.verify_width for profile in target_profiles}
        if draft_profile is not None:
            widths.add(draft_profile.verify_width)
        if len(widths) != 1:
            raise ValueError("calibration profiles must use one verify width")
        for index, profile in enumerate(target_profiles):
            for previous in target_profiles[:index]:
                if (
                    previous.variant == profile.variant
                    and max(previous.min_context, profile.min_context)
                    <= min(previous.max_context, profile.max_context)
                ):
                    raise ValueError("overlapping target calibration profiles")

    def load(
        self,
    ) -> tuple[tuple[TargetVerifyCalibration, ...], DraftVerifyCalibration] | None:
        try:
            raw = json.loads(self.path.read_text())
            if (
                set(raw)
                != {"version", "identity_sha256", "target_profiles", "draft_profile"}
                or type(raw["version"]) is not int
                or raw["version"] != self.VERSION
                or raw["identity_sha256"] != self.identity_sha256
                or not isinstance(raw["target_profiles"], list)
                or not raw["target_profiles"]
                or not isinstance(raw["draft_profile"], dict)
            ):
                return None
            targets = tuple(
                TargetVerifyCalibration(
                    **{
                        **item,
                        "target_step_ms": tuple(
                            tuple(pair) for pair in item["target_step_ms"]
                        ),
                    }
                )
                for item in raw["target_profiles"]
            )
            draft_item = raw["draft_profile"]
            draft = DraftVerifyCalibration(
                **{
                    **draft_item,
                    "draft_step_ms": tuple(
                        tuple(pair) for pair in draft_item["draft_step_ms"]
                    ),
                }
            )
            self._validate(targets, draft)
            return targets, draft
        except (
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            json.JSONDecodeError,
        ):
            return None

    def save(
        self,
        target_profiles: Sequence[TargetVerifyCalibration],
        draft_profile: DraftVerifyCalibration,
    ) -> None:
        self._validate(target_profiles, draft_profile)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "identity_sha256": self.identity_sha256,
            "target_profiles": [asdict(profile) for profile in target_profiles],
            "draft_profile": asdict(draft_profile),
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.path.parent, prefix=".split-verify-", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(payload, output, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class VerifyCostTable:
    """Per-controller measurements partitioned by actual replay variant.

    Runtime/cache identity is checked by VerifyCalibrationCache, not this table.
    """

    def __init__(self):
        self._profiles: dict[str, tuple[tuple[VerifyCalibration, ...], float]] = {}

    def install(
        self,
        key: str,
        profiles: tuple[VerifyCalibration, ...],
        *,
        policy_ms: float | None,
    ) -> None:
        if policy_ms is None and not profiles:
            self._profiles.pop(key, None)
            return
        if policy_ms is None or not math.isfinite(policy_ms) or policy_ms < 0:
            raise ValueError("policy overhead must be finite and nonnegative")
        VerifyCalibrationCache._validate(profiles)
        self._profiles[key] = (profiles, policy_ms)

    def lookup(
        self, key: str, *, batch_size: int, min_context: int, max_context: int
    ) -> tuple[VerifyCalibration, float] | None:
        profiles, overhead = self._profiles.get(key, ((), 0.0))
        for profile in profiles:
            if profile.covers(
                batch_size=batch_size, min_context=min_context, max_context=max_context
            ):
                return profile, overhead
        return None

    def profiles(self, key: str) -> tuple[VerifyCalibration, ...]:
        return self._profiles.get(key, ((), None))[0]

    def policy_ms(self, key: str) -> float | None:
        return self._profiles.get(key, ((), None))[1]

    def clear(self) -> None:
        self._profiles.clear()

    @staticmethod
    def cache(
        directory: Path, *, identity: Mapping[str, object], replay_variant: str
    ) -> VerifyCalibrationCache:
        # The legacy default identity must remain byte-for-byte identical.
        if replay_variant != "default":
            identity = {**identity, "adaptive_verify_replay_variant": replay_variant}
        return VerifyCalibrationCache(directory, identity=identity)
