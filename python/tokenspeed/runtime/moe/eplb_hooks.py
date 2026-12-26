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

"""Thin plugin hook registry for device-specific EPLB placement and transport."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any

import torch

__all__ = [
    "EplbPluginHooks",
    "active_eplb_hooks",
    "register_eplb_hooks",
    "unregister_eplb_hooks",
]


@dataclass(frozen=True)
class EplbPluginHooks:
    """Optional device-specific overrides for EPLB placement and weight transport.

    Every callback returns ``None`` (or ``False`` for boolean hooks) to decline
    and fall through to the stock TokenSpeed implementation.
    """

    compute_rank_dispatch: Callable[..., torch.Tensor | None] | None = None
    compute_placement_maps: (
        Callable[..., tuple[torch.Tensor, torch.Tensor] | None] | None
    ) = None
    on_snapshot_load: Callable[[Any, Any], None] | None = None
    reserve_staging: Callable[[Any], tuple[torch.Tensor, ...] | None] | None = None
    prewarm: Callable[[Any], bool] | None = None
    apply: Callable[[Any, Sequence[int], torch.Tensor, Mapping[int, Any]], bool] | None = None


_LOCK = RLock()
_HOOKS: list[EplbPluginHooks] = []


def register_eplb_hooks(hooks: EplbPluginHooks) -> None:
    """Register a set of EPLB plugin hooks (most recently registered runs first)."""
    with _LOCK:
        if hooks not in _HOOKS:
            _HOOKS.append(hooks)


def unregister_eplb_hooks(hooks: EplbPluginHooks) -> None:
    """Remove a previously registered EPLB hook set."""
    with _LOCK:
        if hooks in _HOOKS:
            _HOOKS.remove(hooks)


def active_eplb_hooks() -> tuple[EplbPluginHooks, ...]:
    """Return registered hook sets in reverse-registration (highest-priority) order."""
    with _LOCK:
        return tuple(reversed(_HOOKS))
