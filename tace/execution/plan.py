################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Execution plans for TACE representations."""

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Region:
    """Static dispatch decision for a region, not a runtime hit or speed claim.

    `implementation` retains the historical values native/torch/cuda.
    `provenance` distinguishes a new or retargeted regional schedule, an
    already-installed one, a recognizable host selection, and delegation
    to an unclassified host. `provider` names the selected operation's
    provider on the model's current device when known. A regional program
    may still delegate individual input signatures to the host. Node paths
    remain relative to the representation; host paths are relative to
    readout_fn. Use module_path with the original adapter's get_submodule.
    """

    path: str
    implementation: str
    reason: str
    lower: Callable | None = field(default=None, repr=False, compare=False)
    provenance: str = "host_fallback"
    provider: str | None = None
    scope: str = "representation"

    @property
    def module_path(self) -> str:
        """Return the qualified submodule path from the TACE property adapter."""
        root = (
            "readout_fn.representation"
            if self.scope == "representation"
            else self.scope
        )
        return f"{root}.{self.path}"


@dataclass(frozen=True)
class ExecutionPlan:
    """Task, backend and selected whole-model or regional schedule.

    In an eager release plan, `schedule` names the node program; the listed
    host regions are retained property modules, not installs by that release.
    Joint training and ML-IAP schedules own their output graphs and do not list
    the eager source's heads.
    """

    task: str
    backend: str
    schedule: str
    regions: tuple[Region, ...] = ()
    reason: str = ""

    def __str__(self):
        base = f"{self.task}: {self.schedule} ({self.backend})"
        if not self.regions:
            return f"{base}: {self.reason}" if self.reason else base
        return "\n".join(
            [
                base,
                *(
                    f"  {r.path}: {r.provider or r.implementation}"
                    for r in self.regions
                ),
            ]
        )
