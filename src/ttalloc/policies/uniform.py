"""Uniform per-question token allocation without confidence probes (PLAN A11)."""

from __future__ import annotations

from dataclasses import dataclass

from ttalloc.policies.deer import DeerPolicy
from ttalloc.types import QuestionState


@dataclass
class UniformPolicy(DeerPolicy):
    uses_probes: bool = False
    stop_at_markers: bool = False

    def confident(self, s: QuestionState) -> bool:
        return False
