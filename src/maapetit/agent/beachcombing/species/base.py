"""Base interface and typed decision model for per-species beachcombing strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from maapetit.agent.beachcombing_ai import BeachDetection


@dataclass(frozen=True)
class ChaseContext:
    """Snapshot of the current chase tick passed to a species strategy."""

    target: BeachDetection
    prompt_visible: bool
    holding_primary: bool
    in_catch_zone: bool
    misses: int
    was_waiting_pose: bool
    raw_distance_px: float
    in_arrival: bool
    strafe_dir: str | None
    clamp_ready: bool = True


@dataclass(frozen=True)
class SpeciesDecision:
    """Action directive emitted by a species strategy for the current chase frame."""

    action: str  # "approach" | "wait_pose" | "start_sneak" | "catch_tap" | "catch_release"
    move_mode: str  # "sprint_chase" | "fine_align" | "sneak"
    want_sprint: bool
    allow_strafe: bool = False
    lead_seconds: float = 0.0
    hold_primary: bool = False
    allow_rechase: bool = True
    allow_lookback: bool = True
    log_message: str | None = None


class SpeciesStrategy(ABC):
    """Per-species capture behavior contract (分种类策略基类)."""

    name: str
    priority_tier: int
    cautious: bool = False
    allow_rechase: bool = True
    allow_lookback: bool = True
    uses_release_catch: bool = False

    def should_brake_on_entry(self, target: BeachDetection, *, prompt_visible: bool) -> bool:
        """Whether entering pursuit on this target should immediately stop movement & drop sprint."""
        return prompt_visible

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        """Kalman Lead-Intercept lookahead time (0.0 for slow/cautious species)."""
        return 0.0

    @abstractmethod
    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        """Return the per-tick action directive for this species."""
