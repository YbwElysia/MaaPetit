"""Strategy for small coastal seafood (0=虾, 1=蟹, 2=寄居蟹, 3=海胆, 4=贝壳)."""
from __future__ import annotations

from maapetit.agent.beachcombing.species.base import ChaseContext, SpeciesDecision, SpeciesStrategy
from maapetit.agent.beachcombing.tracking import FLEEING_SMALL
from maapetit.agent.beachcombing_ai import BeachDetection


class SmallSeafoodStrategy(SpeciesStrategy):
    """Unified strategy for small seafood (`0..4`).

    - Fast fleeing targets (`0` shrimp, `1` crab, `2` hermit crab): full Sprint Chase with 2D Kalman
      Lead Intercept (`0.25s` far / `0.12s` near), transitioning into Arrival deceleration (`fine_align`)
      with `A/D` micro-strafe inside the catch ring, plus fast `0.45s` empty-clamp re-chase.
    - Slow/stationary targets (`3` sea urchin, `4` shell): Sprint Chase on approach with zero lead
      extrapolation (no overshoot), clean direct tap on yellow tongs prompt.
    """

    name = "small_seafood"
    priority_tier = 2
    cautious = False
    allow_rechase = True
    allow_lookback = True
    uses_release_catch = False

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        if target.class_id not in FLEEING_SMALL:
            return 0.0
        return 0.25 if raw_distance_px > 155.0 else 0.12

    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        if ctx.prompt_visible and (ctx.clamp_ready or ctx.target.class_id not in FLEEING_SMALL):
            return SpeciesDecision(
                action="catch_tap",
                move_mode="fine_align",
                want_sprint=False,
                allow_rechase=True,
                allow_lookback=True,
            )
        lead_s = self.lead_seconds(ctx.target, ctx.raw_distance_px)
        if ctx.in_arrival:
            # Keep Sprint ON even inside Arrival ring for small seafood: crabs/shrimp flee fast,
            # so toggling Sprint OFF->ON causes stop/walk/sprint stutter and loses lock!
            return SpeciesDecision(
                action="approach",
                move_mode="sprint_chase",
                want_sprint=True,
                allow_strafe=True,
                lead_seconds=lead_s,
                allow_rechase=True,
                allow_lookback=True,
            )
        return SpeciesDecision(
            action="approach",
            move_mode="sprint_chase",
            want_sprint=True,
            allow_strafe=False,
            lead_seconds=lead_s,
            allow_rechase=True,
            allow_lookback=True,
        )
