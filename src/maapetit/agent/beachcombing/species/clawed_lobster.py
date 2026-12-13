"""Strategy for Clawed Lobster / 螯龙虾 (7=side, 8=front, 9=raised claws) — Tier 2 priority."""
from __future__ import annotations

from maapetit.agent.beachcombing.species.base import ChaseContext, SpeciesDecision, SpeciesStrategy
from maapetit.agent.beachcombing.tracking import CLAWED_FRONT, CLAWED_RAISED
from maapetit.agent.beachcombing_ai import BeachDetection


class ClawedLobsterStrategy(SpeciesStrategy):
    """Tier-2 cautious sneak-and-release strategy for 螯龙虾 (`7, 8, 9`).

    - Outranks all small seafood (`0..4`), yields only to Tier-1 海螯虾 (`5, 6`).
    - Never sprints: approaches calmly and enters sneak (`hold MouseLeft`) on `class 8` (front),
      `class 9` (raised claws), close catch zone, or yellow prompt.
    - While `class 9` (螯龙虾举钳) is visible, MUST freeze movement while keeping `MouseLeft` held.
    - **Release of `MouseLeft` IS the capture** — never issues a second tap and never triggers
      empty-clamp re-chase on a spooked clawed lobster.
    """

    name = "clawed_lobster"
    priority_tier = 1
    cautious = True
    allow_rechase = False
    allow_lookback = False
    uses_release_catch = True

    def should_brake_on_entry(self, target: BeachDetection, *, prompt_visible: bool) -> bool:
        return prompt_visible or target.class_id in (CLAWED_FRONT, CLAWED_RAISED)

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        # Never extrapolate/predict clawed lobster motion — sneak and capture strictly on the yellow tongs icon.
        return 0.0

    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        kind = ctx.target.class_id
        if kind == CLAWED_RAISED:
            return SpeciesDecision(
                action="wait_pose",
                move_mode="sneak",
                want_sprint=False,
                allow_strafe=False,
                lead_seconds=0.0,
                hold_primary=True,
                allow_rechase=False,
                allow_lookback=False,
                log_message="螯龙虾举钳，保持潜行并停步。",
            )
        need_sneak = ctx.prompt_visible or (
            ctx.misses == 0 and (kind == CLAWED_FRONT or ctx.in_catch_zone)
        )
        if not ctx.holding_primary and need_sneak:
            return SpeciesDecision(
                action="start_sneak",
                move_mode="sneak",
                want_sprint=False,
                allow_strafe=False,
                lead_seconds=0.0,
                hold_primary=True,
                allow_rechase=False,
                allow_lookback=False,
            )
        if ctx.prompt_visible:
            return SpeciesDecision(
                action="catch_release",
                move_mode="sneak",
                want_sprint=False,
                allow_rechase=False,
                allow_lookback=False,
            )
        return SpeciesDecision(
            action="approach",
            move_mode="sneak",
            want_sprint=False,
            allow_strafe=False,
            lead_seconds=0.0,
            hold_primary=ctx.holding_primary,
            allow_rechase=False,
            allow_lookback=False,
        )
