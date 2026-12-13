"""Strategy for Langoustine / 海螯虾 (class 5=side/back, class 6=front warning) — Tier 1 highest priority."""
from __future__ import annotations

from maapetit.agent.beachcombing.species.base import ChaseContext, SpeciesDecision, SpeciesStrategy
from maapetit.agent.beachcombing.tracking import LANGOUSTINE_FRONT
from maapetit.agent.beachcombing_ai import BeachDetection


class LangoustineStrategy(SpeciesStrategy):
    """Tier-1 (highest priority) cautious capture strategy for 海螯虾 (`5, 6`).

    - Never sprints: sprinting spooks langoustines immediately.
    - Immediately freezes whenever `class 6` (海螯虾正面朝向角色) is detected, waiting calmly until
      it turns sideways/away (`class 5`) before resuming slow approach.
    - Captures via clean direct tap on the yellow tongs prompt.
    """

    name = "langoustine"
    priority_tier = 0
    cautious = True
    allow_rechase = True
    allow_lookback = True
    uses_release_catch = False

    def should_brake_on_entry(self, target: BeachDetection, *, prompt_visible: bool) -> bool:
        return prompt_visible or target.class_id == LANGOUSTINE_FRONT

    def lead_seconds(self, target: BeachDetection, raw_distance_px: float) -> float:
        # Never extrapolate/predict langoustine motion — approach calmly and capture strictly on the yellow tongs icon.
        return 0.0

    def decide(self, ctx: ChaseContext) -> SpeciesDecision:
        if ctx.target.class_id == LANGOUSTINE_FRONT:
            return SpeciesDecision(
                action="wait_pose",
                move_mode="sneak",
                want_sprint=False,
                allow_strafe=False,
                lead_seconds=0.0,
                allow_rechase=False,
                allow_lookback=False,
                log_message="海螯虾正面朝向角色，停步等待。",
            )
        if ctx.prompt_visible:
            return SpeciesDecision(
                action="catch_tap",
                move_mode="sneak",
                want_sprint=False,
                allow_rechase=True,
                allow_lookback=True,
            )
        return SpeciesDecision(
            action="approach",
            move_mode="sneak",
            want_sprint=False,
            allow_strafe=False,
            lead_seconds=0.0,
            allow_rechase=True,
            allow_lookback=True,
        )
