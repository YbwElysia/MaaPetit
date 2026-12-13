"""Backward-compatible vision facade re-exporting modular beachcombing tracking, reef, and navigation APIs."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from maapetit.agent.beachcombing.navigation import (
    BeachRoute,
    infer_patrol_dir,
    ocean_side_to_patrol_dir,
    path_hits_deep_ocean,
    patrol_dir_to_ocean_side,
    plan_sand_edge_route,
)
from maapetit.agent.beachcombing.reef import (
    ReefAvoidanceCommand,
    ReefOrbiter,
    compute_reef_avoidance,
    reef_apf_avoidance_deg,
)
from maapetit.agent.beachcombing.tracking import (
    CLAWED_FRONT,
    CLAWED_LOBSTER,
    CLAWED_RAISED,
    FLEEING_SMALL,
    LANGOUSTINE,
    LANGOUSTINE_FRONT,
    SMALL_SEAFOOD,
    ChaseSteering,
    PreemptDebouncer,
    TargetKalman2D,
    compute_chase_steering,
    desired_overhead_pitch,
    desired_pitch_up,
    in_catch_zone,
    is_clamp_sweet_spot,
    is_near_level_target,
    match_target,
    project_oblique_shift,
    quantize_wasd_8way,
    reacquire_fast_target,
    select_priority_target as select_target,
    should_preempt_target,
    target_overlaps_player,
    target_priority,
)
from maapetit.agent.game_view import REFERENCE_SIZE
from maapetit.agent.img_types import Frame


_FLOW_SIZE = (160, 90)


@dataclass(frozen=True)
class FlowEstimate:
    """Fast 160×90 optical-flow readout in 1280×720 pixel/frame units (legacy diagnostic helper)."""

    bg_dx: float
    bg_dy: float
    flow_map: Frame


def to_flow_gray(frame: Frame) -> Frame:
    """Downscale a BGR frame to 160×90 grayscale."""
    small = cv2.resize(frame, _FLOW_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def estimate_optical_flow(prev_gray: Frame, curr_gray: Frame) -> FlowEstimate:
    """Estimate background camera/ground motion in 1280×720 px/frame from two 160×90 gray frames."""
    flow_buf = np.empty((prev_gray.shape[0], prev_gray.shape[1], 2), dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, flow_buf, 0.5, 2, 9, 2, 5, 1.1, 0,
    )
    h, w = flow.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    mask[round(h * 0.30) : round(h * 0.84), round(w * 0.08) : round(w * 0.92)] = True
    mask[round(h * 0.38) : round(h * 0.82), round(w * 0.38) : round(w * 0.62)] = False
    fx = flow[:, :, 0][mask]
    fy = flow[:, :, 1][mask]
    sx = REFERENCE_SIZE[0] / float(w)
    sy = REFERENCE_SIZE[1] / float(h)
    bg_dx = float(np.median(fx)) * sx if fx.size else 0.0
    bg_dy = float(np.median(fy)) * sy if fy.size else 0.0
    return FlowEstimate(bg_dx=bg_dx, bg_dy=bg_dy, flow_map=flow)


def target_residual_velocity(
    flow_est: FlowEstimate, box: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return target's own residual motion (vx, vy) in 1280×720 px/frame minus camera motion."""
    import math

    flow = flow_est.flow_map
    h, w = flow.shape[:2]
    sx = w / float(REFERENCE_SIZE[0])
    sy = h / float(REFERENCE_SIZE[1])
    x1 = max(0, min(w - 1, int(math.floor(box[0] * sx))))
    y1 = max(0, min(h - 1, int(math.floor(box[1] * sy))))
    x2 = max(x1 + 1, min(w, int(math.ceil(box[2] * sx))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box[3] * sy))))
    patch = flow[y1:y2, x1:x2]
    if patch.size == 0:
        return (0.0, 0.0)
    vx = float(np.median(patch[:, :, 0])) * (REFERENCE_SIZE[0] / float(w)) - flow_est.bg_dx
    vy = float(np.median(patch[:, :, 1])) * (REFERENCE_SIZE[1] / float(h)) - flow_est.bg_dy
    return (vx, vy)


__all__ = [
    "BeachRoute",
    "CLAWED_FRONT",
    "CLAWED_LOBSTER",
    "CLAWED_RAISED",
    "ChaseSteering",
    "FLEEING_SMALL",
    "FlowEstimate",
    "LANGOUSTINE",
    "LANGOUSTINE_FRONT",
    "PreemptDebouncer",
    "ReefAvoidanceCommand",
    "ReefOrbiter",
    "SMALL_SEAFOOD",
    "TargetKalman2D",
    "compute_chase_steering",
    "compute_reef_avoidance",
    "desired_overhead_pitch",
    "desired_pitch_up",
    "estimate_optical_flow",
    "in_catch_zone",
    "infer_patrol_dir",
    "is_clamp_sweet_spot",
    "is_near_level_target",
    "match_target",
    "ocean_side_to_patrol_dir",
    "path_hits_deep_ocean",
    "patrol_dir_to_ocean_side",
    "plan_sand_edge_route",
    "project_oblique_shift",
    "quantize_wasd_8way",
    "reacquire_fast_target",
    "reef_apf_avoidance_deg",
    "select_target",
    "should_preempt_target",
    "target_overlaps_player",
    "target_priority",
    "target_residual_velocity",
    "to_flow_gray",
]
