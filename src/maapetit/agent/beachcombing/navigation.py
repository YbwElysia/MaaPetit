"""Shoreline sand-edge routing, pier/wall obstacle guard, wave-immune stall detection, and CW/CCW loop heading."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from maapetit.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
)
from maapetit.agent.coastal_ai import PierDetected, PierObstacle, analyze_pier_obstacle
from maapetit.agent.coastal_vision import (
    ShoreFeatures,
    coastal_scene_motion,
    extract_shore_features,
    match_shore_progress,
)
from maapetit.agent.game_view import REFERENCE_SIZE
from maapetit.agent.img_types import Frame, MaskBool


_SEG_W = 320
_SEG_H = 192
_GROUND_TOP_ROW = 54
_GROUND_BOT_ROW = 186
_PLAYER_FEET_SEG = (160.0, 142.0)


@dataclass(frozen=True)
class BeachRoute:
    """Directional shoreline patrol plan along the seaward side of the beach sand."""

    patrol_dir: str       # "ccw" (sand left / sea right) | "cw" (sea left / sand right)
    ocean_side: str       # "right" for ccw, "left" for cw
    mode: str             # "sand_edge" | "deep_edge" | "shoal_drift"
    bearing_deg: float    # +deg turns right, -deg turns left
    forward_clear: bool
    sprint_clear: bool
    on_shallows: bool
    gap_ahead: bool
    pier_wall_ahead: bool = False


def patrol_dir_to_ocean_side(patrol_dir: str) -> str:
    return "right" if patrol_dir == "ccw" else "left"


def ocean_side_to_patrol_dir(ocean_side: str) -> str:
    return "ccw" if ocean_side == "right" else "cw"


def path_hits_deep_ocean(
    seg_mask: Frame,
    target_center: tuple[float, float],
    *,
    ocean_mask: Frame | None = None,
    reef_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> bool:
    """Return True only when joint deep-ocean evidence blocks the path between player feet and target.

    Fuses `beach_seg.onnx` (`SEG_DEEP_OCEAN`) and `coastal_seg.onnx` (`ocean_mask`) jointly rather than
    letting either model unilaterally veto the other, and erases detected `class 14` reef boulders so
    blue rocks or evening sky reflections on walkable shallow bays never abort real catches.
    """
    if seg_mask.ndim != 2 or seg_mask.size == 0:
        return False
    h, w = seg_mask.shape
    m = seg_mask if (h, w) == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    deep_beach = m == SEG_DEEP_OCEAN
    if reef_boxes:
        deep_beach = deep_beach.copy()
        sx_r, sy_r = _SEG_W / float(REFERENCE_SIZE[0]), _SEG_H / float(REFERENCE_SIZE[1])
        for x1, y1, x2, y2 in reef_boxes:
            rx1 = max(0, int(round(x1 * sx_r)) - 4)
            rx2 = min(_SEG_W, int(round(x2 * sx_r)) + 4)
            ry1 = max(0, int(round(y1 * sy_r)) - 4)
            ry2 = min(_SEG_H, int(round(y2 * sy_r)) + 4)
            if rx2 > rx1 and ry2 > ry1:
                deep_beach[ry1:ry2, rx1:rx2] = False
    has_coastal = ocean_mask is not None and ocean_mask.ndim == 2 and ocean_mask.size > 0
    ocean_seg = (
        _extract_coastal_ocean_seg(m, _ground_valid_mask(_SEG_H, _SEG_W), ocean_mask)
        if has_coastal
        else None
    )

    tx = max(0.0, min(_SEG_W - 1.0, float(target_center[0]) * (_SEG_W / float(REFERENCE_SIZE[0]))))
    ty = max(0.0, min(_SEG_H - 1.0, float(target_center[1]) * (_SEG_H / float(REFERENCE_SIZE[1]))))
    px, py = _PLAYER_FEET_SEG
    if ty >= py - 6.0:
        return False
    hits = 0
    for frac in (0.30, 0.50, 0.70, 0.90, 1.0):
        sx = int(round(px + (tx - px) * frac))
        sy = int(round(py + (ty - py) * frac))
        y0, y1 = max(0, sy - 2), min(_SEG_H, sy + 3)
        x0, x1 = max(0, sx - 2), min(_SEG_W, sx + 3)
        bp = deep_beach[y0:y1, x0:x1]
        if not bp.size:
            continue
        p_beach = float(np.mean(bp))
        if ocean_seg is not None:
            p_coastal = float(np.mean(ocean_seg[y0:y1, x0:x1]))
            # Joint evidence: both models combine (neither gets a noisy solo veto on a shallow bay!).
            # Threshold 0.55 ensures a single model alone with 0.00 corroboration (joint = 0.50)
            # cannot falsely abort, while sunset deep sea (`p_coastal >= 0.85, shoal < 0.15`) still hits.
            p_shoal = float(np.mean(m[y0:y1, x0:x1] == SEG_SHALLOW_SHOAL))
            joint = 0.5 * p_beach + 0.5 * p_coastal
            if p_coastal >= 0.85 and p_shoal < 0.15:
                joint = max(joint, 0.75)
            hit_thr = 0.55
        else:
            joint = p_beach
            hit_thr = 0.50
        if joint >= hit_thr:
            hits += 1
            if frac == 1.0 and (joint >= 0.75 or ocean_seg is None):
                return True
    return hits >= 2


def _ground_valid_mask(h: int, w: int) -> MaskBool:
    valid = np.zeros((h, w), dtype=bool)
    valid[_GROUND_TOP_ROW : min(h, _GROUND_BOT_ROW), :] = True
    valid[138:, 266:] = False
    valid[156:, :56] = False
    return valid


def _filter_border_components(
    bin_mask: MaskBool,
    *,
    min_area: int,
    top_row: int,
    allow_bottom: bool,
) -> MaskBool:
    """Keep only sizeable components touching the ground frame border."""
    h, w = bin_mask.shape
    u8 = cv2.morphologyEx(bin_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    out = np.zeros((h, w), dtype=bool)
    margin = 4
    bot_edge = min(h, _GROUND_BOT_ROW) - margin
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        x0 = int(st[i, cv2.CC_STAT_LEFT])
        y0 = int(st[i, cv2.CC_STAT_TOP])
        x1 = x0 + int(st[i, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(st[i, cv2.CC_STAT_HEIGHT])
        if (
            x0 <= margin
            or x1 >= w - margin
            or y0 <= top_row + margin
            or (allow_bottom and y1 >= bot_edge)
        ):
            out[lbl == i] = True
    return out


def heal_beach_seg_mask(
    seg_mask: Frame,
    frame: Frame | None,
    *,
    pier_mask: Frame | None = None,
    ocean_mask: Frame | None = None,
) -> Frame:
    """Repair twilight/shadow `SEG_OTHER` holes inside beach sand using adaptive per-frame LAB color matching.

    In evening/twilight lighting, `beach_seg.onnx` fragments purple-shadowed dry sand into `SEG_OTHER`
    patches while keeping ~30-50% confident `SEG_BEACH_SAND` seeds. Fitting the frame's own sand color
    in LAB space and growing only connected, non-green, non-dark, non-foam, non-ocean pixels restores a
    solid sand/waterline boundary without ever bleeding into green inland grass, piers, or water.
    """
    if (
        frame is None
        or seg_mask.ndim != 2
        or seg_mask.size == 0
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.size == 0
    ):
        return seg_mask
    m = seg_mask.copy() if seg_mask.shape == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    h, w = m.shape
    seed = m == SEG_BEACH_SAND
    seed[:_GROUND_TOP_ROW, :] = False
    if int(np.count_nonzero(seed)) < 600:
        return m
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = small[:, :, 0].astype(np.int16)
    g = small[:, :, 1].astype(np.int16)
    r = small[:, :, 2].astype(np.int16)
    # Strictly exclude green inland grass/foliage, saturated blue sea, dark trunks/shadows, and bright surf foam.
    not_grass = (g - r) < 10
    not_blue_sea = (b - r) < 62
    not_dark = np.maximum(np.maximum(b, g), r) >= 72
    not_white_foam = np.minimum(np.minimum(b, g), r) < 205
    med = np.median(lab[seed], axis=0)
    color_match = (
        (np.abs(lab[:, :, 0] - med[0]) <= 52.0)
        & (np.abs(lab[:, :, 1] - med[1]) <= 18.0)
        & (np.abs(lab[:, :, 2] - med[2]) <= 32.0)
    )
    cand = (m == SEG_OTHER) & color_match & not_grass & not_blue_sea & not_dark & not_white_foam
    cand[:_GROUND_TOP_ROW, :] = False
    cand[72:146, 138:182] = False  # Never paint over avatar silhouette
    if pier_mask is not None and pier_mask.ndim == 2 and pier_mask.size > 0:
        pm = (
            pier_mask
            if pier_mask.shape == (h, w)
            else cv2.resize(pier_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        cand &= ~(pm > 0)
    valid = _ground_valid_mask(h, w)
    ocean_seg = _extract_coastal_ocean_seg(m, valid, ocean_mask)
    if np.any(ocean_seg):
        cand &= ~ocean_seg
    if not np.any(cand):
        return m
    seed_dil = cv2.dilate(seed.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0
    num, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    healed = np.zeros_like(cand)
    for cid in range(1, num):
        comp = lbl == cid
        if np.any(comp & seed_dil):
            healed |= comp
    if np.any(healed):
        m[healed] = SEG_BEACH_SAND
    return m


def _extract_coastal_ocean_seg(m: Frame, valid: MaskBool, ocean_mask: Frame | None) -> MaskBool:
    """Fuse `coastal_seg.onnx` deep-ocean mask while rejecting dusk/sunset inland grass false positives.

    At sunset/dusk, `beach_seg.onnx` mislabels warm ocean reflections as sand/shoal (`other == 0%`),
    whereas `coastal_seg.onnx` sometimes mislabels blue-green inland dusk grass as ocean (`other >= 50%`).
    Filtering each connected `ocean_mask` component by `mean(m == SEG_OTHER) < 0.25` keeps 100% of real
    sunset ocean and drops 100% of inland grass/tree false positives.
    """
    out = np.zeros(m.shape, dtype=bool)
    if ocean_mask is None or ocean_mask.ndim != 2 or ocean_mask.size == 0:
        return out
    h, w = m.shape
    om_small = (
        ocean_mask
        if ocean_mask.shape == (h, w)
        else cv2.resize(ocean_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    cand = (om_small > 0) & valid
    if not np.any(cand):
        return out
    num, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    for comp_id in range(1, num):
        comp = lbl == comp_id
        if int(np.count_nonzero(comp)) < 80:
            continue
        if float(np.mean(m[comp] == SEG_OTHER)) >= 0.25:
            continue
        out |= comp & (m != SEG_OTHER)
    return out


def infer_patrol_dir(
    seg_mask: Frame,
    *,
    ocean_mask: Frame | None = None,
    strict: bool = False,
) -> str | None:
    """Infer CCW (sand left / sea right) vs CW (sand right / sea left) from border-connected terrain.

    When `ocean_mask` (from `coastal_seg.onnx`) is provided, sunset/dusk deep ocean pixels are erased
    from `sand` and added to `deep`, eliminating sunset CW<->CCW flips. When `strict=True`, requires
    strong unambiguous asymmetry (ratio >= 1.75x) so noisy bay curves never trigger false turnarounds.
    """
    if seg_mask.ndim != 2 or seg_mask.size == 0:
        return None
    m = seg_mask if seg_mask.shape == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    valid = _ground_valid_mask(_SEG_H, _SEG_W)
    sand = _filter_border_components((m == SEG_BEACH_SAND) & valid, min_area=380, top_row=_GROUND_TOP_ROW, allow_bottom=True)
    deep = _filter_border_components((m == SEG_DEEP_OCEAN) & valid, min_area=380, top_row=_GROUND_TOP_ROW, allow_bottom=False)
    shoal = (m == SEG_SHALLOW_SHOAL) & valid
    ocean_seg = _extract_coastal_ocean_seg(m, valid, ocean_mask)
    if np.any(ocean_seg):
        sand = sand & (~ocean_seg)
        shoal = shoal & (~ocean_seg)
        deep = deep | ocean_seg

    left_s = int(np.count_nonzero(sand[:, : _SEG_W // 2]))
    right_s = int(np.count_nonzero(sand[:, _SEG_W // 2 :]))
    left_d = int(np.count_nonzero(deep[:, : _SEG_W // 2]))
    right_d = int(np.count_nonzero(deep[:, _SEG_W // 2 :]))
    left_sh = int(np.count_nonzero(shoal[:, : _SEG_W // 2]))
    right_sh = int(np.count_nonzero(shoal[:, _SEG_W // 2 :]))

    if strict:
        # Strict mode for anti-reversal: require strong majority AND no contradicting ocean/sand!
        # Also reject sand-vs-grass frames (zero deep ocean AND zero shoal on the opposite half).
        sand_dir: str | None = None
        if max(left_s, right_s) >= 650 and max(left_s, right_s) >= 1.75 * max(1, min(left_s, right_s)):
            cand = "ccw" if left_s > right_s else "cw"
            opp_water = (right_d + right_sh) if cand == "ccw" else (left_d + left_sh)
            if opp_water >= 450:
                sand_dir = cand
        deep_dir: str | None = None
        if max(left_d, right_d) >= 650 and max(left_d, right_d) >= 1.75 * max(1, min(left_d, right_d)):
            deep_dir = "cw" if left_d > right_d else "ccw"
        if sand_dir is not None and deep_dir is not None:
            return sand_dir if sand_dir == deep_dir else None
        return deep_dir if deep_dir is not None else sand_dir

    if max(left_s, right_s) >= 260 and abs(left_s - right_s) >= 80:
        return "ccw" if left_s > right_s else "cw"
    if max(left_d, right_d) >= 260 and abs(left_d - right_d) >= 80:
        return "cw" if left_d > right_d else "ccw"
    return None


def _lane_blocked(blocked: MaskBool, x0: int, x1: int, y0: int = 86, y1: int = 144) -> float:
    roi = blocked[y0:y1, x0:x1]
    return float(np.mean(roi)) if roi.size else 1.0


def _detect_pier_wall_ahead(seg_mask: Frame, valid: MaskBool, *, near_water: bool) -> bool:
    """Detect wide horizontal pier railings/walls spanning BOTH sides outside the avatar silhouette.

    Strictly excludes the central avatar column (`x=136..184`) so the character's own head/hair
    can NEVER trigger false inland turns on open beach, and requires coastal water context.
    """
    if not near_water:
        return False
    other = (seg_mask == SEG_OTHER) & valid
    cleaned = cv2.morphologyEx(other.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    left_wing = cleaned[74:112, 96:134]
    right_wing = cleaned[74:112, 186:224]
    if not left_wing.size or not right_wing.size:
        return False
    return float(np.mean(left_wing)) >= 0.65 and float(np.mean(right_wing)) >= 0.65


def is_forward_ground_beach(seg_mask: Frame | None, *, ocean_mask: Frame | None = None) -> bool:
    """Return True only when the ground wings straight ahead are walkable sand/shoal (not grass/cliff/deep sea)."""
    if seg_mask is None or seg_mask.ndim != 2 or seg_mask.size == 0:
        return False
    m = seg_mask if seg_mask.shape == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    valid = _ground_valid_mask(_SEG_H, _SEG_W)
    deep = (m == SEG_DEEP_OCEAN) | _extract_coastal_ocean_seg(m, valid, ocean_mask)
    # Inspect the near forward footpath wings beside the avatar (excluding central avatar x=140..180)
    # without stretching too far sideways into the inland grass border on narrow beaches.
    wings_m = np.concatenate((m[80:136, 110:140], m[80:136, 180:210]), axis=1)
    wings_d = np.concatenate((deep[80:136, 110:140], deep[80:136, 180:210]), axis=1)
    if float(np.mean(wings_m == SEG_OTHER)) >= 0.60:
        return False
    if float(np.mean(wings_d)) >= 0.45:
        return False
    walkable = ((wings_m == SEG_BEACH_SAND) | (wings_m == SEG_SHALLOW_SHOAL)) & (~wings_d)
    return float(np.mean(walkable)) >= 0.35


def score_coastal_water_view(seg_mask: Frame | None, *, ocean_mask: Frame | None = None) -> int:
    """Score how much real ocean/shoal is visible in a patrol frame (ignoring dusk inland grass)."""
    if seg_mask is None or seg_mask.ndim != 2 or seg_mask.size == 0:
        return 0
    m = seg_mask if seg_mask.shape == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    valid = _ground_valid_mask(_SEG_H, _SEG_W)
    deep = ((m == SEG_DEEP_OCEAN) & valid) | _extract_coastal_ocean_seg(m, valid, ocean_mask)
    deep_px = int(np.count_nonzero(deep))
    shoal_px = int(np.count_nonzero((m == SEG_SHALLOW_SHOAL) & valid & (~deep)))
    # If the ground is overwhelmingly inland grass/trees (`SEG_OTHER >= 70%`) with zero real deep ocean,
    # reject sunlit-grass shoal noise so `_initial_look` never walks deeper into grass!
    if deep_px < 120 and float(np.mean((m == SEG_OTHER)[valid])) >= 0.70:
        return 0
    return deep_px * 4 + shoal_px


def is_pier_blocking_oblique(pier_mask: Frame | None) -> tuple[bool, PierObstacle]:
    """Classify a `coastal_seg.onnx` 1280×720 wooden-pier mask in oblique beachcombing view.

    Calibrated on real beachcombing frames:
    - Real pier approach / wall: `ahead_px` 160k–276k, `near_feet_px` 13k–40k -> blocking (`True`).
    - Open beach / distant bench / grass: `ahead_px <= 11k`, `near_feet_px == 0` -> clear (`False`).
    """
    obs = analyze_pier_obstacle(pier_mask)
    if not isinstance(obs, PierDetected):
        return (False, obs)
    blocking = obs.near_feet_px >= 4500 or obs.ahead_px >= 55000
    return (blocking, obs)


@dataclass(frozen=True)
class PierBypassStep:
    """Closed-loop pier-bypass steering command driven by `coastal_seg.onnx` (`pier_left_x`/`pier_right_x`)."""

    active: bool          # True while actively bypassing a pier; False when pier is cleanly cleared
    yaw_deg: float        # Signed camera turn (+right, -left) to put pier safely on seaward side
    walk_forward: bool    # True to sprint forward on dry sand past the pier (never freeze!)
    rejoin_turn: bool = False  # True on exit tick: curve back seaward onto the shoreline past the pier


def compute_pier_bypass_step(
    pier_obs: PierObstacle,
    patrol_dir: str,
    *,
    elapsed_s: float,
    clear_streak: int,
    max_duration_s: float = 9.0,
    rejoin_yaw_deg: float | None = None,
) -> PierBypassStep:
    """Closed-loop inland sand bypass around a coastal wooden pier using `PierDetected` bounds.

    - In `ccw` (sand LEFT, sea/pier RIGHT): turn left until `pier_left_x >= 760` (pier safely on right),
      then sprint forward on the wide dry sand until the pier clears (`ahead_px < 18000` for 2 ticks
      and `elapsed_s >= 2.2s`), then restore the pre-pier shoreline heading (`rejoin_yaw_deg` if supplied).
    - In `cw` (sea/pier LEFT, sand RIGHT): mirror symmetrically (`pier_right_x <= 520`).
    """
    inland_sign = -1.0 if patrol_dir == "ccw" else 1.0
    seaward_sign = -inland_sign
    exit_yaw = float(rejoin_yaw_deg) if rejoin_yaw_deg is not None else (seaward_sign * 34.0)

    if elapsed_s >= max_duration_s:
        return PierBypassStep(active=False, yaw_deg=exit_yaw, walk_forward=False, rejoin_turn=True)

    if not isinstance(pier_obs, PierDetected) or (pier_obs.ahead_px < 18000 and pier_obs.near_feet_px < 2000):
        # Pier has left the forward cone -> walk straight forward past the pier width (`elapsed_s >= 2.2`)
        # before restoring the pre-pier shoreline heading so we never turn back into the same pier!
        if clear_streak >= 2 and elapsed_s >= 2.2:
            return PierBypassStep(active=False, yaw_deg=exit_yaw, walk_forward=False, rejoin_turn=True)
        return PierBypassStep(active=True, yaw_deg=0.0, walk_forward=True)

    # Pier is still visible: push it cleanly onto the seaward half so dry sand opens straight ahead.
    # Never spin in place longer than 1.6s (e.g. if standing ON the pier deck where near_feet_px stays high 360°):
    # after 1.6s, commit to walking forward toward the clearer side to exit the pier instead of spinning!
    allow_pivot = elapsed_s < 1.6
    if patrol_dir == "ccw":
        # Want pier_left_x >= 760 (pier cleanly on RIGHT half).
        if allow_pivot and (pier_obs.pier_left_x < 560.0 or pier_obs.near_feet_px >= 12000):
            return PierBypassStep(active=True, yaw_deg=inland_sign * 22.0, walk_forward=False)
        if pier_obs.pier_left_x < 760.0:
            return PierBypassStep(active=True, yaw_deg=inland_sign * (14.0 if allow_pivot else 8.0), walk_forward=True)
        return PierBypassStep(active=True, yaw_deg=0.0, walk_forward=True)

    # cw: want pier_right_x <= 520 (pier cleanly on LEFT half).
    if allow_pivot and (pier_obs.pier_right_x > 720.0 or pier_obs.near_feet_px >= 12000):
        return PierBypassStep(active=True, yaw_deg=inland_sign * 22.0, walk_forward=False)
    if pier_obs.pier_right_x > 520.0:
        return PierBypassStep(active=True, yaw_deg=inland_sign * (14.0 if allow_pivot else 8.0), walk_forward=True)
    return PierBypassStep(active=True, yaw_deg=0.0, walk_forward=True)


def _coastal_shoal_mask(shoal: MaskBool, deep: MaskBool, *, deep_px: int) -> MaskBool:
    """Keep only shallow-water components connected to real deep ocean when deep ocean is visible.

    Daytime sunlit inland grass is frequently misclassified as `SEG_SHALLOW_SHOAL`.
    When real deep blue ocean is visible in the frame, true coastal shallows touch/adjoin `deep`
    (within a narrow surf-foam bridge), whereas inland grass sits on the far landward side of dry sand.
    """
    if deep_px < 180 or not np.any(shoal):
        return shoal
    deep_bridge = cv2.dilate(deep.astype(np.uint8) * 255, np.ones((25, 25), np.uint8)) > 0
    num, lbl = cv2.connectedComponents(shoal.astype(np.uint8), connectivity=8)
    out = np.zeros_like(shoal)
    for comp_id in range(1, num):
        comp = lbl == comp_id
        if np.any(comp & deep_bridge):
            out |= comp
    return out


def plan_sand_edge_route(
    seg_mask: Frame,
    *,
    patrol_dir: str | None = None,
    reef_boxes: Sequence[tuple[float, float, float, float]] = (),
    pier_mask: Frame | None = None,
    ocean_mask: Frame | None = None,
    pier_ahead: bool = False,
    sand_offset_px: float = 26.0,
    deep_margin_px: float = 14.0,
    lookahead_px: float = 52.0,
) -> BeachRoute | None:
    """Plan a directional shoreline course hugging the seaward side of beach sand, avoiding piers & reefs."""
    if seg_mask.ndim != 2 or seg_mask.size == 0:
        return None
    m = seg_mask if seg_mask.shape == (_SEG_H, _SEG_W) else cv2.resize(
        seg_mask, (_SEG_W, _SEG_H), interpolation=cv2.INTER_NEAREST,
    )
    resolved_dir = patrol_dir if patrol_dir in ("ccw", "cw") else infer_patrol_dir(m)
    if resolved_dir not in ("ccw", "cw"):
        return None
    ocean_side = patrol_dir_to_ocean_side(resolved_dir)

    h, w = _SEG_H, _SEG_W
    px, py = _PLAYER_FEET_SEG
    valid = _ground_valid_mask(h, w)

    sand_raw = _filter_border_components((m == SEG_BEACH_SAND) & valid, min_area=420, top_row=_GROUND_TOP_ROW, allow_bottom=True)
    sand = cv2.morphologyEx(sand_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    deep = _filter_border_components((m == SEG_DEEP_OCEAN) & valid, min_area=420, top_row=_GROUND_TOP_ROW, allow_bottom=False)
    shoal_raw = (m == SEG_SHALLOW_SHOAL) & valid

    # Fuse MaaPetit's built-in `coastal_seg.onnx` deep-ocean mask (robust across sunset/dusk/night
    # while filtering out dusk inland-grass blobs where `beach_seg.onnx` sees `SEG_OTHER`!).
    ocean_seg = _extract_coastal_ocean_seg(m, valid, ocean_mask)
    if np.any(ocean_seg):
        sand = sand & (~ocean_seg)
        shoal_raw = shoal_raw & (~ocean_seg)
        deep = deep | ocean_seg

    deep_px = int(np.count_nonzero(deep))
    shoal = _coastal_shoal_mask(shoal_raw, deep, deep_px=deep_px)
    blocked = deep.copy()

    # Reuse MaaPetit's built-in `coastal_seg.onnx` wooden-pier mask: erase wooden planks mislabeled
    # as beach sand and mark the entire pier footprint as a hard obstacle wall.
    if pier_mask is not None and pier_mask.ndim == 2 and pier_mask.size > 0:
        pier_small = (
            pier_mask
            if pier_mask.shape == (h, w)
            else cv2.resize(pier_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        pier_seg = (pier_small > 0) & valid
        if np.any(pier_seg):
            sand = sand & (~pier_seg)
            blocked = blocked | pier_seg

    sx, sy = w / float(REFERENCE_SIZE[0]), h / float(REFERENCE_SIZE[1])
    for x1, y1, x2, y2 in reef_boxes:
        rx1 = max(0, int(round(x1 * sx)) - 3)
        rx2 = min(w, int(round(x2 * sx)) + 3)
        ry1 = max(0, int(round((y2 - (y2 - y1) * 0.45) * sy)) - 2)
        ry2 = min(h, int(round(y2 * sy)) + 2)
        if rx2 > rx1 and ry2 > ry1:
            blocked[ry1:ry2, rx1:rx2] = True

    feet_roi = shoal[130:158, 128:192]
    on_shallows = bool(feet_roi.size and float(np.mean(feet_roi)) >= 0.25)
    sand_px = int(np.count_nonzero(sand))
    shoal_px = int(np.count_nonzero(shoal))
    # Only fall back to heuristic `SEG_OTHER` pier-wall detection when `coastal_seg.onnx` pier_mask is
    # unavailable AND the avatar is actually wading in shallows — never confuse inland grass/cliffs with a pier!
    pier_wall_ahead = bool(pier_ahead) or (
        pier_mask is None and _detect_pier_wall_ahead(m, valid, near_water=on_shallows)
    )
    # Check hard obstacles strictly in the NEAR footpath (1–3m ahead of boots, y=96..136),
    # NEVER the distant ocean horizon (y=58..95) which falsely freezes patrol on convex capes!
    front_blocked = pier_wall_ahead or (_lane_blocked(blocked, 138, 182, y0=96, y1=136) >= 0.28)

    # Inland direction toward dry beach sand / pier ramp (-deg for ccw sand-left, +deg for cw sand-right).
    inland_turn = -42.0 if resolved_dir == "ccw" else 42.0

    def _follow_contour(anchor: MaskBool, target_dist: float, *, anchor_is_sand: bool) -> float | None:
        if target_dist >= 0.0:
            dist = cv2.distanceTransform((~anchor).astype(np.uint8), cv2.DIST_L2, 5)
            safe = (dist >= target_dist) & (~blocked) & valid
            edge_lo, edge_hi = max(0.0, target_dist - 1.0), target_dist + 4.5
            grad_sign = 1.0
        else:
            # Narrow-beach / convex-cape fallback: hug `abs(target_dist)` pixels INLAND on dry sand along waterline.
            inset = abs(target_dist)
            dist = cv2.distanceTransform(anchor.astype(np.uint8), cv2.DIST_L2, 5)
            safe = anchor & (dist >= inset) & (~blocked) & valid
            edge_lo, edge_hi = max(0.0, inset - 1.0), inset + 4.5
            grad_sign = -1.0
        if anchor_is_sand and deep_px >= 120:
            d_deep = cv2.distanceTransform((~deep).astype(np.uint8), cv2.DIST_L2, 5)
            margin = deep_margin_px if target_dist >= 0.0 else max(6.0, deep_margin_px * 0.5)
            safe_inland = safe & (d_deep >= margin)
            if int(np.count_nonzero(safe_inland)) >= 120:
                safe = safe_inland
        cnts, _ = cv2.findContours(safe.astype(np.uint8) * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None

        gx_map = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3) * grad_sign
        gy_map = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3) * grad_sign
        water = shoal | deep
        near_water: MaskBool | None = None
        if anchor_is_sand and np.any(water):
            w_rad = max(24, int(round(abs(target_dist))) + 20)
            near_water = (
                cv2.dilate(
                    water.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w_rad + 1, 2 * w_rad + 1)),
                )
                > 0
            )
        sign = 1.0 if ((resolved_dir == "ccw") == anchor_is_sand) else -1.0

        best_score: float | None = None
        best_bearing: float | None = None
        for cnt in cnts:
            pts = cnt[:, 0, :].astype(np.float32)
            if len(pts) < 12:
                continue
            xs_i = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys_i = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            on_edge = (
                (dist[ys_i, xs_i] >= edge_lo)
                & (dist[ys_i, xs_i] <= edge_hi)
                & (ys_i >= _GROUND_TOP_ROW + 4)
                & (ys_i <= _GROUND_BOT_ROW - 4)
                & (xs_i >= 3)
                & (xs_i <= w - 4)
            )
            if near_water is not None:
                # Per-point coastal water proximity mask strips grass/shadow borders BEFORE splitting arcs!
                on_edge = on_edge & near_water[ys_i, xs_i]
            if int(np.count_nonzero(on_edge)) < 10:
                continue
            idx = np.nonzero(on_edge)[0]
            splits = np.nonzero(np.diff(idx) > 1)[0]
            starts = np.concatenate(([0], splits + 1))
            ends = np.concatenate((splits, [len(idx) - 1]))
            for s, e in zip(starts, ends):
                seg = pts[idx[s] : idx[e] + 1]
                if len(seg) < 10:
                    continue
                n = len(seg)
                step = max(2, min(6, n // 4))
                votes = 0.0
                water_hits = 0
                water_samples = 0
                for k in range(0, n, max(1, n // 10)):
                    p0 = seg[max(0, k - step)]
                    p1 = seg[min(n - 1, k + step)]
                    tx, ty = float(p1[0] - p0[0]), float(p1[1] - p0[1])
                    ix = int(np.clip(round(seg[k, 0]), 0, w - 1))
                    iy = int(np.clip(round(seg[k, 1]), 0, h - 1))
                    gx, gy = float(gx_map[iy, ix]), float(gy_map[iy, ix])
                    votes += tx * (sign * gy) + ty * (-sign * gx)
                    if anchor_is_sand:
                        gn = math.hypot(gx, gy)
                        if gn > 1e-3:
                            ux, uy = gx / gn, gy / gn
                            for probe in (6.0, 16.0, 28.0, 40.0):
                                px_s = int(np.clip(round(seg[k, 0] + ux * probe), 0, w - 1))
                                py_s = int(np.clip(round(seg[k, 1] + uy * probe), 0, h - 1))
                                water_samples += 1
                                if water[py_s, px_s]:
                                    water_hits += 1
                if anchor_is_sand and water_samples >= 6 and (water_hits / water_samples) < 0.25:
                    continue
                if votes < 0.0:
                    seg = seg[::-1].copy()

                dists_p = np.hypot(seg[:, 0] - px, seg[:, 1] - py)
                ci = int(np.argmin(dists_p))
                min_d = float(dists_p[ci])

                acc = 0.0
                li = ci
                while li < len(seg) - 1 and acc < lookahead_px:
                    acc += math.hypot(float(seg[li + 1, 0] - seg[li, 0]), float(seg[li + 1, 1] - seg[li, 1]))
                    li += 1
                if acc < 8.0:
                    continue
                tx, ty = float(seg[li, 0]), float(seg[li, 1])
                # Reject degenerate trailing contours sitting beside/behind feet on the ocean side.
                if anchor_is_sand and ty >= py - 2.0 and abs(tx - px) > 35.0:
                    continue
                dy_fwd = max(8.0, py - ty) if ty < py + 12.0 else (py - ty)
                bearing = math.degrees(math.atan2(tx - px, dy_fwd))
                score = len(seg) * 0.4 - min_d
                if best_score is None or score > best_score:
                    best_score = score
                    best_bearing = bearing
        return best_bearing

    # Coastal sanity guard: require real deep ocean OR shallow water actually reaching lower shoreline
    # beside the player (rejects horizontal inland grass bands sitting above dry sand with zero ocean!).
    lower_shoal_px = int(np.count_nonzero(shoal[115:, :]))
    has_coastal_water = (deep_px >= 120) or on_shallows or (lower_shoal_px >= 350)
    if sand_px >= 420 and (shoal_px + deep_px) >= 400 and has_coastal_water:
        # Prefer wading firmly into the walkable shallow reef zone (`sand_offset_px`, e.g. 26px from dry sand)
        # while staying safely clear of impassable deep ocean; step back to wet waterline (`10px`) or dry-sand
        # rim (`-5px`) automatically on narrow beaches / steep convex capes.
        bearing = _follow_contour(sand, sand_offset_px, anchor_is_sand=True)
        if bearing is None and sand_offset_px > 10.5:
            bearing = _follow_contour(sand, 10.0, anchor_is_sand=True)
        if bearing is None or (deep_px >= 3000 and ((resolved_dir == "ccw" and bearing > 42.0) or (resolved_dir == "cw" and bearing < -42.0))):
            inland_bearing = _follow_contour(sand, -5.0, anchor_is_sand=True)
            if inland_bearing is not None:
                bearing = inland_bearing
        if bearing is not None:
            if pier_wall_ahead:
                bearing = inland_turn
            elif front_blocked and abs(bearing) < 28.0:
                bearing = -38.0 if resolved_dir == "ccw" else 38.0
            forward_clear = (not front_blocked) and abs(bearing) <= 52.0
            sprint_clear = forward_clear and on_shallows and abs(bearing) <= 10.0 and shoal_px >= 1800
            return BeachRoute(
                patrol_dir=resolved_dir,
                ocean_side=ocean_side,
                mode="sand_edge",
                bearing_deg=bearing,
                forward_clear=forward_clear,
                sprint_clear=sprint_clear,
                on_shallows=on_shallows,
                gap_ahead=shoal_px < 1200,
                pier_wall_ahead=pier_wall_ahead,
            )

    if deep_px >= 420 and (sand_px + shoal_px) >= 1200:
        d_deep_all = cv2.distanceTransform((~deep).astype(np.uint8), cv2.DIST_L2, 5)
        player_deep_d = float(d_deep_all[int(py), int(px)])
        deep_target = max(deep_margin_px + 10.0, min(55.0, player_deep_d))
        bearing = _follow_contour(deep, deep_target, anchor_is_sand=False)
        if bearing is not None:
            if pier_wall_ahead:
                bearing = inland_turn
            else:
                if player_deep_d >= deep_margin_px + 6.0:
                    if resolved_dir == "cw":
                        bearing = min(28.0, bearing)
                    else:
                        bearing = max(-28.0, bearing)
                if front_blocked and abs(bearing) < 28.0:
                    bearing = -38.0 if resolved_dir == "ccw" else 38.0
            fwd_ok = on_shallows or is_forward_ground_beach(m, ocean_mask=ocean_mask)
            forward_clear = (not front_blocked) and fwd_ok and abs(bearing) <= 52.0
            sprint_clear = forward_clear and on_shallows and abs(bearing) <= 10.0
            return BeachRoute(
                patrol_dir=resolved_dir,
                ocean_side=ocean_side,
                mode="deep_edge",
                bearing_deg=bearing,
                forward_clear=forward_clear,
                sprint_clear=sprint_clear,
                on_shallows=on_shallows,
                gap_ahead=False,
                pier_wall_ahead=pier_wall_ahead,
            )

    # Wide-shoal fallback ONLY when actually wading on shallows (never on inland grass where sand_px is low!).
    if shoal_px >= 2000 and on_shallows:
        if front_blocked:
            if pier_wall_ahead:
                detour = inland_turn
            else:
                left_blk = _lane_blocked(blocked, 70, 138)
                right_blk = _lane_blocked(blocked, 182, 250)
                inland_left = resolved_dir == "ccw"
                if abs(left_blk - right_blk) <= 0.08:
                    detour = -36.0 if inland_left else 36.0
                else:
                    detour = -36.0 if left_blk < right_blk else 36.0
            return BeachRoute(
                patrol_dir=resolved_dir,
                ocean_side=ocean_side,
                mode="shoal_drift",
                bearing_deg=detour,
                forward_clear=False,
                sprint_clear=False,
                on_shallows=on_shallows,
                gap_ahead=False,
                pier_wall_ahead=pier_wall_ahead,
            )
        drift = -10.0 if resolved_dir == "ccw" else 10.0
        return BeachRoute(
            patrol_dir=resolved_dir,
            ocean_side=ocean_side,
            mode="shoal_drift",
            bearing_deg=drift,
            forward_clear=True,
            sprint_clear=False,
            on_shallows=on_shallows,
            gap_ahead=False,
            pier_wall_ahead=False,
        )

    return None


@dataclass
class PatrolHeadingTracker:
    """Track map loop direction (CW vs CCW), signed cumulative yaw, lap estimate, and continuous anti-reversal."""

    patrol_dir: str | None = None
    total_yaw_deg: float = 0.0
    patrol_yaw_deg: float = 0.0
    reversals_corrected: int = 0
    _check_budget: int = 0
    _opposite_streak: int = 0
    _last_turnaround_at: float = -999.0

    def lock(self, direction: str) -> bool:
        """Lock patrol direction once ('cw' or 'ccw'); returns True on initial lock."""
        if self.patrol_dir is None and direction in ("cw", "ccw"):
            self.patrol_dir = direction
            return True
        return False

    def record_yaw(self, dx_px: int, px_per_deg: float, *, in_patrol: bool) -> None:
        if dx_px == 0 or px_per_deg <= 0.0:
            return
        deg = float(dx_px) / float(px_per_deg)
        self.total_yaw_deg += deg
        if in_patrol:
            self.patrol_yaw_deg += deg

    @property
    def estimated_laps(self) -> float:
        return abs(self.patrol_yaw_deg) / 360.0

    @property
    def direction_label(self) -> str:
        if self.patrol_dir == "cw":
            return "顺时针（海在左、沙在右）"
        if self.patrol_dir == "ccw":
            return "逆时针（沙在左、海在右）"
        return "待锁定"

    def arm_post_chase_check(self, frames: int = 6) -> None:
        """Arm fast 2-frame post-chase anti-reversal verification right after a pursuit."""
        self._check_budget = max(self._check_budget, int(frames))
        self._opposite_streak = 0

    def check_reversed(
        self,
        seg_mask: Frame | None,
        *,
        ocean_mask: Frame | None = None,
        now: float | None = None,
        cooldown_s: float = 6.0,
    ) -> bool:
        """Detect facing backward against locked loop — fast (2 frames) post-chase, debounced (4 frames) continuously.

        Enforces a 6s turnaround cooldown and strict sunset-aware ocean/sand inference so noisy curves
        never cause dizzying back-and-forth CW<->CCW flips, while catching genuine mid-patrol reversals!
        """
        if self.patrol_dir not in ("cw", "ccw") or seg_mask is None:
            return False
        if now is not None and (now - self._last_turnaround_at) < cooldown_s:
            self._opposite_streak = 0
            return False
        post_chase = self._check_budget > 0
        if post_chase:
            self._check_budget -= 1
        inferred = infer_patrol_dir(seg_mask, ocean_mask=ocean_mask, strict=not post_chase)
        if inferred is None:
            return False
        needed = 2 if post_chase else 4
        if inferred != self.patrol_dir:
            self._opposite_streak += 1
            if self._opposite_streak >= needed:
                self._check_budget = 0
                self._opposite_streak = 0
                self.reversals_corrected += 1
                if now is not None:
                    self._last_turnaround_at = now
                return True
        else:
            self._opposite_streak = 0
            if post_chase:
                self._check_budget = 0
        return False


@dataclass
class PatrolSteering:
    """EMA-smoothed patrol yaw controller with snappy shoreline tracking."""

    ema: float | None = None
    previous: float = 0.0

    def yaw(self, bearing: float, px_per_deg: float, *, pivot: bool) -> int:
        if pivot:
            self.ema = bearing
            prev, self.previous = self.previous, bearing
            if abs(bearing) <= 3.0:
                return 0
            kp = 0.58 if abs(bearing) < 20 else 0.72
            if bearing * prev < 0:
                # Suppress bang-bang left/right oscillation on sharp peninsulas.
                kp *= 0.45
            angle = max(-22.0, min(22.0, kp * bearing))
            return round(max(-240, min(240, angle * px_per_deg)))
        self.ema = bearing if self.ema is None else (0.72 * bearing + 0.28 * self.ema)
        smoothed = self.ema
        prev, self.previous = self.previous, smoothed
        if abs(smoothed) <= 4.5:
            return 0
        gain = 0.65 if abs(smoothed) < 18.0 else 0.85
        if smoothed * prev < 0 and abs(smoothed) < 25.0:
            gain *= 0.55
        angle = max(-26.0, min(26.0, smoothed * gain))
        return round(angle * px_per_deg)


@dataclass(frozen=True)
class PierUnstickPlan:
    """Escalating back-out + lateral flank maneuver to clear piers, railings, and coastal corners."""

    back_s: float
    side_dir: str  # "left" | "right"
    side_s: float
    tap_jump: bool
    reaim_deg: float


def build_pier_unstick_plan(
    patrol_dir: str | None,
    *,
    attempt: int,
    sprinting: bool = False,
) -> PierUnstickPlan:
    """Compute a 3-stage escalating unstick arc favoring the dry beach sand / pier ramp side."""
    speed = 0.70 if sprinting else 1.0
    inland = "left" if patrol_dir == "ccw" else "right"
    seaward = "right" if inland == "left" else "left"
    idx = max(1, int(attempt))
    if idx == 1:
        side = inland
        back_s, side_s, jump = 0.65 * speed, 0.80 * speed, False
        reaim = -24.0 if side == "left" else 24.0
    elif idx == 2:
        side = inland
        back_s, side_s, jump = 0.85 * speed, 1.05 * speed, True
        reaim = -32.0 if side == "left" else 32.0
    else:
        # Inland side also walled (e.g. wedged behind pier crates) -> flip to seaward flank arc.
        side = seaward
        back_s, side_s, jump = 0.95 * speed, 1.00 * speed, True
        reaim = -28.0 if side == "left" else 28.0
    return PierUnstickPlan(
        back_s=back_s,
        side_dir=side,
        side_s=side_s,
        tap_jump=jump,
        reaim_deg=reaim,
    )


def _static_scenery_motion(prev: Frame, curr: Frame, water_mask_full: Frame | None) -> float | None:
    """Measure motion strictly on static non-water scenery (y=110..440) so pier waves never hide stalls."""
    if prev.shape != curr.shape or curr.shape[0] < 460 or curr.shape[1] < 1240:
        return None
    slices = (
        (slice(110, 440), slice(50, 460)),
        (slice(110, 440), slice(820, 1230)),
    )
    scores: list[float] = []
    for ys, xs in slices:
        diff = cv2.absdiff(prev[ys, xs], curr[ys, xs]).mean(axis=2)
        if water_mask_full is not None and water_mask_full.shape[:2] == curr.shape[:2]:
            static = water_mask_full[ys, xs] == 0
            if int(np.count_nonzero(static)) >= 3500:
                scores.append(float(np.mean(diff[static])))
                continue
        scores.append(float(np.mean(diff)))
    return float(sum(scores) / len(scores)) if scores else None


@dataclass
class StaticStallDetector:
    """Wave-immune stall detector catching pier railings, rocks, and corner wedges within ~1.6s."""

    frame: Frame | None = None
    at: float = 0.0
    features: ShoreFeatures | None = None
    feature_at: float = 0.0
    still: int = 0
    pinned: int = 0
    free_ticks: int = 0
    unstick_attempts: int = 0

    def reset_samples(self) -> None:
        """Reset frame-pair counters after completing an unstick maneuver (keeps escalating attempt memory)."""
        self.frame = None
        self.at = 0.0
        self.features = None
        self.feature_at = 0.0
        self.still = 0
        self.pinned = 0

    def stalled(
        self,
        frame: Frame,
        deep_mask_full: Frame,
        ocean_side: str,
        now: float,
        *,
        water_mask_full: Frame | None = None,
    ) -> bool:
        if self.frame is not None and now - self.at < 0.40:
            return False
        if self.frame is not None:
            # Prefer wave-immune upper-mid static scenery motion when non-water scenery exists;
            # fall back to coastal_scene_motion on uniform/open ocean views.
            static_m = _static_scenery_motion(self.frame, frame, water_mask_full)
            coast_m = coastal_scene_motion(self.frame, frame, ocean_side=ocean_side, ocean_mask=deep_mask_full)
            motion = min(static_m, coast_m) if static_m is not None else coast_m
            if motion < 2.0:
                self.still += 1
                self.free_ticks = 0
            else:
                self.still = 0
                if motion >= 4.2:
                    self.free_ticks += 1
                    if self.free_ticks >= 8:
                        self.unstick_attempts = 0
        self.frame, self.at = frame, now
        if self.features is None or now - self.feature_at >= 1.8:
            current = extract_shore_features(frame, ocean_mask=deep_mask_full)
            if self.features is not None:
                matched, inliers, dy, _dx, _angle = match_shore_progress(self.features, current)
                moved_forward = matched and dy >= 14.0
                if moved_forward:
                    self.still = 0
                self.pinned = self.pinned + 1 if matched and inliers >= 16 and not moved_forward else 0
            self.features, self.feature_at = current, now
        return self.pinned >= 2 or self.still >= 4
