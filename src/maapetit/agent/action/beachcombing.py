"""沿海钓外沿俯视巡逻，转向浅滩查看目标并按种类追捕。"""
from __future__ import annotations

from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import time as wall_time
from typing import Literal

import cv2
from maa.custom_action import CustomAction
import numpy as np

from maapetit.agent.beachcombing.contour import (
    SurveyClock,
    clear_of_pier,
    level_water_ahead,
    scan_candidate,
    shoal_lane_clear,
    survey_yaw,
)
from maapetit.agent.beachcombing.navigation import (
    BeachRoute,
    PatrolHeadingTracker,
    PatrolSteering,
    ShoreHint,
    StaticStallDetector,
    build_pier_unstick_plan,
    compute_pier_bypass_step,
    detour_ground_clear,
    faces_seagrass_edge,
    heal_beach_seg_mask,
    infer_patrol_dir,
    is_beach_underfoot,
    is_pier_blocking_oblique,
    ocean_side_to_patrol_dir,
    path_hits_deep_ocean,
    patrol_dir_to_ocean_side,
    pier_forward_sand,
    pier_sand_flank,
    plan_sand_edge_route,
    shore_recovery_hint,
)
from maapetit.agent.beachcombing.path_memory import CoastalPathMemory
from maapetit.agent.beachcombing.reef import ReefOrbiter, compute_reef_avoidance, reef_apf_avoidance_deg
from maapetit.agent.beachcombing.sand_return import SandReturn, rejoin_yaw, sand_return_keys
from maapetit.agent.beachcombing.species import ChaseContext, SpeciesDecision, SpeciesStrategy, get_species_strategy
from maapetit.agent.beachcombing.tool import TongsEquipVision, ensure_tongs_equipped
from maapetit.agent.beachcombing.tracking import (
    CLAWED_LOBSTER,
    CRABS,
    FLEEING_SMALL,
    LANGOUSTINE,
    LOBSTERS,
    LOBSTER_WARNINGS,
    ChaseHeading,
    ChaseSteering,
    ClawedLobsterLock,
    PreemptDebouncer,
    TargetKalman2D,
    compute_chase_steering,
    desired_overhead_pitch,
    in_catch_zone,
    is_clamp_sweet_spot,
    is_distant_clawed_side,
    is_near_level_target,
    is_patrol_target,
    lobster_warning,
    match_clawed_warning,
    match_crab_after_turn,
    match_target,
    occlusion_search_turn,
    project_oblique_shift,
    quantize_wasd_8way,
    reacquire_fast_target,
    select_priority_target,
    should_preempt_target,
    target_overlaps_player,
    track_crab_patch,
)
from maapetit.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
    BeachDetection,
    BeachDetectorAI,
    BeachSegmenterAI,
    get_beach_detector,
    get_beach_segmenter,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_ai import CoastalSegmenterAI, PierDetected, analyze_pier_obstacle, get_coastal_segmenter
from maapetit.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    CoastalAdaptiveTracker,
    ahead_corridor_water_ratio,
    ahead_horizon_ocean_ratio,
    coastal_scene_motion,
    contour_2d_steer_step,
    detect_ocean_side,
    extend_ocean_with_surf,
    extract_shore_features,
    fishing_contour_options,
    match_shore_progress,
    plan_coastal_contour_2d,
    segment_coastal_scene,
    should_contour_2d_sprint,
)
from maapetit.agent import debug_hud
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.file_io import read_json, write_json
from maapetit.agent.fishing_shared import (
    FallbackEatRecovered,
    FallbackEatStopped,
    FishingModeConfig,
    StaminaExhausted,
    check_network_guard,
    ensure_stamina,
    try_fallback_eat,
)
from maapetit.agent.fishing_vision import (
    CATCH_TOAST_STACK_ROI,
    CENTER_TOAST_ROI,
    DIALOGUE_CATCH_MIN_OCR_SCORE,
    DIALOGUE_TEXT_ROI,
    MAX_EAT_ATTEMPTS,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    NO_STAMINA_KEYWORDS,
    FishingVision,
    detect_incoming_call_popup,
    filter_catch_ocr_hits,
    has_fishing_blocking_popup_cue,
    is_map_overlay_frame,
    score_catch_toast_frame,
    wait_for_catch_dialogue_settle,
)
from maapetit.agent.food_vision import FoodVision
from maapetit.agent.game_keys import Binding
from maapetit.agent.game_view import DisplayProfile, scale_bottom_anchored_roi
from maapetit.agent.harvest_stats import HarvestSessionTracker
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.beacon_nav import SPRINT_GLOW_ROI, VK_LSHIFT, VK_SPACE, _is_sprinting
from maapetit.agent.navigation.controller import (
    MAX_CAMERA_PIXELS,
    ForegroundInput,
    relative_camera,
)
from maapetit.agent.network_recovery import NetworkFatal, NetworkReconnectGuard, NetworkRecovered, NetworkStopped
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped, task_time
from maapetit.agent.tongs_vision import CATCH_FAST_ROI, TongsVision
from maapetit.paths import app_root


# Five -200 dy steps lift a steep top-down view to the standard oblique beachcombing view.
_LEVEL_DY = 1000
_LEVEL_FEET_Y = 540
_PITCH_STEP = 200
_NEAR_STEP = 140
_SNEAK_PITCH_STEP = 60
_SNEAK_SIDE_STEP_S = 0.12
_SNEAK_FACE_STEP_S = 0.06
_LANGOUSTINE_STEP_INTERVAL_S = 3.0
_LANGOUSTINE_STEP_S = 0.10
_LOWERED_ADVANCE_S = 2.0
_YAW_PX_PER_DEG = 8.0  # 720 px per quarter turn at the reference camera sensitivity.
_MAX_INITIAL_LOOKS = 12
_INITIAL_LOOK_DEG = 360.0 / _MAX_INITIAL_LOOKS
_SCAN_RETRY_S = 12.0
_MAX_MISSES = 12
_PROMPT_LOCK_S = 1.5
_PROMPT_POLL_S = 0.024
_SURVEY_SETTLE_S = 0.16
# The level-view trial covered about 40–45 degrees in 680 relative pixels.
# Keep the local survey calibration independent of chase and fishing steering.
_SURVEY_PX_PER_DEG = 15.0
_SURVEY_STEPS = 5
_RING_STEPS = 8
_VIEW_SETTLE_S = 0.05
_TARGET_TIMEOUT = 120.0
_TARGET_RETRY_DELAY = 5.0
_APPROACH_YAW_RUN_DEG = 26.0
_APPROACH_YAW_PIVOT_DEG = 42.0
_APPROACH_YAW_ARRIVAL_DEG = 14.0
_SPRINT_HYSTERESIS_S = 0.25
_CONFIRM_TIMEOUT = 2.8
_MAX_RECHASES = 2
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)
_SPACE_BINDING = Binding("key", VK_SPACE)
_MOVEMENT = ("forward", "backward", "left", "right")
# Reject decorative objects misclassified as shrimp or crabs, particularly on dry sand.
_SMALL_SEAFOOD_MIN_CONF = 0.45
_SMALL_RECHASE_MIN_CONF = 0.38
_SMALL_DRY_SAND_MIN_CONF = 0.72
_PATROL_DIRS = frozenset(("auto", "ccw", "cw"))
_LEGACY_TARGET_MODES = frozenset(("all", "small", "lobster", "langoustine"))

_BEACH_MODE = FishingModeConfig(mode_label="赶海")
# Re-exported module aliases preserving backward compatibility for tests and diagnostics.
_PatrolSteering = PatrolSteering
_Progress = StaticStallDetector
select_target = select_priority_target


@dataclass(frozen=True)
class _Options:
    max_catches: int = 20
    confidence: float = 0.25
    target_mode: str = "all"
    patrol_direction: str = "auto"
    auto_eat: bool = True
    record_harvest: bool = True
    debug: bool = False
    patrol_only: bool = False
    contour_patrol: bool = True

    @classmethod
    def parse(cls, params: Mapping[str, object]) -> _Options:
        mode = str(params.get("target_mode", "all")).strip().lower()
        direction = str(params.get("patrol_direction", "auto")).strip().lower()
        count = int(str(params.get("max_catches", 20)))
        if "confidence" in params:
            confidence = float(str(params["confidence"]))
        else:
            confidence = float(str(params.get("confidence_percent", 25))) / 100
        if (
            mode not in _LEGACY_TARGET_MODES
            or direction not in _PATROL_DIRS
            or not 1 <= count <= 999
            or not 0.01 <= confidence <= 1.0
        ):
            raise ValueError("请检查赶海目标、巡航方向、数量 (1–999) 和置信度 (1%–100%)。")
        patrol_only = params.get("patrol_only") is True
        return cls(
            max_catches=count,
            confidence=confidence,
            # Old draft presets may still send the removed species selector.
            target_mode="all",
            patrol_direction=direction,
            auto_eat=not patrol_only and params.get("auto_eat", True) is True,
            record_harvest=not patrol_only and params.get("record_harvest", True) is True,
            patrol_only=patrol_only,
            contour_patrol=params.get("contour_patrol") is not False,
            debug=params.get("debug") is True,
        )


# 取自 client/src/data/handbook/creatures.json 的 shore 条目，用于去重确认赶海收获。
_SHORE_NAMES = (
    ("豆形拳蟹", "Pea Pebble Crab", "豆形拳蟹"), ("螯龙虾", "True Lobster", "螯龍蝦"),
    ("锦绣龙虾", "Ornate Rock Lobster", "錦繡龍蝦"), ("寄居蟹", "Hermit Crab", "寄居蟹"),
    ("虎纹对虾", "Tiger Prawn", "虎紋對蝦"), ("海胆", "Sea Urchin", "海膽"),
    ("医生虾", "Skunk Cleaner Shrimp", "清潔蝦"), ("正直爱洁蟹", "Red Egg Crab", "正直愛潔蟹"),
    ("心鸟蛤", "Heart Cockle", "雞心蛤"), ("裸掌盾牌蟹", "Flat Rock Crab", "裸掌盾牌蟹"),
    ("蓝礼服海胆", "Tuxedo Sea Urchin", "高腰海膽"), ("皮皮虾", "Mantis Shrimp", "蝦蛄"),
    ("绿海胆", "Green Sea Urchin", "綠海膽"), ("红斑新岩瓷蟹", "Red Spotted Porcelain Crab", "紅斑新岩瓷蟹"),
    ("杂色龙虾", "Painted Lobster", "雜色龍蝦"), ("珠贝", "Pearl Oyster", "珠貝"),
    ("海神后海螯虾", "Neptune Lobster", "海神後海螯蝦"), ("蜜蜂虾", "Striped Bumblebee Shrimp", "蜜蜂蝦"),
    ("火焰海胆", "Fire Urchin", "火焰海膽"), ("蓝巨海菊蛤", "Multicolored Spiny Oyster", "藍巨海菊蛤"),
    ("密刺盲龙虾", "Spiny Blind Lobster", "盲眼多螯蝦"), ("深海珊瑚蟹", "Deep-Sea Coral Crab", "深海梯形蟹"),
    ("胜利黎明蟹", "Moon Crab", "頑強黎明蟹"), ("红纹寄居蟹", "Striped Hermit Crab", "溝紋纖毛寄居蟹"),
    ("六腕辐射海星", "Six-Rayed Star", "六腕輻射海星"), ("糖果条纹虾", "Candy-Striped Shrimp", "糖果條紋蝦"),
    ("彩虹螳螂虾", "Rainbow Mantis Shrimp", "彩虹螳螂蝦"), ("青蟹", "Black Crab", "鋸緣青蟹"),
    ("海燕海星", "Cushion Star", "海燕海星"), ("美人虾", "Banded Coral Shrimp", "美人蝦"),
    ("汉堡贝", "Thorny Oyster", "漢堡貝"), ("红石蟹", "Sally Lightfoot Crab", "紅石蟹"),
    ("玫瑰龙虾", "Pink Spiny Lobster", "玫瑰龍蝦"), ("紫海扇蛤", "Purple Scallop", "紫色海扇蛤"),
    ("天使红虾", "Angel Red Shrimp", "天使紅蝦"), ("海葵岩虾", "Magnificent Anemone Shrimp", "海葵岩蝦"),
    ("机械虾", "Hingebeak Shrimp", "機械蝦"), ("女神鸟尾蛤", "Ribbed Cockle", "女神鳥尾蛤"),
    ("斑马螳螂虾", "Zebra Mantis Shrimp", "斑馬蝦蛄"), ("扁趾寄居蟹", "Flat‑Clawed Hermit Crab", "扁長細螯寄居蟹"),
    ("太阳海星", "Morning Sun Star", "太陽海星"), ("波纹龙虾", "Scalloped Spiny Lobster", "波紋龍蝦"),
    ("密毛龙虾", "Pronghorn Spiny Lobster", "密毛龍蝦"), ("招潮蟹", "Fiddler Crab", "招潮蟹"),
    ("梭子蟹", "Flower Crab", "梭子蟹"), ("雀尾螳螂虾", "Peacock Mantis Shrimp", "雀尾螳螂蝦"),
    ("盘鲍", "Disk Abalone", "九孔"), ("海仙人掌", "Sea Cactus", "海仙人掌"),
    ("水晶蟹", "Crystal Crab", "水晶蟹"), ("掌头海葵", "Bubble-Tip Anemone", "奶嘴海葵"),
    ("秀丽硬壳寄居蟹", "Electric Blue Hermit Crab", "秀麗硬殼寄居蟹"), ("油画海扇蛤", "Royal Cloak Scallop", "油畫海扇蛤"),
    ("椰子螺", "Melo Melo", "椰子渦螺"), ("紫礁螯虾", "Purple Reef Lobster", "紫礁螯蝦"),
    ("草莓蟹", "Strawberry Crab", "草莓蟹"), ("美味优游蟹", "Blue Crab", "藍蟹"),
    ("海螯虾", "Langoustine", "海螯蝦"), ("海菠萝", "Sea Pineapple", "海鳳梨"),
    ("蓝龙虾", "Blue Lobster", "藍龍蝦"), ("竹蛏", "Razor Clam", "竹蟶"),
    ("博比特虫", "Sand Striker", "磯沙蠶"), ("十三齿琴虾蛄", "Golden Mantis Shrimp", "十三齒琴蝦蛄"),
    ("骷髅熊猫海鞘", "Skeleton Panda Sea Squirt", "骷髏熊貓海鞘"), ("红星梭子蟹", "Three-Spot Swimming Crab", "紅星梭子蟹"),
    ("普通黄道蟹", "Brown Crab", "普通黃道蟹"), ("断沟龙虾", "Red Spiny Lobster", "斷溝龍蝦"),
    ("绿岩龙虾", "Green Rock Lobster", "綠岩龍蝦"), ("眼斑龙虾", "Argus Spiny Lobster", "眼斑龍蝦"),
    ("清白招潮蟹", "Milky Fiddler Crab", "清白招潮蟹"), ("长矛龙虾", "Spear Lobster", "長矛龍蝦"),
    ("脊尾齿指虾蛄", "Keeltail Mantis Shrimp", "脊尾齒指蝦蛄"), ("白对虾", "Whiteleg Shrimp", "白對蝦"),
    ("丑招潮蟹", "Calling Fiddler Crab", "醜招潮蟹"), ("斑蘑海胆", "Stained Collector Urchin", "斑蘑海膽"),
    ("皇金鲍", "Green Abalone", "皇金鮑"), ("拥剑梭子蟹", "Red Swimming Crab", "擁劍梭子蟹"),
    ("花斑箱蟹", "Calico Box Crab", "花斑箱蟹"), ("拟海螯虾", "Deep-Sea Clawed Lobster", "擬海螯蝦"),
    ("猩猩海菊蛤", "Regal Thorny Oyster", "猩猩海菊蛤"), ("大王具足虫", "Giant Isopod", "大王具足蟲"),
    ("肥胖秃头蟹", "Round Bald Crab", "肥胖禿頭蟹"), ("疙瘩拳蟹", "Tuberculate Pebble Crab", "疙瘩拳蟹"),
    ("螯龙虾", "Clawed Lobster", "螯龍蝦"),
)


def _token(text: str) -> str:
    return re.sub(r"[^a-z\u4e00-\u9fff]", "", text.casefold())


_SPECIES = {_token(alias): row[0] for row in _SHORE_NAMES for alias in row}
_LONGEST_FIRST = sorted(_SPECIES, key=len, reverse=True)
_CATCH_CUE = re.compile(
    r"捕[获獲]了|捕捉到|(?:捉|抓|夹|夾)到|第一次(?:捕|捉|抓|夹|夾)|[焕煥]彩[个個][体體]"
    r"|^(?:caught|gotyou)|i(?:ve)?(?:just)?caught|myfirst|whatacatch|radiantvariant|caughttoday"
)


_RADIANT_CUE = re.compile(r"[焕煥]彩|radiant")
_NEW_CATCH_CUE = re.compile(r"第一次(?:捕|捉|抓|夹|夾)|myfirst|newentry")


def _toast_species_info(runtime: Runtime, frame: Frame) -> tuple[set[str], set[str]]:
    roi = CATCH_TOAST_STACK_ROI
    texts = filter_catch_ocr_hits(runtime.ocr(roi=roi, frame=frame), roi=roi)
    names: set[str] = set()
    radiant: set[str] = set()
    for text in texts:
        cleaned = re.sub(r"^(?:获得了?|獲得了?|obtained|received)\s*[:：]?", "", text, flags=re.I)
        tok = _token(cleaned)
        is_rad = _RADIANT_CUE.search(tok) is not None
        key = re.sub(r"(?:的?[焕煥]彩(?:[个個][体體])?|radiant)?x?$", "", tok)
        if key in _SPECIES:
            canonical = _SPECIES[key]
            names.add(canonical)
            if is_rad:
                radiant.add(canonical)
    return names, radiant


def _toast_species(runtime: Runtime, frame: Frame) -> set[str]:
    return _toast_species_info(runtime, frame)[0]


def _dialogue_species_info(runtime: Runtime, frame: Frame) -> tuple[str | None, bool, bool]:
    roi = scale_bottom_anchored_roi(DIALOGUE_TEXT_ROI, runtime.capture_vertical_scale, pad_y=4)
    lines = filter_catch_ocr_hits(
        runtime.ocr(roi=roi, frame=frame), roi=roi,
        min_score=DIALOGUE_CATCH_MIN_OCR_SCORE, single_line=False,
    )
    text = _token("".join(lines))
    if _CATCH_CUE.search(text):
        name = next((_SPECIES[key] for key in _LONGEST_FIRST if key in text), None)
        if name is not None:
            return (
                name,
                _RADIANT_CUE.search(text) is not None,
                _NEW_CATCH_CUE.search(text) is not None,
            )
    return None, False, False


def _dialogue_species(runtime: Runtime, frame: Frame) -> str | None:
    return _dialogue_species_info(runtime, frame)[0]


class _Rescan(Exception):
    """The last frame and all prior input intent were invalidated."""


class _Abort(Exception):
    """Unrecoverable beachcombing failure reported cleanly to the user."""


class _PromptInterrupt(Exception):
    """Stop waiting for stale detections when a newer frame has a catch cue or overlay."""

    def __init__(self, frame: Frame | None) -> None:
        super().__init__("prompt_interrupt")
        self.frame = frame


class _MissedClamp(Exception):
    """Empty tongs clamp while target is still visibly moving nearby; immediately re-chase."""

    def __init__(self, target: BeachDetection, frame: Frame) -> None:
        super().__init__("missed_clamp")
        self.target = target
        self.frame = frame


def _yaw_step(
    error: float,
    previous: float,
    px_per_deg: float,
    *,
    limit: float = 56.0,
    deadband: float = 2.5,
    kd: float = 0.18,
) -> int:
    """Critically-damped PD camera yaw step with overshoot suppression and hard angular cap."""
    if abs(error) <= deadband:
        return 0
    kp = 0.72 if abs(error) < 12 else 0.90
    if error * previous < 0 and abs(error) < 28:
        kp *= 0.55
    elif error * previous > 0 and abs(error) >= max(10, abs(previous) * 0.88):
        kp = 0.98
    d_term = kd * (error - previous) if previous != 0.0 else 0.0
    cmd = kp * error + d_term
    if cmd * error <= 0.0:
        cmd = 0.25 * kp * error
    angle = max(-limit, min(limit, cmd))
    return round(max(-480, min(480, angle * px_per_deg)))


def _feet_row(frame: Frame, vertical_scale: float) -> int | None:
    """Estimate pitch from the bottom of the central character silhouette."""
    top = round(360 - 40 * vertical_scale)
    bottom = round(360 + 220 * vertical_scale)
    crop = frame[top:bottom, 580:700]
    gray = cv2.cvtColor(cv2.resize(crop, (120, 260)), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 100)
    detail = np.count_nonzero(edges.reshape(26, -1), axis=1)
    if np.count_nonzero(detail[:12] >= 80) < 9:
        return None
    for row in range(13, 24):
        if detail[row - 1] >= 60 and np.max(detail[row:row + 3]) < 60:
            return 320 + row * 10
    return None


def _seg_blocked_ahead(seg_mask: Frame) -> bool:
    """Check whether deep ocean directly blocks the forward footpath ahead of the character's head."""
    if seg_mask.ndim != 2 or seg_mask.size == 0:
        return False
    h, w = seg_mask.shape
    roi = seg_mask[round(h * 0.20):round(h * 0.44), round(w * 0.42):round(w * 0.58)]
    if not roi.size:
        return False
    return float(np.mean(roi == SEG_DEEP_OCEAN)) >= 0.30


def _safe_is_sprinting(frame: Frame, *, vertical_scale: float = 1.0) -> bool:
    if frame.ndim != 3 or frame.size == 0:
        return False
    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame, vertical_scale=vertical_scale))


@dataclass(slots=True)
class _ChaseState:
    """Tracking, input and search history scoped to one pursuit."""

    current: BeachDetection
    kf: TargetKalman2D = field(init=False)
    course: ChaseHeading = field(default_factory=ChaseHeading)
    lock: ClawedLobsterLock = field(default_factory=ClawedLobsterLock)
    status_due: bool = False
    crab_reference: Frame | None = None
    prompt_until: float = 0.0
    detector_pool: ThreadPoolExecutor | None = None
    step_idx: int = 0
    misses: int = 0
    prompt_streak: int = 0
    occluded_by_player: bool = False
    path_blocked: bool = False
    pose_since: float | None = None
    still_since: float | None = None
    step_cue_frames: int = 0
    overlapping_lobster: PreemptDebouncer = field(default_factory=PreemptDebouncer)
    # Zero requests a fresh frame after restoring the camera, before pressing W.
    advance_until: float | None = None
    close: bool = False
    last_angle: float = 0.0
    escape_dir: float = 0.0
    turning_back: bool = False
    moved_big: bool = False
    expected: tuple[float, float] = (0.0, 0.0)
    last_cam_turn_deg: float = 0.0
    last_cam_pitch_dy: int = 0
    search_dir: float = 1.0
    swept_deg: float = 0.0
    search_base_yaw: float = 0.0
    search_base_pitch: int = 0

    def __post_init__(self) -> None:
        self.kf = TargetKalman2D(*self.current.center)

    def record_camera(self, yaw_deg: float, pitch_dy: int, scale: float, *, large: bool = True) -> None:
        """Keep the next prediction and velocity update on the same camera delta."""
        self.last_cam_turn_deg = yaw_deg
        self.last_cam_pitch_dy = pitch_dy
        self.expected = project_oblique_shift(yaw_deg, pitch_dy, vertical_scale=scale)
        self.moved_big = large


@dataclass(frozen=True, slots=True)
class _ChasePlan:
    """Inputs shared by movement and the following frame's target association."""

    strategy: SpeciesStrategy
    decision: SpeciesDecision
    steer: ChaseSteering
    feet: float
    raw_dist: float
    scale: float
    running: bool
    restore_line: bool
    near: bool


@dataclass(frozen=True)
class _RouteSight:
    target: BeachDetection
    # A verified eye-level detection can start the chase on this very frame.
    level_frame: Frame | None = None


class _BeachRun:
    """Thin beachcombing orchestrator wiring capture, tracking, reef inspection, patrol navigation & species FSM."""

    def __init__(
        self,
        runtime: Runtime,
        detector: BeachDetectorAI,
        segmenter: BeachSegmenterAI,
        options: _Options,
        network: NetworkReconnectGuard,
        *,
        pier_segmenter: CoastalSegmenterAI | None = None,
        harvest_tracker: HarvestSessionTracker | None = None,
        summary_path: Path | None = None,
    ) -> None:
        self.rt = runtime
        self.adapter: ForegroundInput = runtime._foreground_input()
        self.generation = self.adapter.generation
        self.detector = detector
        self.segmenter = segmenter
        self.pier_segmenter = pier_segmenter
        self.options = options
        self.network = network
        self.heading = PatrolHeadingTracker(
            patrol_dir=None if options.patrol_direction == "auto" else options.patrol_direction,
        )
        self.path_memory = CoastalPathMemory()
        self.sand_return = SandReturn()
        self.summary_path = summary_path
        self.reef_orbiter = ReefOrbiter()
        self.prompt_used = False
        self.prompt_retry_at = math.inf
        self.acquired = self.matched = self.missed = 0
        self.taps = self.releases = 0
        self.yaw_moves = self.pitch_moves = 0
        self.unsticks = 0
        self.pier_hits = 0
        self.chase_frames = 0
        self.chase_wall_s = 0.0
        self.next_trace = 0.0
        self.next_lobster_rejection_log = 0.0
        self.tongs = TongsVision()
        self.tongs_equip = TongsEquipVision()
        self.food = FoodVision()
        self.hud = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        self.dialogue = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        self.initial_looks = 0
        self._scan_best: ShoreHint | None = None
        self._scan_retry_at = 0.0
        self._route_previous: list[BeachDetection] = []
        self._route_hint_after = 0.0
        self._empty_hint: BeachDetection | None = None
        self._sibling_hint_dir = 0.0
        self._need_post_catch_sweep = False
        self.sidestepped = False
        self.chase_dy = 0
        self.last_seg_mask: Frame | None = None
        self.last_ocean_mask: Frame | None = None
        self.reef_frame: Frame | None = None
        self.reefs: list[BeachDetection] = []
        self.catches = 0
        self.exhausted_recoveries = 0
        self._target_deadline = 0.0
        self._skipped_target: BeachDetection | None = None
        self._skip_until = 0.0
        self._skip_pitch = 0
        self._skip_yaw = 0.0
        self.next_status = 0.0
        self.cooldown = 0.0
        self._move_mode = "cruise"
        self._forward_since: float | None = None
        self._sprint_toggle_at = -999.0
        self._sprint_stop_at = -999.0
        self._sprint_last_frame: Frame | None = None
        self._running_search_exit = False
        self._last_confirm_radiant = False
        self._last_confirm_new = False
        self._last_approach_target: BeachDetection | None = None
        self._harvest_stats: HarvestSessionTracker | None = (
            harvest_tracker
            if harvest_tracker is not None
            else (
                HarvestSessionTracker(
                    "shore",
                    mode="beachcombing",
                    meta={
                        "target_mode": options.target_mode,
                        "patrol_direction": options.patrol_direction,
                    },
                )
                if options.record_harvest
                else None
            )
        )

    @property
    def patrol_dir(self) -> str | None:
        return self.heading.patrol_dir

    @patrol_dir.setter
    def patrol_dir(self, value: str | None) -> None:
        self.heading.patrol_dir = value

    @property
    def side(self) -> str | None:
        return patrol_dir_to_ocean_side(self.patrol_dir) if self.patrol_dir in ("ccw", "cw") else None

    @property
    def _yaw_scale(self) -> float:
        return _YAW_PX_PER_DEG

    @property
    def _pitch_scale(self) -> float:
        return max(0.85, min(1.5, self._yaw_scale / _YAW_PX_PER_DEG))

    def _feet_y(self) -> float:
        offset = _LEVEL_FEET_Y - 360 - self.chase_dy * 0.06 / self._pitch_scale
        return 360 + offset * self.rt.capture_vertical_scale

    def _guard(self) -> None:
        if self.rt.stopped:
            raise TaskStopped("已停止赶海。")
        self.adapter.check()
        if self.adapter.generation != self.generation or not self.adapter.foreground():
            self.adapter.release()
            raise _Rescan

    def _held(self, name: str) -> bool:
        binding = self.adapter.bindings.get(name)
        held = self.adapter.buttons if binding.kind == "mouse" else self.adapter.held
        return binding.code in held

    def _set(self, name: str, down: bool) -> None:
        self._guard()
        if down != self._held(name):
            binding = self.adapter.bindings.get(name)
            if down:
                self.adapter._down(binding)
            else:
                self.adapter._up(binding)
            self._guard()

    def _walk(self, *directions: str) -> None:
        # Stop WASD independently. Releasing the held tongs fires a clamp.
        was_fwd = self._held("forward")
        for key in _MOVEMENT:
            if key not in directions and self._held(key):
                self._set(key, False)
        for key in directions:
            self._set(key, True)
        now_fwd = self._held("forward")
        if now_fwd and not was_fwd:
            self._forward_since = task_time.monotonic()
        elif not now_fwd:
            self._forward_since = None

    def _tap_binding(self, bind: Binding, hold_s: float = 0.03) -> None:
        self.adapter._down(bind)
        try:
            self.rt.sleep(hold_s)
        finally:
            try:
                self.adapter._up(bind)
            except Exception:
                pass

    def _sync_sprint(
        self, frame: Frame, *, want: bool, mode: str | None = None, immediate: bool = False,
    ) -> None:
        """FSM-gated Sprint toggle (`LShift`) with steady-run hysteresis to eliminate toggle churn."""
        if mode is not None:
            self._move_mode = mode
        if frame is self._sprint_last_frame or self.rt.stopped or not self.adapter.foreground():
            return
        now = task_time.monotonic()
        if want:
            if self._forward_since is None or (not immediate and now - self._forward_since < _SPRINT_HYSTERESIS_S):
                return
            if now - self._sprint_toggle_at < 1.6 and not (immediate and self._sprint_stop_at == self._sprint_toggle_at):
                return
        elif (now - self._sprint_stop_at) < 0.45:
            return
        cur = _safe_is_sprinting(frame, vertical_scale=self.rt.capture_vertical_scale)
        if cur == want:
            return
        sprint_b = self.adapter.bindings.get("sprint")
        bind = sprint_b if sprint_b.kind == "key" else _LSHIFT_BINDING
        self._tap_binding(bind, hold_s=0.03)
        self._sprint_toggle_at = now
        if not want:
            self._sprint_stop_at = now
        self._sprint_last_frame = frame
        self._trace(f"赶海自动{'开启' if want else '关闭'}疾跑[{self._move_mode}]。")

    def _camera(
        self, dx: int, dy: int = 0, *, in_patrol: bool = False, yaw_scale: float | None = None,
    ) -> None:
        self._guard()
        dx = max(-MAX_CAMERA_PIXELS, min(MAX_CAMERA_PIXELS, int(dx)))
        dy = max(-280, min(280, int(dy)))
        if not relative_camera(self.rt.controller, dx, dy, humanize=False):
            self._guard()
            raise _Abort("无法控制赶海视角。")
        scale = yaw_scale or self._yaw_scale
        self.heading.record_yaw(dx, scale, in_patrol=in_patrol)
        if dx:
            self.path_memory.record_yaw(float(dx) / scale)
        self._guard()
        self.yaw_moves += int(dx != 0)
        self.pitch_moves += int(dy != 0)

    def _level(self) -> None:
        """Raise a steep top-down view to the standard oblique patrol angle; check yellow icon each step."""
        previous = None
        for _ in range(_LEVEL_DY // _PITCH_STEP):
            frame = self._frame()
            if self._blocked(frame):
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            if not self.options.patrol_only and not self.sand_return.pending and self._prompt(frame):
                self._walk()
                self._status(frame)
                target = select_priority_target(self._detect(frame))
                if target is not None:
                    self._pursue(target, frame, prompt=True)
                    if self.catches >= self.options.max_catches:
                        return
                    previous = None
                    continue
            feet = _feet_row(frame, self.rt.capture_vertical_scale)
            if feet is None or feet >= _LEVEL_FEET_Y - 10 or (previous is not None and feet <= previous):
                return
            previous = feet
            self._camera(0, -round(_PITCH_STEP * self._pitch_scale))
            self.rt.sleep(0.12)

    @contextmanager
    def _recovery(self, *, resume_patrol: bool = False) -> Generator[None]:
        """Only an uninterrupted running search may hand movement straight back to patrol."""
        self.chase_dy = 0
        cancelled = False
        carry = False
        try:
            yield
            carry = (
                resume_patrol and self._running_search_exit and not self.sand_return.returning and self._held("forward")
                and not self._held("primary_action") and not self.rt.stopped
                and self.generation == self.adapter.generation and self.adapter.foreground()
            )
        except (TaskStopped, _Rescan):
            cancelled = True
            raise
        finally:
            if not carry:
                self.adapter.release()
            dy = self.chase_dy
            self.chase_dy = 0
            if (
                not cancelled
                and not self.rt.stopped
                and self.generation == self.adapter.generation
                and self.adapter.foreground()
            ):
                try:
                    while dy > 0:
                        lift = min(240, dy)
                        self._camera(0, -lift)
                        dy -= lift
                        self.rt.sleep(0.06)
                    self._guard()
                except BaseException:
                    if carry:
                        self.adapter.release()
                    raise

    def _frame(self) -> Frame:
        """Use the same viewport, stop checks and recovery path in every patrol phase."""
        self._guard()
        frame = self.rt.capture()
        self._guard()
        net = check_network_guard(self.network, self.rt, frame, self.hud, self.adapter)
        if isinstance(net, NetworkStopped):
            raise TaskStopped("重连期间已停止赶海。")
        if isinstance(net, NetworkFatal):
            raise _Abort(net.message)
        if isinstance(net, NetworkRecovered):
            raise _Rescan
        self._guard()
        return frame

    def _blocked(self, frame: Frame) -> bool:
        return (
            is_map_overlay_frame(frame)
            or self.dialogue.detect(frame, include_waiting=True) is not None
            or detect_incoming_call_popup(frame) is not None
            or has_fishing_blocking_popup_cue(frame)
        )

    def _idle(self, frame: Frame) -> bool:
        self._guard()
        return not self._blocked(frame) and (self.hud.is_tool_visible(frame) or self.food.is_hud_visible(frame))

    def _status(self, frame: Frame, *, confirming: bool = False) -> None:
        now = task_time.monotonic()
        low_toast = False
        if now >= self.next_status:
            self.next_status = now + (0.45 if confirming else 2.0)
            text = " ".join(hit.text for hit in self.rt.ocr(roi=CENTER_TOAST_ROI, frame=frame)).casefold()
            if any(key in text for key in MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS) or (
                "vitality" in text and ("multiplayer" in text or "co-op" in text)
                and any(word in text for word in ("exhausted", "depleted", "out of"))
            ):
                raise _Abort("联机生机值已耗尽。")
            low_toast = any(key in text for key in NO_STAMINA_KEYWORDS)

        if not low_toast and self.food.ready and self.food.inspect(frame).low_stamina_toast:
            low_toast = True
        if low_toast:
            out = try_fallback_eat(
                self.rt,
                self.food,
                frame,
                auto_eat=self.options.auto_eat,
                exhausted_recoveries=self.exhausted_recoveries,
                reason="检测到角色没有力气",
                mode=_BEACH_MODE,
                fishing_vision=self.hud,
                adapter=self.adapter,
                dialogue_detector=self.dialogue,
            )
            self._guard()
            if isinstance(out, FallbackEatStopped):
                raise TaskStopped("自动进食期间已停止赶海。")
            if isinstance(out, FallbackEatRecovered):
                self.exhausted_recoveries = out.next_recoveries
                raise _Rescan
            raise _Abort("力气不足，未开启自动进食、快捷栏未配置食物或进食后未能确认力气恢复。")

        if confirming:
            return
        stamina = ensure_stamina(
            self.rt,
            self.adapter,
            self.food,
            frame,
            auto_eat=self.options.auto_eat,
            mode=_BEACH_MODE,
            fishing_vision=self.hud,
            dialogue_detector=self.dialogue,
        )
        self._guard()
        if isinstance(stamina, StaminaExhausted):
            raise _Abort("力气不足，未开启自动进食、快捷栏未配置食物或进食后未能确认力气恢复。")
        if stamina.eats_added > 0 or stamina.released:
            self.exhausted_recoveries = 0
            raise _Rescan

    def _in_deep_ocean(self, center: tuple[float, float]) -> bool:
        """Jointly fuse `beach_seg` + `coastal_seg` to reject real deep ocean without solo-model false vetoes."""
        om = self.last_ocean_mask
        has_om = om is not None and om.ndim == 2 and om.size > 0
        m = self.last_seg_mask
        has_m = m is not None and m.ndim == 2 and m.size > 0
        if not has_om and not has_m:
            return False

        p_coastal: float | None = None
        if has_om:
            assert om is not None
            oh, ow = om.shape
            ox = max(0, min(ow - 1, int(round(center[0] * (ow / 1280.0)))))
            oy = max(0, min(oh - 1, int(round(center[1] * (oh / 720.0)))))
            opatch = om[max(0, oy - 8) : min(oh, oy + 9), max(0, ox - 8) : min(ow, ox + 9)]
            p_coastal = float(np.mean(opatch > 0)) if opatch.size else 0.0

        if not has_m:
            return bool(p_coastal is not None and p_coastal >= 0.70)

        assert m is not None
        h, w = m.shape
        sx = max(0, min(w - 1, int(round(center[0] * (w / 1280.0)))))
        sy = max(0, min(h - 1, int(round(center[1] * (h / 720.0)))))
        patch = m[max(0, sy - 4) : min(h, sy + 5), max(0, sx - 4) : min(w, sx + 5)]
        if not patch.size:
            return False
        p_beach_deep = float(np.mean(patch == SEG_DEEP_OCEAN))
        p_beach_shoal = float(np.mean(patch == SEG_SHALLOW_SHOAL))
        p_beach_other = float(np.mean(patch == SEG_OTHER))

        if p_coastal is None:
            return p_beach_shoal == 0.0 and p_beach_deep >= 0.90

        # Non-mutually-exclusive joint evidence from BOTH segmentation models:
        # 1) Strong combined consensus (`>= 0.65`), OR
        # 2) Sunset deep sea (`p_coastal >= 0.85` where beach_seg misread orange ocean as sand, 0% grass/shoal), OR
        # 3) Deep blue water confirmed by beach_seg (`>= 0.92`, no shoal) with corroborating coastal signal (`>= 0.25`).
        if (0.5 * p_beach_deep + 0.5 * p_coastal) >= 0.65:
            return True
        if p_coastal >= 0.85 and p_beach_other < 0.20 and p_beach_shoal < 0.20:
            return True
        return p_beach_shoal == 0.0 and p_beach_deep >= 0.92 and p_coastal >= 0.25

    def _on_inland_dry_ground(self, center: tuple[float, float]) -> bool:
        """Return True when a detection sits on high dry sand or inland grass with zero shallow water nearby."""
        m = self.last_seg_mask
        if m is None or m.ndim != 2 or m.size == 0:
            return False
        h, w = m.shape
        sx = max(0, min(w - 1, int(round(center[0] * (w / 1280.0)))))
        sy = max(0, min(h - 1, int(round(center[1] * (h / 720.0)))))
        patch = m[max(0, sy - 6) : min(h, sy + 7), max(0, sx - 6) : min(w, sx + 7)]
        if not patch.size:
            return False
        if np.any(patch == SEG_SHALLOW_SHOAL) or np.any(patch == SEG_DEEP_OCEAN):
            return False
        return float(np.mean((patch == SEG_BEACH_SAND) | (patch == SEG_OTHER))) >= 0.85

    def _passes_acquisition_gate(self, d: BeachDetection, *, relaxed: bool = False) -> bool:
        """Apply confidence and terrain checks only to currently enabled targets."""
        if not is_patrol_target(d.class_id):
            return False
        base = self.options.confidence
        if d.class_id in LOBSTERS:
            return d.confidence >= base
        on_dry = self._on_inland_dry_ground(d.center)
        if on_dry:
            return d.confidence >= max(_SMALL_DRY_SAND_MIN_CONF, base)
        min_conf = _SMALL_RECHASE_MIN_CONF if relaxed else _SMALL_SEAFOOD_MIN_CONF
        return d.confidence >= max(min_conf, base)

    def _is_coastal_reef(self, d: BeachDetection) -> bool:
        """Keep only `class 14` boulders near coastal water (rejects inland snowmen/fences on grass/sand)."""
        m = self.last_seg_mask
        if m is None or m.ndim != 2 or m.size == 0:
            return True
        h, w = m.shape
        x1, y1, x2, y2 = d.box
        sx1 = max(0, min(w - 1, int(round(x1 * (w / 1280.0))) - 10))
        sx2 = max(sx1 + 1, min(w, int(round(x2 * (w / 1280.0))) + 10))
        sy1 = max(0, min(h - 1, int(round(y1 * (h / 720.0))) - 6))
        sy2 = max(sy1 + 1, min(h, int(round(y2 * (h / 720.0))) + 14))
        patch = m[sy1:sy2, sx1:sx2]
        if not patch.size:
            return True
        return float(np.mean((patch == SEG_SHALLOW_SHOAL) | (patch == SEG_DEEP_OCEAN))) >= 0.08

    def _filter_detections(
        self,
        detections: list[BeachDetection],
        frame: Frame,
        *,
        update_reefs: bool = True,
        enforce_acquisition_gate: bool = True,
    ) -> list[BeachDetection]:
        if update_reefs:
            self.reefs = [
                d
                for d in detections
                if d.class_id == 14
                and d.confidence >= 0.45
                and d.box[3] >= 275
                and self._is_coastal_reef(d)
            ]
            self.reef_frame = frame if self.reefs else None
        if self.options.patrol_only:
            return []
        fish_shadows = [d for d in detections if d.class_id == 13 and d.confidence >= 0.25]
        # Keep navigation and shadow masks above, but never let disabled species
        # re-enter through low-confidence crops, warning poses or reacquisition.
        detections = [d for d in detections if is_patrol_target(d.class_id)]
        warnings = [d for d in detections if d.class_id in LOBSTER_WARNINGS and d.center[1] >= 80.0]
        skipped = None
        if self._skipped_target is not None:
            if task_time.monotonic() >= self._skip_until:
                self._skipped_target = None
            else:
                shift = project_oblique_shift(
                    self.heading.total_yaw_deg - self._skip_yaw, self.chase_dy - self._skip_pitch,
                    vertical_scale=self.rt.capture_vertical_scale,
                )
                skipped = match_target(self._skipped_target, detections, expected_shift=shift)
        result = []
        for d in detections:
            if d is skipped:
                continue
            if d.center[1] < 80.0:
                # Reject false detections inside the top sky / HUD bar (e.g. y=24..43).
                continue
            if enforce_acquisition_gate and not self._passes_acquisition_gate(d):
                continue
            if self._in_deep_ocean(d.center):
                continue
            if fish_shadows:
                cx, cy = d.center
                if any(
                    (fs.box[0] - 18.0) <= cx <= (fs.box[2] + 18.0)
                    and (fs.box[1] - 18.0) <= cy <= (fs.box[3] + 18.0)
                    for fs in fish_shadows
                ):
                    continue
            if warnings and d.class_id not in LOBSTER_WARNINGS:
                warning = match_target(d, warnings)
                x1, y1, x2, y2 = d.box
                if warning and x1 <= warning.center[0] <= x2 and y1 <= warning.center[1] <= y2:
                    continue
                d = match_clawed_warning(d, warnings) or d
            result.append(d)
        return result

    def _verify_distant_lobster(self, frame: Frame, candidate: BeachDetection) -> BeachDetection | None:
        """Check a new far side silhouette at a second scale before interrupting another chase."""
        if not is_distant_clawed_side(candidate, vertical_scale=self.rt.capture_vertical_scale):
            return candidate
        if candidate.confidence < self.options.confidence:
            return None
        local = self.detector.detect_crop(
            frame, candidate.center, crop_size=512, confidence=self.options.confidence,
        )
        self._guard()
        radius = max(12.0, min(35.0, (candidate.box[2] - candidate.box[0]) * 0.45))
        nearby = [d for d in local if math.dist(d.center, candidate.center) <= radius]
        best = max(nearby, key=lambda d: d.confidence, default=None)
        if best is not None and best.class_id in CLAWED_LOBSTER and max(candidate.confidence, best.confidence) >= 0.40:
            # A locally resolved raised pose must stop movement on this frame.
            return best if best.class_id in LOBSTER_WARNINGS else candidate
        now = task_time.monotonic()
        if now >= self.next_lobster_rejection_log:
            self.next_lobster_rejection_log = now + 2.0
            x, y = candidate.center
            local_label = "无匹配" if best is None else f"类别 {best.class_id}，置信度 {best.confidence:.2f}"
            self._trace(
                f"远处疑似螯龙虾（{x:.0f}, {y:.0f}）全图置信度 {candidate.confidence:.2f}，"
                f"局部复核{local_label}，不切换目标。",
            )
        return None

    def _detect_while_watching(
        self, frame: Frame, threshold: float, state: _ChaseState,
    ) -> list[BeachDetection]:
        """One inference in flight. Only the task thread may capture, check focus or press keys."""
        if state.detector_pool is None:
            return self.detector.detect(frame, confidence=threshold)
        future = state.detector_pool.submit(self.detector.detect, frame, confidence=threshold)
        while not wait((future,), timeout=_PROMPT_POLL_S).done:
            self._guard()
            if task_time.monotonic() >= min(state.prompt_until, self._target_deadline):
                break
            fresh = self._frame()
            if self._blocked(fresh):
                self._walk()
                raise _PromptInterrupt(None)
            if task_time.monotonic() < min(state.prompt_until, self._target_deadline) and self._prompt(fresh):
                raise _PromptInterrupt(fresh)
        return future.result()

    def _detect(
        self,
        frame: Frame,
        *,
        confidence: float | None = None,
        locked: BeachDetection | None = None,
        expected_shift: tuple[float, float] = (0.0, 0.0),
        watch: _ChaseState | None = None,
        survey: bool = False,
    ) -> list[BeachDetection]:
        threshold = self.options.confidence if confidence is None else confidence
        detections = (
            self._detect_while_watching(frame, threshold, watch) if watch is not None
            else self.detector.detect(frame, confidence=threshold)
        )
        self._guard()
        if survey:
            # Screen positions change at every sample. Never veto a fresh hit with
            # terrain from the preceding heading. Empty frames need no segmentation.
            if not any(is_patrol_target(d.class_id) for d in detections):
                return []
            self._segment(frame)
            pier = self._coastal_masks(frame)
            if pier is not None:
                detections = [
                    d for d in detections if not is_patrol_target(d.class_id) or clear_of_pier(d, pier, level=True)
                ]
        # The cached ocean may have moved across the crab during the last turn.
        # Refresh only a would-be veto, leaving the ordinary chase frame fast.
        if (
            locked is not None and locked.class_id in CRABS and math.hypot(*expected_shift) > 24.0
            and any(d.class_id in CRABS and self._in_deep_ocean(d.center) for d in detections)
        ):
            self._segment(frame)
            self._coastal_masks(frame)
        if locked is not None and self.options.target_mode == "lobster":
            # Preserve a warning at the locked box before the species filter discards class 6.
            # A separate langoustine remains ineligible in clawed-lobster-only mode.
            warning = match_clawed_warning(locked, detections, expected_shift=expected_shift)
            if warning is not None:
                detections = [*detections, warning]
        filtered = self._filter_detections(
            detections, frame, update_reefs=True, enforce_acquisition_gate=confidence is None,
        )
        if confidence is not None and locked is not None and locked.class_id in CLAWED_LOBSTER:
            return filtered
        return [hit for d in filtered if (hit := self._verify_distant_lobster(frame, d)) is not None]

    def _detect_crop(
        self, frame: Frame, center: tuple[float, float], *, confidence: float | None = None,
        locked: BeachDetection | None = None,
        expected_shift: tuple[float, float] = (0.0, 0.0),
    ) -> list[BeachDetection]:
        thr = self.options.confidence if confidence is None else confidence
        detections = self.detector.detect_crop(frame, center, crop_size=512, confidence=thr)
        self._guard()
        if locked is not None and self.options.target_mode == "lobster":
            warning = match_clawed_warning(locked, detections, expected_shift=expected_shift)
            if warning is not None:
                detections = [*detections, warning]
        return self._filter_detections(
            detections, frame, update_reefs=False, enforce_acquisition_gate=(confidence is None),
        )

    def _segment(self, frame: Frame) -> Frame | None:
        seg = self.segmenter.segment(frame)
        self._guard()
        mask = seg.mask if seg is not None else None
        self.last_seg_mask = mask
        return mask

    def _chase_ground(self, frame: Frame, *, feet: float | None = None) -> Frame | None:
        """Reuse pursuit path checks. A wet crossing only affects motion once pursuit ends."""
        seg = self._segment(frame)
        if not self.options.contour_patrol and not self.sand_return.returning:
            self.sand_return.observe(seg, feet_y=round((self._feet_y() if feet is None else feet) * 192 / 720))
        return seg

    def _coastal_masks(self, frame: Frame) -> Frame | None:
        """Keep the ocean and pier masks paired with the same view after a turn."""
        result = self.pier_segmenter.segment(frame) if self.pier_segmenter is not None and self.pier_segmenter.ready else None
        self._guard()
        self.last_ocean_mask = result.ocean_mask if result is not None else None
        return result.pier_mask if result is not None else None

    def _prompt(self, frame: Frame, *, fast: bool = False) -> bool:
        # Full detection uses the resident auto-catch template, region and all five scales.
        # TongsVision extracts the same yellow candidates internally when none are supplied.
        hit = (
            self.tongs.detect(frame, roi=CATCH_FAST_ROI, fast=True)
            if fast
            else self.tongs.detect(frame)
        )
        if hit is None:
            self.prompt_used = False
            return False
        if task_time.monotonic() >= self.prompt_retry_at:
            self.prompt_used = False
        return not self.prompt_used

    def _sneak_pitch_step(self, target: BeachDetection, *, occlusion_radius: float | None = None) -> int:
        """Bound every lift, including stationary sighting, guarding and lost-box recovery."""
        scale = self.rt.capture_vertical_scale
        x, y = target.center
        if occlusion_radius is not None:
            level_y = y - project_oblique_shift(0.0, self.chase_dy, vertical_scale=scale)[1]
            if abs(x - PLAYER_SCREEN_CENTER[0]) > occlusion_radius or level_y < 360.0 - 130.0 * scale:
                return 0
            want_dy = 540
        else:
            want_dy = desired_overhead_pitch(target, vertical_scale=scale, chase_dy=self.chase_dy)
        remaining = round(want_dy * self._pitch_scale) - self.chase_dy
        return min(round(_SNEAK_PITCH_STEP * self._pitch_scale), remaining) if remaining >= 10 else 0

    def _begin_sneak(self, frame: Frame) -> None:
        """Brake on sight and keep the tongs held through warning poses and brief occlusions."""
        self._walk()
        if not self._held("primary_action"):
            self._sync_sprint(frame, want=False, mode="sneak")
            self._set("primary_action", True)
            self._trace("发现虾类目标，已停步并按住赶海钳左键潜行。")

    def _peek_around_lobster(self, frame: Frame, lock: ClawedLobsterLock, target_x: float) -> bool:
        """Move one segment of a bounded lateral search, then inspect a new frame."""
        now = task_time.monotonic()
        if now < lock.next_step_at or not self._held("primary_action"):
            return False
        lock.next_step_at = now + 0.40
        self._walk()
        seg = self._segment(frame)
        if seg is None or faces_seagrass_edge(seg):
            return False
        pier = self._coastal_masks(frame)
        blocked = seg == SEG_DEEP_OCEAN
        for mask in (self.last_ocean_mask, pier):
            if mask is not None and mask.size:
                blocked |= cv2.resize(mask, (seg.shape[1], seg.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        for side in lock.directions(target_x):
            if not detour_ground_clear(seg, side, ocean_mask=self.last_ocean_mask, pier_mask=pier):
                continue
            # Require a clear corridor directly beside the avatar, even when most of
            # the wider lane is marked as shallow water.
            x0, x1 = (100, 142) if side == "left" else (178, 220)
            if np.mean(blocked[119:154, x0:x1]) > 0.08:
                continue
            if any(r.box[0] < x1 * 4 and r.box[2] > x0 * 4 and r.box[3] > 440 for r in self.reefs):
                continue
            self._walk(side)
            try:
                self.rt.sleep(_SNEAK_SIDE_STEP_S)
            finally:
                self._walk()
            lock.stepped(side, task_time.monotonic())
            if abs(lock.side_offset) == lock.side_limit:
                self._trace(
                    f"螯龙虾暂时不可见，保持按住左键，已向{'左' if side == 'left' else '右'}横移"
                    f" {round(lock.side_limit * _SNEAK_SIDE_STEP_S * 1000)} 毫秒，停步观察。",
                )
            return True
        return False

    def _search_lane_clear(self, frame: Frame, keys: tuple[str, ...]) -> bool:
        """Check the next short movement against the current view, including the pier mask."""
        seg = self._chase_ground(frame)
        if seg is None:
            return False
        pier = self._coastal_masks(frame)
        if "backward" in keys:
            # A reverse step must not cross even a thin deep-water or pier edge.
            x0 = 94 if "left" in keys else 132
            x1 = 226 if "right" in keys else 188
            if np.any(seg[150:178, x0:x1] == SEG_DEEP_OCEAN):
                return False
            for mask in (self.last_ocean_mask, pier):
                if mask is not None and mask.size and np.any(
                    cv2.resize(mask, (320, 192), interpolation=cv2.INTER_NEAREST)[150:178, x0:x1]
                ):
                    return False
            if any(r.box[0] < 4 * x1 and r.box[2] > 4 * x0 and r.box[3] >= 560 for r in self.reefs):
                return False
        if not all(detour_ground_clear(seg, key, ocean_mask=self.last_ocean_mask, pier_mask=pier) for key in keys):
            return False
        center = 460 if "left" in keys else 820 if "right" in keys else 640
        return not any(
            reef.box[0] < center + 85 and reef.box[2] > center - 85 and reef.box[3] >= 430
            for reef in self.reefs
        )

    def _face_approach_line(self, frame: Frame, course: ChaseHeading) -> int | None:
        """Face the pre-search heading while still holding the tongs. Caller must get a fresh cue."""
        self._walk()
        correction, keys = course.realign(self._yaw_scale)
        if not self._search_lane_clear(frame, keys):
            return None
        if correction:
            self._camera(correction)
        self._walk(*keys)
        try:
            self.rt.sleep(_SNEAK_FACE_STEP_S)
        finally:
            self._walk()
        course.remember(keys)
        self._trace("按住赶海钳，沿搜索前的方向短步摆正，重新确认黄色提示。")
        return correction

    def _watch_blocked_return(self, state: _ChaseState) -> Frame | None:
        """A cue can appear one render after the rear lane becomes unsafe. Stay still."""
        self._walk()
        until = min(self._target_deadline, state.prompt_until, task_time.monotonic() + 0.35)
        while task_time.monotonic() < until:
            self.rt.sleep(0.024)
            fresh = self._frame()
            if task_time.monotonic() >= until or self._blocked(fresh):
                break
            if self._prompt(fresh):
                return self._catch(fresh, clawed=False)
        return None

    def _catch(self, frame: Frame, *, clawed: bool) -> Frame | None:
        running = not clawed and not self._held("primary_action") and any(self._held(k) for k in _MOVEMENT)
        self._walk()
        if running:
            # Let the game process movement key-up before sampling the tongs direction.
            self.rt.sleep(0.045)
        self._guard()
        self.prompt_used = True
        self.prompt_retry_at = math.inf
        if self._held("primary_action"):
            self._set("primary_action", False)
            self.releases += 1
        elif clawed:
            return None
        elif not self.rt.press_key("primary_action", post_delay=0):
            self.prompt_retry_at = task_time.monotonic() + 2.5
            return None
        else:
            self.taps += 1
        self._guard()
        return frame

    def _plan_chase(self, state: _ChaseState, *, prompt: bool) -> _ChasePlan:
        current, kf = state.current, state.kf
        lock, course = state.lock, state.course
        state.step_idx += 1
        kind = current.class_id
        strategy = get_species_strategy(kind)
        running = kind in FLEEING_SMALL and not self._held("primary_action")
        scale = self.rt.capture_vertical_scale
        lowered = lock.observe_claws(None if state.misses else current, min_confidence=max(0.35, self.options.confidence))
        restore_line = lowered and (course.sweep_dx != 0 or course.sidestepped)
        if not state.misses and self._held("primary_action") and lock.observe(
            current, task_time.monotonic(), min_confidence=self.options.confidence, vertical_scale=scale,
        ):
            self._trace(
                f"已多帧确认螯龙虾（连续 {lock.sightings} 帧），保持按住左键，遮挡时分段横移，等黄色赶海钳提示。",
            )
        feet = self._feet_y()
        x, y = current.center
        raw_dist = math.hypot(x - PLAYER_SCREEN_CENTER[0], (feet - y) / max(0.5, scale))
        lead_s = strategy.lead_seconds(current, raw_dist)
        aim_xy = (x, y)
        if lead_s > 0.0:
            # Anchor the intercept to this detection, even if the filter still
            # trails a sharp turn. Never lead across the player's centre line.
            px, py = kf.lead_point(lead_s=lead_s)
            cap = min(60.0, abs(x - PLAYER_SCREEN_CENTER[0]) * 0.5)
            aim_xy = (x + max(-cap, min(cap, px - kf.pos[0])), y + py - kf.pos[1])
        pred_clamp_xy = kf.lead_point(0.22)
        state.prompt_streak = (state.prompt_streak + 1) if prompt else 0
        # Character model turns 45° when holding W+A/W+D (shifting the frontal tongs cone by ±80px)
        # and turns 90°/180° when holding pure A/D/S without W (`body_aligned=False`).
        body_side = (1 if self._held("right") else 0) - (1 if self._held("left") else 0)
        body_aligned = (not self._held("backward")) and (body_side == 0 or self._held("forward"))
        body_aim_x = PLAYER_SCREEN_CENTER[0] + body_side * 80.0
        clamp_ready = is_clamp_sweet_spot(
            (x, y),
            pred_clamp_xy,
            feet_y=feet,
            vel_xy=kf.vel,
            prompt_streak=state.prompt_streak,
            vertical_scale=scale,
            body_aligned=body_aligned,
            body_aim_x=body_aim_x,
        )
        steer: ChaseSteering = compute_chase_steering(
            aim_xy,
            (x, y),
            feet_y=feet,
            chase_dy=self.chase_dy,
            max_dy=round(540 * self._pitch_scale),
            vertical_scale=scale,
            escape_dir=state.escape_dir,
            last_angle=state.last_angle,
        )
        near = in_catch_zone(current)
        decision = strategy.decide(
            ChaseContext(
                target=current,
                prompt_visible=prompt and (
                    strategy.prompt_sufficient or state.misses == 0
                    or (strategy.cautious and (state.misses < 4 or lock.clear_prompts >= 2))
                ),
                holding_primary=self._held("primary_action"),
                in_catch_zone=near,
                misses=state.misses,
                was_waiting_pose=state.pose_since is not None,
                raw_distance_px=raw_dist,
                in_arrival=steer.in_arrival,
                strafe_dir=steer.strafe_dir,
                clamp_ready=clamp_ready,
                occluded_by_player=state.occluded_by_player,
            )
        )
        return _ChasePlan(
            strategy=strategy, decision=decision, steer=steer, feet=feet, raw_dist=raw_dist,
            scale=scale, running=running, restore_line=restore_line, near=near,
        )

    def _advance_visible(
        self, frame: Frame, state: _ChaseState, plan: _ChasePlan, *, was_waiting: bool,
    ) -> bool:
        """Apply the residual heading after camera yaw. Return False on an unsafe path."""
        current, kf = state.current, state.kf
        lock, course = state.lock, state.course
        strategy, steer, decision = plan.strategy, plan.steer, plan.decision
        feet, scale, running, near = plan.feet, plan.scale, plan.running, plan.near
        x, y = current.center
        angle = steer.angle_deg
        apf_deg = 0.0
        if not strategy.cautious and not steer.in_arrival and self.reefs:
            pref_side = 1.0 if (x - PLAYER_SCREEN_CENTER[0]) >= 0.0 else -1.0
            apf_deg = reef_apf_avoidance_deg(
                [r.box for r in self.reefs],
                feet_y=feet,
                preferred_side=pref_side,
                target_center=(x, y),
            )
            if not running:
                angle = max(-52.0, min(52.0, angle + apf_deg))
        if abs(x - PLAYER_SCREEN_CENTER[0]) >= 24.0:
            state.escape_dir = 1.0 if x > PLAYER_SCREEN_CENTER[0] else -1.0
        moving = self._held("forward")
        steer_freely = not strategy.cautious or strategy.name == "clawed_lobster"
        advance = False
        if not steer_freely:
            if steer.in_arrival:
                aligned = abs(x - PLAYER_SCREEN_CENTER[0]) <= (165.0 if moving else 135.0) and steer.ahead_px > 12.0
            else:
                aligned = abs(angle) <= (32.0 if moving else 24.0) and steer.ahead_px > 18.0
            advance = aligned and not (was_waiting and near)
        bearing = steer.ground_bearing_deg
        if running:
            # A fast target can cross the screen between two inferences. Never
            # attenuate a real side change with the preceding frame's error.
            dx = x - PLAYER_SCREEN_CENTER[0]
            behind = steer.ahead_px < -18.0
            if behind:
                # Keep turning through the centre deadband. Discard stale forward lead.
                side = state.last_angle if state.turning_back and abs(dx) < 50.0 else angle
                angle = math.copysign(_APPROACH_YAW_PIVOT_DEG, side)
                bearing = math.degrees(math.atan2(dx, steer.ahead_px))
                if not state.turning_back:
                    self._trace("虾蟹已到脚后，回身追捕。")
            else:
                limit = _APPROACH_YAW_ARRIVAL_DEG if steer.in_arrival else _APPROACH_YAW_PIVOT_DEG
                angle = math.copysign(min(abs(angle), limit), dx) if abs(dx) > 8.0 else 0.0
            state.turning_back = behind
            yaw = round(angle * self._yaw_scale)
        else:
            if steer.in_arrival:
                yaw_cap, kd = _APPROACH_YAW_ARRIVAL_DEG, 0.28
            elif strategy.name == "clawed_lobster":
                yaw_cap, kd = 22.0, 0.22
            else:
                straight = abs(steer.ground_bearing_deg) <= 67.5 if steer_freely else advance
                yaw_cap, kd = (_APPROACH_YAW_RUN_DEG if straight else _APPROACH_YAW_PIVOT_DEG), 0.16
            yaw = _yaw_step(angle, state.last_angle, self._yaw_scale, limit=yaw_cap, deadband=2.2, kd=kd)
        # Only the residual bearing goes to WASD, so turning cannot double the steering angle.
        residual_bearing = bearing - yaw / self._yaw_scale
        move_keys = list(quantize_wasd_8way(residual_bearing)) if steer_freely or advance else []
        if steer_freely:
            if running and not state.turning_back and "forward" not in move_keys:
                move_keys = ["forward", "left" if residual_bearing < 0.0 else "right"]
            advance = "forward" in move_keys
            if abs(apf_deg) >= 8.0 and not state.turning_back:
                apf_side = "left" if apf_deg < 0.0 else "right"
                move_keys = [k for k in move_keys if k not in ("left", "right")]
                move_keys.append(apf_side)
        state.last_angle = angle
        if strategy.cautious:
            down = self._sneak_pitch_step(current)
        else:
            want_dy = desired_overhead_pitch(current, vertical_scale=scale, max_dy=540)
            if state.close and abs(x - PLAYER_SCREEN_CENTER[0]) <= 250.0 and y <= 560.0:
                want_dy = max(want_dy, 360)
            remaining = round(want_dy * self._pitch_scale) - self.chase_dy
            down = min(round(_NEAR_STEP * self._pitch_scale), remaining) if remaining >= 40 else 0
        # Send one turn as soon as the box is matched. OCR, terrain inference
        # and the sprint key hold must not delay visual feedback. Keep all
        # movement checks on the original frame and its pre-turn foot row.
        if running:
            if state.turning_back:
                # Check the pre-turn direction using the corresponding frame.
                if self._held("forward"):
                    self._walk()
                if not self._search_lane_clear(frame, quantize_wasd_8way(bearing)):
                    self._walk()
                    self._trace("脚后通道受阻，停止移动。")
                    return False
            if yaw or down:
                self._camera(yaw, down)
                self.chase_dy += down
            if state.status_due:
                state.status_due = False
                self._status(frame)
        check_path = state.step_idx == 1 or state.step_idx % 6 == 0 or (strategy.cautious and not moving)
        if advance and steer.ahead_px > 135.0 and check_path:
            seg_mask = self._chase_ground(frame, feet=feet)
            if seg_mask is not None and path_hits_deep_ocean(
                seg_mask,
                current.center,
                ocean_mask=self.last_ocean_mask,
                reef_boxes=[r.box for r in self.reefs],
            ):
                self._walk()
                if not lock.confirmed:
                    self._trace("目标路径经过深海，放弃追击并回到沙边。")
                    return False
                if not state.path_blocked:
                    self._trace("螯龙虾前方有深海，停止移动并保持按住左键。")
                state.path_blocked = True
                move_keys = []
            elif lock.confirmed and seg_mask is not None:
                state.path_blocked = False
        if state.path_blocked and "forward" in move_keys:
            move_keys = []
        if strategy.cautious and yaw:
            self._walk()
        else:
            self._walk(*move_keys)
        if move_keys:
            course.remember(tuple(move_keys))
            if not strategy.cautious:
                self._sync_sprint(
                    frame, want=decision.want_sprint, mode=decision.move_mode, immediate=running,
                )
        if not running and (yaw or down):
            self._camera(yaw, down)
            if strategy.cautious and yaw:
                self._walk(*move_keys)
            self.chase_dy += down
        state.record_camera(yaw / self._yaw_scale, down, scale, large=abs(yaw) > 90 or down != 0)
        now = task_time.monotonic()
        if self.options.debug and now >= self.next_trace:
            self.next_trace = now + 1.0
            kvx, kvy = kf.vel
            _, _, regime = kf.motion_state()
            self._trace(
                f"赶海跟踪[{strategy.name}/{self._move_mode}] {current.class_id}（{x:.0f}, {y:.0f}）"
                f"偏角 {angle:+.1f}°/地{steer.ground_bearing_deg:+.0f}°，转镜 ({yaw}, {down})，俯视={self.chase_dy}，"
                f"v=({kvx:+.0f},{kvy:+.0f})[{regime}]，键={','.join(move_keys) or 'stop'}。",
            )
        return True

    def _step_langoustine(self, frame: Frame, state: _ChaseState, *, prompt: bool) -> None:
        """A single held-tongs step after three stationary seconds, then resample."""
        if (
            prompt or not self._held("primary_action") or any(self._held(k) for k in _MOVEMENT)
            or state.course.sweep_dx or state.course.sidestepped or state.advance_until is not None
        ):
            state.still_since = None
            return
        now = task_time.monotonic()
        if state.still_since is None:
            state.still_since = now
            return
        if now - state.still_since < _LANGOUSTINE_STEP_INTERVAL_S:
            return
        x, y = state.current.center
        if state.misses or abs(x - 640) > 110 or not 220 <= y < self._feet_y() - 18:
            return
        state.still_since = now
        if not self._search_lane_clear(frame, ("forward",)):
            return
        if task_time.monotonic() + _LANGOUSTINE_STEP_S >= self._target_deadline:
            return
        self._guard()
        try:
            self._walk("forward")
            self.rt.sleep(_LANGOUSTINE_STEP_S)
        finally:
            self._walk()
        state.still_since = task_time.monotonic()
        state.step_cue_frames = 2

    def _apply_chase_plan(
        self, frame: Frame, state: _ChaseState, plan: _ChasePlan, *, prompt: bool,
    ) -> Literal["continue", "abort", "catch_release", "catch_tap"]:
        """Resolve pose warnings and realignment before allowing movement or a catch."""
        current, lock, course = state.current, state.lock, state.course
        strategy, decision, scale = plan.strategy, plan.decision, plan.scale
        restore_line, running = plan.restore_line, plan.running
        if state.overlapping_lobster.pending:
            self._walk()
            return "continue"
        if state.step_cue_frames and current.class_id in LANGOUSTINE:
            # A fresh tongs icon after the nudge wins over a stale front pose
            # or the animal slipping under the avatar. No timer fires the tongs.
            state.step_cue_frames -= 1
            if prompt and self._held("primary_action"):
                return "catch_release"
        # Start lifting even on the first stationary frame, and keep the animal in
        # sight during a pose wait without touching WASD or releasing the tongs.
        if (
            strategy.cautious and not state.misses and not restore_line and state.advance_until is None
            and decision.action in ("approach", "wait_pose")
            and (state.step_idx == 1 or state.pose_since is not None or decision.action == "wait_pose")
        ):
            lift = self._sneak_pitch_step(current)
            if lift:
                self._camera(0, lift)
                self.chase_dy += lift
                state.record_camera(0.0, lift, scale)
        if lock.waiting_for_lower or decision.action == "wait_pose":
            state.advance_until = None
            self._begin_sneak(frame)
            if state.pose_since is None:
                state.pose_since = task_time.monotonic()
                if decision.log_message:
                    self._trace(decision.log_message)
        elif restore_line:
            self._walk()
            correction = -course.sweep_dx
            if correction:
                self._camera(correction)
            course.remember(("forward",))
            state.record_camera(correction / self._yaw_scale, 0, scale, large=state.moved_big)
            state.last_angle = 0.0
            state.prompt_streak = lock.clear_prompts = 0
            state.pose_since = None
            state.advance_until = 0.0
            self._trace("连续 3 帧确认螯龙虾放钳，已转回原方向。复核黄标后最多直行 2 秒。")
        elif state.advance_until is not None:
            # Keep the original bearing through avatar occlusion. Only a fresh
            # prompt may end the hold, and a new warning always wins above.
            if prompt:
                self._walk()
                state.advance_until = None
                if decision.action == "catch_release" or state.occluded_by_player:
                    return "catch_release"
            elif (
                (state.advance_until and task_time.monotonic() >= state.advance_until)
                or not self._search_lane_clear(frame, ("forward",))
            ):
                self._walk()
                state.advance_until = None
                self._trace("放钳后直行已结束，停步保持左键，重新观察。")
            else:
                self._walk("forward")
                if not state.advance_until:
                    state.advance_until = task_time.monotonic() + _LOWERED_ADVANCE_S
        elif decision.action == "start_sneak":
            state.pose_since = None
            self._begin_sneak(frame)
        elif decision.action == "catch_release" and strategy.prompt_sufficient:
            # The spiny lobster has no warning pose. A live tongs cue is sufficient
            # even if a reef would prevent stepping back onto the approach line.
            return "catch_release"
        elif (
            strategy.cautious and (course.sweep_dx or course.sidestepped)
            and (not state.misses or decision.action == "catch_release")
        ):
            # A/D changes the avatar's facing even after the key is released.
            # Never fire using a prompt from before we realigned.
            correction = self._face_approach_line(frame, course)
            if correction is not None:
                state.path_blocked = False
                state.record_camera(correction / self._yaw_scale, 0, scale)
                state.last_angle = 0.0
            else:
                self._walk()
                self.rt.sleep(0.045)
            state.prompt_streak = lock.clear_prompts = 0
        elif decision.action == "catch_release":
            return "catch_release"
        elif decision.action == "catch_tap":
            return "catch_tap"
        else:
            was_waiting = state.pose_since is not None
            state.pose_since = None
            state.close = state.close or (not state.misses and is_near_level_target(current, vertical_scale=scale))
            # A missed pose may hide a warning. Only small seafood can coast for one frame.
            if strategy.cautious and (state.step_idx == 1 or was_waiting):
                # Wait for a fresh observation after pressing LMB or a warning clearing.
                self._walk()
            elif running and state.misses:
                keys = quantize_wasd_8way(course.relative_bearing(self._yaw_scale))
                if not state.turning_back and "forward" not in keys:
                    keys = ("forward", "left" if "left" in keys else "right")
                if not self._search_lane_clear(frame, keys):
                    self._walk()
                    self._trace("虾蟹搜索方向受阻，交回沙滩寻路。")
                    return "abort"
                self._walk(*keys)
                self._sync_sprint(frame, want=True, mode="sprint_chase", immediate=True)
            elif state.misses >= (1 if strategy.cautious else 2):
                self._walk()
            elif state.misses == 0:
                if not self._advance_visible(frame, state, plan, was_waiting=was_waiting):
                    return "abort"
        if current.class_id in LANGOUSTINE:
            self._step_langoustine(frame, state, prompt=prompt)
        return "continue"

    def _next_chase_frame(self, state: _ChaseState, *, searching: bool) -> Frame | None:
        """Allow a fresh render after turning and pause motion through temporary overlays."""
        lock = state.lock
        if state.advance_until is not None or lock.lowered_frames:
            remaining_s = state.advance_until - task_time.monotonic() if state.advance_until else 0.032
            self.rt.sleep(max(0.0, min(0.032, remaining_s)))
            if state.advance_until and task_time.monotonic() >= state.advance_until:
                self._walk()
        elif lock.confirmed and state.misses >= _MAX_MISSES:
            self.rt.sleep(0.065)
        elif searching:
            # Give the game one render interval after each search turn.
            self.rt.sleep(0.016 if state.detector_pool is not None else 0.032)
        elif state.moved_big or state.detector_pool is None:
            self.rt.sleep(0.008 if state.moved_big else 0.004)
        state.moved_big = False
        frame = self._frame()
        if state.advance_until and task_time.monotonic() >= state.advance_until:
            self._walk()
        while task_time.monotonic() < self._target_deadline and self._blocked(frame):
            self._walk()
            state.advance_until = None
            lock.lowered_frames = 0
            if not lock.confirmed:
                return None
            # Keep the button down through temporary overlays, without moving or
            # acting on the obscured frame. _frame still enforces stop and focus.
            lock.clear_prompts = 0
            self.rt.sleep(0.12)
            frame = self._frame()
        return frame

    def _match_chase_target(
        self, frame: Frame, state: _ChaseState, plan: _ChasePlan, *, dt_kf: float, searching: bool,
        watching: bool = False,
    ) -> tuple[BeachDetection | None, list[BeachDetection], bool]:
        """Associate detections with the last real box and report whether the full view was checked."""
        current, kf, lock = state.current, state.kf, state.lock
        strategy, scale, running = plan.strategy, plan.scale, plan.running
        if searching and not running:
            # The old water mask belongs to a different heading and could veto a real re-lock.
            self._segment(frame)
            self._coastal_masks(frame)
        pred_xy = kf.predict(dt_kf, cam_shift=state.expected)
        # Kalman prediction consumes one camera delta. Matching still starts at the last real box.
        match_shift = (
            project_oblique_shift(
                state.search_base_yaw + state.search_dir * state.swept_deg,
                self.chase_dy - state.search_base_pitch,
                vertical_scale=scale,
            )
            if searching or ((strategy.cautious or running) and state.misses) else state.expected
        )
        # Consume the last model frame once, never an interpolated frame. Near
        # the character, on a prompt, around reefs or after a miss, detect in full.
        reference, state.crab_reference = state.crab_reference, None
        if (
            reference is not None and running and not state.misses and not self.reefs and not state.close
            and current.class_id in CRABS and current.confidence >= _SMALL_SEAFOOD_MIN_CONF
            and plan.steer.ahead_px > 210.0
        ):
            tracked = track_crab_patch(reference, frame, current, match_shift)
            if (
                tracked is not None and (self._feet_y() - tracked.center[1]) / scale > 210.0
                and not self._in_deep_ocean(tracked.center) and (watching or not self._prompt(frame, fast=True))
            ):
                return tracked, [tracked], False
        track_conf = max(0.14, self.options.confidence * 0.65)
        detections: list[BeachDetection] = []
        match = None
        use_crop = (
            state.misses == 0
            and not lock.waiting_for_lower and state.advance_until is None
            # A crop around a crab can hide a newly visible lobster for five frames.
            and (current.class_id in CLAWED_LOBSTER or self.options.target_mode != "all")
            and (state.step_idx % 6 != 0)
        )
        if use_crop:
            detections = self._detect_crop(
                frame, pred_xy, confidence=track_conf, locked=current, expected_shift=match_shift,
            )
            match = match_target(current, detections, expected_shift=match_shift)
        full_scan_ran = match is None
        if match is None:
            if use_crop and strategy.cautious:
                # Do not keep moving while a full-frame inference checks a lost pose.
                self._walk()
            detections = self._detect(
                frame, confidence=track_conf, locked=current, expected_shift=match_shift,
                watch=state if watching else None,
            )
            match = match_target(current, detections, expected_shift=match_shift)
            if match is None:
                match = match_clawed_warning(current, detections, expected_shift=match_shift)
            if match is None and lock.confirmed and (lock.side_offset or state.misses >= _MAX_MISSES):
                # A wider excursion can push the target well beyond the normal 64 px gate.
                match = reacquire_fast_target(
                    current, (d for d in detections if d.confidence >= self.options.confidence),
                    max_radius=lock.reacquire_radius,
                )
            if match is None and current.class_id not in CLAWED_LOBSTER:
                match = reacquire_fast_target(current, detections)
            if match is None and running and state.misses < 2:
                match = match_crab_after_turn(current, detections, match_shift)
        if (
            (lock.waiting_for_lower or state.advance_until is not None)
            and (match is None or lobster_warning(match) is None)
        ):
            # A side silhouette in the full image can still show raised claws
            # at the second scale. Do not count both views as separate frames.
            local = self._detect_crop(
                frame, match.center if match is not None else pred_xy,
                confidence=track_conf, locked=current, expected_shift=match_shift,
            )
            if local:
                detections = [*detections, *local]
                warnings = [d for d in local if lobster_warning(d) is not None]
                if match is None:
                    match = match_target(current, warnings, expected_shift=match_shift)
                    if match is None:
                        match = match_clawed_warning(current, warnings, expected_shift=match_shift)
                else:
                    match = match_target(match, warnings) or match_clawed_warning(match, warnings) or match
        if full_scan_ran and match is not None and match.class_id in CRABS:
            state.crab_reference = frame
        return match, detections, full_scan_ran

    def _search_missing_target(
        self, frame: Frame, state: _ChaseState, plan: _ChasePlan, detections: list[BeachDetection],
        *, prompt: bool, searching: bool, near_body: bool, level_y: float,
    ) -> None:
        """Search around the last sighting, preserving the original bearing during a sweep."""
        current, kf, lock, course = state.current, state.kf, state.lock, state.course
        strategy, scale, running = plan.strategy, plan.scale, plan.running
        lock.visible_streak = 0
        state.misses += 1
        self.missed += 1
        kvx = kf.vel[0]
        if state.misses == 1:
            state.swept_deg = 0.0
            state.search_base_yaw = state.last_cam_turn_deg
            state.search_base_pitch = self.chase_dy - state.last_cam_pitch_dy
            state.search_dir = (
                (1.0 if kvx > 35.0 else (-1.0 if kvx < -35.0 else state.escape_dir))
                or (1.0 if current.center[0] >= PLAYER_SCREEN_CENTER[0] else -1.0)
            )
            if state.turning_back:
                state.search_dir = math.copysign(1.0, state.last_angle)
        # The previous camera delta was consumed by predict(). Only apply new movement once.
        state.expected = (0.0, 0.0)
        if state.advance_until is not None:
            return
        off_center = abs(current.center[0] - PLAYER_SCREEN_CENTER[0])
        was_close = state.close or plan.steer.in_arrival or current.center[1] >= 310.0
        fleeing_side = off_center >= 220.0 or abs(kvx) >= 65.0
        should_turn_back = (
            not self._held("primary_action")
            and strategy.allow_lookback
            and lobster_warning(current) is None
            and (
                (fleeing_side and ((state.misses in (1, 3) and off_center >= 220.0) or state.misses == 2))
                or (was_close and state.misses in (2, 3))
            )
        )
        search_turn = occlusion_search_turn(state.misses, state.swept_deg)
        if state.misses == 4:
            mode = "保持疾跑换角度搜索" if running else "停步换角度搜索"
            self._trace(f"连续 4 帧未匹配目标，{mode}。")
        after_sweep = lock.confirmed and state.misses >= _MAX_MISSES
        if strategy.cautious and (state.misses <= 3 or after_sweep):
            # Hold position and LMB. A fresh icon at the character is already enough
            # for the next decision, so don't change its view before releasing.
            if prompt and state.occluded_by_player:
                return
            # Only widen the view after the sweep has returned to its starting yaw.
            radius = 240.0 if after_sweep else 200.0
            lift_cam = self._sneak_pitch_step(current, occlusion_radius=radius)
            if lift_cam:
                self._camera(0, lift_cam)
                self.chase_dy += lift_cam
                state.record_camera(0.0, lift_cam, scale)
            elif (
                lock.confirmed and state.misses >= 2 and not prompt
                and (
                    # Distant targets can leave the top of the screen at full pitch.
                    # After a complete sweep, peek at the highest still usable pitch.
                    (after_sweep and off_center <= radius)
                    or (
                        self.chase_dy >= round(540 * self._pitch_scale) - 9
                        and (near_body or (off_center <= 175.0 and level_y >= 300.0))
                    )
                )
                and not lock.waiting_for_lower and lobster_warning(current) is None
                and not any(lobster_warning(d) is not None for d in detections)
            ):
                if self._peek_around_lobster(frame, lock, current.center[0]):
                    course.sidestepped = True
        elif running and state.turning_back and state.misses <= 3:
            # Turn towards the remembered ground bearing, then sweep around it.
            turn = (course.relative_bearing(self._yaw_scale) + 180.0) % 360.0 - 180.0
            if abs(turn) > 10.0:
                dx = round(math.copysign(min(abs(turn), 36.0), turn) * self._yaw_scale)
                self._camera(dx)
                course.sweep_dx += dx
                state.search_base_yaw += dx / self._yaw_scale
                state.record_camera(dx / self._yaw_scale, 0, scale)
        elif was_close and not fleeing_side and state.misses == 1 and not self._held("primary_action"):
            # Tilt the camera slightly steeper on a single-frame close occlusion.
            rem = round(420 * self._pitch_scale) - self.chase_dy
            if rem >= 40:
                lift_cam = min(round(100 * self._pitch_scale), rem)
                self._camera(0, lift_cam)
                self.chase_dy += lift_cam
                state.record_camera(0.0, lift_cam, self.rt.capture_vertical_scale)
        elif should_turn_back or search_turn:
            if not running:
                self._walk()
            chase_turn = round(state.search_dir * (search_turn or 10.0) * self._yaw_scale)
            state.swept_deg += state.search_dir * chase_turn / self._yaw_scale
            lift_cam = 0
            if state.misses <= 2 and current.center[1] >= 310.0:
                rem = round(540 * self._pitch_scale) - self.chase_dy
                if rem > 0:
                    lift_cam = min(round(_NEAR_STEP * self._pitch_scale), rem)
            self._camera(chase_turn, lift_cam)
            course.sweep_dx += chase_turn
            self.chase_dy += lift_cam
            state.record_camera(chase_turn / self._yaw_scale, lift_cam, self.rt.capture_vertical_scale)
        if state.misses >= 3 and not search_turn and not searching and detections and not self._held("primary_action"):
            # Keep the current tier during occlusion.
            cur_tier = strategy.priority_tier
            candidates = [
                d
                for d in detections
                if self._passes_acquisition_gate(d)
                and get_species_strategy(d.class_id).priority_tier == cur_tier
                and (
                    not was_close
                    or state.misses >= 6
                    or math.dist(d.center, current.center) <= 260.0
                )
            ]
            alt = select_priority_target(candidates)
            if alt is not None:
                state.current, state.misses = alt, 0
                self._target_deadline = task_time.monotonic() + _TARGET_TIMEOUT
                state.course = ChaseHeading()
                self._last_approach_target = alt
                state.close = False
                kf.reset(*alt.center)
                state.expected = (0.0, 0.0)

    def _update_chase(
        self, frame: Frame, state: _ChaseState, plan: _ChasePlan, *, dt_kf: float, searching: bool,
    ) -> tuple[_ChaseState, bool]:
        """Brake on a warning before reading the prompt. A higher priority target starts a new pursuit."""
        current, kf, lock = state.current, state.kf, state.lock
        strategy, scale, running = plan.strategy, plan.scale, plan.running
        x, y = current.center
        watching = not strategy.cautious and state.detector_pool is not None and task_time.monotonic() < state.prompt_until
        if watching and self._prompt(frame):
            raise _PromptInterrupt(frame)
        match, detections, full_scan_ran = self._match_chase_target(
            frame, state, plan, dt_kf=dt_kf, searching=searching, watching=watching,
        )
        if state.advance_until is not None and match is None and any(
            lobster_warning(d) is not None for d in detections
        ):
            state.advance_until = None
        if (match is None and strategy.cautious and state.advance_until is None) or (
            match is not None and lobster_warning(match) is not None
        ):
            self._walk()
        # Brake before prompt matching. The first eligible lobster starts a continuous
        # hold, even when another target was in a sprint or near the player.
        better = should_preempt_target(
            current, detections, min_confidence=self.options.confidence,
        )
        # A langoustine partly hidden by the avatar can flicker to class 9.
        # Stop immediately, but require another observation before changing
        # species at the same position. A distinct lobster still wins at once.
        same_spot = (
            better is not None and current.class_id in LANGOUSTINE and better.class_id in CLAWED_LOBSTER
            and math.dist((match or current).center, better.center) <= 55
        )
        if same_spot:
            self._walk()
            if state.overlapping_lobster.confirm(better) is None:
                return state, False
        else:
            state.overlapping_lobster.reset()
        if better is not None:
            self._begin_sneak(frame)
        cautious_frame = strategy.cautious or better is not None
        prompt = False if watching and not cautious_frame else self._prompt(frame, fast=not cautious_frame)
        if prompt and (cautious_frame or (state.misses > 0 and not running)):
            self._walk()
        # In the steeper view the animal can disappear behind the head above the
        # usual feet box. Restore the last confirmed position to the level view.
        observed_pitch = state.search_base_pitch if state.misses else self.chase_dy - state.last_cam_pitch_dy
        level_y = y - project_oblique_shift(0.0, observed_pitch, vertical_scale=scale)[1]
        near_body = (
            target_overlaps_player(current, vertical_scale=scale) or plan.raw_dist <= 155.0
            or (abs(x - PLAYER_SCREEN_CENTER[0]) <= 105.0 and level_y >= 360.0 - 20.0 * scale)
        )
        state.occluded_by_player = (
            strategy.cautious and match is None and not detections and near_body
            and lobster_warning(current) is None and not lock.waiting_for_lower
        )
        # After a long occlusion, require two new, uncontested tongs icons after
        # the sweep has recentered. Time and a stale box can never trigger a release.
        if lock.confirmed and state.misses >= _MAX_MISSES and state.occluded_by_player and prompt:
            lock.clear_prompts += 1
        else:
            lock.clear_prompts = 0
        if full_scan_ran:
            if detections:
                others = [
                    d
                    for d in detections
                    if d is not match
                    and math.dist(d.center, current.center) > 55.0
                    and self._passes_acquisition_gate(d)
                ]
                if others:
                    sib = select_priority_target(others)
                    if sib is not None:
                        self._sibling_hint_dir = 1.0 if sib.center[0] >= PLAYER_SCREEN_CENTER[0] else -1.0
            if better is not None:
                self._trace(
                    f"发现更高优先级目标 {better.class_id}（{better.center[0]:.0f}, {better.center[1]:.0f}），"
                    f"切换追捕（原目标 {current.class_id}）。",
                )
                if not same_spot:
                    self._target_deadline = task_time.monotonic() + _TARGET_TIMEOUT
                self._last_approach_target = better
                return _ChaseState(better), prompt
        if match is None:
            if prompt and (strategy.prompt_sufficient or state.step_cue_frames) and self._held("primary_action"):
                # Don't pan away from the icon just because the body disappeared.
                return state, True
            self._search_missing_target(
                frame, state, plan, detections, prompt=prompt, searching=searching, near_body=near_body, level_y=level_y,
            )
            return state, prompt
        if state.detector_pool is not None and full_scan_ran:
            # The entry box plus a second model sighting establish a pursuit.
            # Neither a template match nor a prediction can extend it.
            centered = abs(match.center[0] - PLAYER_SCREEN_CENTER[0]) <= 240
            if centered and match.class_id == current.class_id:
                state.prompt_until = task_time.monotonic() + _PROMPT_LOCK_S
            else:
                state.prompt_until = 0.0
        if state.misses >= 4:
            # A re-lock after a multi-angle sweep is a new position, not a burst of target speed.
            kf.reset(*match.center)
            state.last_angle = state.escape_dir = 0.0
            self._trace(f"换角度搜索后已重新匹配目标，连续丢失 {state.misses} 帧。")
        else:
            kf.update(
                *match.center,
                cam_turn_deg=state.last_cam_turn_deg,
                cam_pitch_dy=state.last_cam_pitch_dy,
            )
        state.last_cam_turn_deg = 0.0
        state.last_cam_pitch_dy = 0
        if abs(kf.vel[0]) >= 45.0:
            state.escape_dir = 1.0 if kf.vel[0] > 0 else -1.0
        self.matched += 1
        state.current, state.misses = match, 0
        self._last_approach_target = match
        state.expected = (0.0, 0.0)
        return state, prompt

    def _approach(
        self, target: BeachDetection | None, frame: Frame, *, prompt: bool | None = None, retry: bool = False,
        status_due: bool = False,
    ) -> Frame | None:
        """High-FPS closed-loop pursuit driven by per-species strategies, Kalman Lead-Intercept & APF reefs."""
        # The same yellow icon is used for every species. It cannot select a target.
        if target is None or not is_patrol_target(target.class_id):
            return None
        if not retry:
            self._target_deadline = task_time.monotonic() + _TARGET_TIMEOUT
        self._running_search_exit = False
        approach_wall_t0 = wall_time.monotonic()
        last_kf_wall = approach_wall_t0
        approach_frames = 0
        entry_strategy = get_species_strategy(target.class_id)
        if not entry_strategy.cautious and prompt is None:
            prompt = self._prompt(frame, fast=True)
        if entry_strategy.cautious:
            self._begin_sneak(frame)
            prompt = self._prompt(frame, fast=False)
        elif (
            target.class_id not in FLEEING_SMALL
            and entry_strategy.should_brake_on_entry(target, prompt_visible=bool(prompt))
        ):
            self._walk()
            self._sync_sprint(frame, want=False, mode="sneak")
        state = _ChaseState(target, status_due=status_due, crab_reference=frame if target.class_id in CRABS else None)
        pool = None
        if not entry_strategy.cautious and not self._held("primary_action"):
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beach-detector")
            state.detector_pool = pool
            if target_overlaps_player(target, vertical_scale=self.rt.capture_vertical_scale):
                state.prompt_until = task_time.monotonic() + _PROMPT_LOCK_S
        self._last_approach_target = target
        self.acquired += 1
        self.next_trace = 0.0
        x, y = target.center
        self._trace(
            f"跟踪赶海目标[{entry_strategy.name}] {target.class_id}（{x:.0f}, {y:.0f}）。",
        )
        try:
            while task_time.monotonic() < self._target_deadline:
                self._guard()
                plan = self._plan_chase(state, prompt=bool(prompt))
                action = self._apply_chase_plan(frame, state, plan, prompt=bool(prompt))
                if action == "abort":
                    if state.turning_back and state.prompt_until > task_time.monotonic():
                        return self._watch_blocked_return(state)
                    return None
                if action != "continue":
                    return self._catch(frame, clawed=action == "catch_release")

                lock = state.lock
                max_misses = 28 if (self._held("primary_action") or plan.strategy.cautious) else _MAX_MISSES
                if not lock.confirmed and state.misses >= max_misses:
                    self._running_search_exit = plan.running and self._held("forward")
                    reason = f"疑似螯龙虾最长连续匹配 {lock.sightings} 帧，未锁定。" if state.current.class_id in CLAWED_LOBSTER else ""
                    self._trace(f"{reason}连续 {state.misses} 帧未匹配目标，恢复巡逻。")
                    return None
                if lock.confirmed and state.misses == max_misses:
                    self._trace("螯龙虾暂时被遮挡，继续按住左键搜索。")
                searching = state.advance_until is None and 4 <= state.misses < _MAX_MISSES
                next_frame = self._next_chase_frame(state, searching=searching)
                if next_frame is None:
                    return None
                if task_time.monotonic() >= self._target_deadline:
                    break
                now_wall = wall_time.monotonic()
                dt_kf = max(0.01, min(0.25, now_wall - last_kf_wall))
                last_kf_wall = now_wall
                approach_frames += 1
                frame = next_frame
                state, prompt = self._update_chase(frame, state, plan, dt_kf=dt_kf, searching=searching)

            self._walk()
            self._skipped_target = state.current
            self._skip_pitch = self.chase_dy
            self._skip_yaw = self.heading.total_yaw_deg
            self._skip_until = task_time.monotonic() + _TARGET_RETRY_DELAY
            self._last_approach_target = state.current
            self.prompt_used = True
            self.prompt_retry_at = self._skip_until
            self._trace("同一目标追捕已满 2 分钟，结束本次追捕并恢复巡逻。")
            return None
        except _PromptInterrupt as cue:
            if cue.frame is None:
                return None
            return self._catch(cue.frame, clawed=False)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
            self.chase_frames += approach_frames
            self.chase_wall_s += max(0.0, wall_time.monotonic() - approach_wall_t0)

    def _confirm(self, before: Frame, *, allow_rechase: bool = False) -> str | None:
        started = task_time.monotonic()
        deadline = started + _CONFIRM_TIMEOUT
        self._last_confirm_radiant = False
        self._last_confirm_new = False
        self._last_approach_target: BeachDetection | None = None
        stale = _toast_species(self.rt, before)
        unreadable = not stale and score_catch_toast_frame(before) > 0
        clear = 0
        self.next_status = 0
        reward = None
        while task_time.monotonic() < deadline:
            elapsed = task_time.monotonic() - started
            self.rt.sleep(0.05 if elapsed < 1.0 else 0.10)
            frame = self._frame()
            self._status(frame, confirming=True)
            hit = self.dialogue.detect(frame, include_waiting=True)
            if hit is not None:
                if hit.kind in ("waiting", "choice"):
                    return None
                frame, hit = wait_for_catch_dialogue_settle(self.rt, self.dialogue.detect, frame, hit)
                self._guard()
                name, is_rad, is_new = _dialogue_species_info(self.rt, frame)
                if name is not None:
                    self._last_confirm_radiant = is_rad
                    self._last_confirm_new = is_new
                    if hit is not None:
                        self._finish_dialogue(frame)
                    return name
                continue
            names, radiant_names = _toast_species_info(self.rt, frame)
            if names and not unreadable:
                fresh = names - stale
                if fresh:
                    reward = min(fresh)
                    self._last_confirm_radiant = reward in radiant_names
                    deadline = min(deadline, task_time.monotonic() + 0.65)
            if names or score_catch_toast_frame(frame) > 0:
                clear = 0
            else:
                clear += 1
                if clear >= 2:
                    stale.clear()
                    unreadable = False
            if (
                allow_rechase
                and reward is None
                and not names
                and score_catch_toast_frame(frame) <= 0
                and 0.45 <= (task_time.monotonic() - started) <= 1.15
            ):
                re_dets = [
                    d
                    for d in self._detect(frame, confidence=max(0.18, self.options.confidence * 0.72))
                    if self._passes_acquisition_gate(d, relaxed=True)
                    and not (
                        d.class_id in (3, 4)
                        and 650.0 <= d.center[0] <= 785.0
                        and 310.0 <= d.center[1] <= 425.0
                    )
                ]
                near_tgt = select_priority_target(re_dets)
                if near_tgt is not None and math.dist(near_tgt.center, PLAYER_SCREEN_CENTER) <= 340.0:
                    self.prompt_used = False
                    self.prompt_retry_at = 0.0
                    raise _MissedClamp(near_tgt, frame)
        self._guard()
        return reward

    def _finish_dialogue(self, frame: Frame) -> None:
        for _ in range(6):
            hit = self.dialogue.detect(frame, include_waiting=True)
            if hit is None or hit.kind not in ("teardrop", "typing"):
                break
            self._guard()
            if not self.rt.press_key("skip", post_delay=0.45):
                break
            frame = self._frame()

    def _pursue(
        self, target: BeachDetection | None, frame: Frame, *, prompt: bool | None = None, resume_patrol: bool = False,
        status_due: bool = False,
    ) -> None:
        name = None
        before = None
        cur_target = target
        final_target = target
        cur_frame = frame
        cur_prompt = prompt
        with self._recovery(resume_patrol=resume_patrol):
            for attempt in range(_MAX_RECHASES + 1):
                self._last_approach_target = cur_target
                before = self._approach(
                    cur_target, cur_frame, prompt=cur_prompt, retry=attempt > 0, status_due=status_due and attempt == 0,
                )
                final_target = self._last_approach_target if self._last_approach_target is not None else cur_target
                if not (resume_patrol and self._running_search_exit):
                    self._walk()
                if before is not None:
                    self._trace("已按黄色提示使用赶海钳，等待收获。")
                elif final_target is not None and final_target is self._skipped_target:
                    self._last_approach_target = None
                elif self._held("primary_action") or (final_target is not None and lobster_warning(final_target) is not None):
                    self.prompt_used = True
                    self.prompt_retry_at = math.inf
                allow_rechase = (
                    before is not None
                    and attempt < _MAX_RECHASES
                    and (final_target is None or get_species_strategy(final_target.class_id).allow_rechase)
                )
                try:
                    name = self._confirm(before, allow_rechase=allow_rechase) if before is not None else None
                    break
                except _MissedClamp as missed:
                    self._trace("未夹中，继续追击附近移动目标。")
                    cur_target = missed.target
                    cur_frame = missed.frame
                    cur_prompt = None
            if name is None and self.options.debug:
                self.rt.diagnostic(
                    "beachcombing", "目标丢失或未确认收获", image=before if before is not None else cur_frame,
                    details={"class_id": final_target.class_id if final_target is not None else None},
                )
        now = task_time.monotonic()
        if name is not None:
            self.catches += 1
            self._save_summary("running")
            if self._harvest_stats is not None:
                if self._harvest_stats.account_key == "default":
                    self._harvest_stats.try_detect_account(self.rt, frame=before if before is not None else cur_frame)
                self._harvest_stats.record_catch(
                    name,
                    is_radiant=self._last_confirm_radiant,
                    is_new=self._last_confirm_new,
                )
            if debug_hud.is_active():
                debug_hud.set_stage(
                    "caught",
                    "确认赶海收获",
                    f"已捕获「{name}」({self.catches}/{self.options.max_catches})",
                    mode="beachcombing",
                    extra={"catches": self.catches, "max_catches": self.options.max_catches, "last_species": name},
                    force=True,
                )
            self.rt.log(f"赶海收获「{name}」({self.catches}/{self.options.max_catches})。")
            # Dry-ground catches can chain on the next frame after the terrain check.
            self.cooldown = 0.0
            self.prompt_used = False
            self.prompt_retry_at = 0.0
            self._need_post_catch_sweep = True
        else:
            self.cooldown = 0.0 if self._running_search_exit else now + 0.35
            self._sibling_hint_dir = 0.0
            self._need_post_catch_sweep = False
            if before is not None and (final_target is None or get_species_strategy(final_target.class_id).allow_rechase):
                self.prompt_retry_at = self.cooldown
        self.heading.arm_post_chase_check()
        if not self.options.contour_patrol:
            self.sand_return.finish_chase()

    def _align_after_return(self, seg: Frame | None, frame: Frame) -> bool:
        """Look for the original ocean side before allowing another chase or forward step."""
        state = self.sand_return
        self._walk()
        self._reset_scan()
        if self.patrol_dir is not None and state.align_turns < 8:
            if seg is None or state.shallow_frames:
                state.align_turns += 1
                self.rt.sleep(0.055)
                return True
            self._coastal_masks(frame)
            yaw = rejoin_yaw(seg, self.patrol_dir, ocean_mask=self.last_ocean_mask)
            if yaw:
                state.align_turns += 1
                self._camera(round(yaw * self._yaw_scale))
                self.rt.sleep(0.105)
                return True
        state.align_turns = 0
        self.heading.arm_post_chase_check()
        self._trace("已连续 3 帧确认回到沙滩，交回沿岸巡逻。")
        return False

    def _return_to_sand(self, frame: Frame, seg: Frame | None, now: float) -> bool:
        """Service a pending return before considering another target, even after a failed chase."""
        state = self.sand_return
        was_returning = state.returning
        state.observe(seg, feet_y=round(self._feet_y() * 192 / 720))
        if not state.returning and not state.after_chase:
            if was_returning or state.align_turns:
                return self._align_after_return(seg, frame)
            return False
        if state.returning and (not was_returning or state.started is None):
            self._trace("已进入浅滩，优先回到沙滩再继续巡逻。")
            self._need_post_catch_sweep = False
            self._sibling_hint_dir = 0.0
            self._reset_scan()
            self.reef_orbiter.reset(now, apply_cooldown=False)
        if state.started is None:
            state.started = now
        if now - state.started > 30.0:
            raise _Abort("未找到可以安全返回的沙滩，停止巡逻以免反复绕行。")
        if state.after_chase and not state.shallow_frames and seg is not None:
            # A dry chase or a transition strip needs no detour. Do not launch
            # another pursuit until the post-chase view has been checked.
            if state.dry_frames or now - state.started >= 0.45:
                state.after_chase = False
                state.started = None
                return False
        self._walk()
        self._sync_sprint(frame, want=False, mode="recovery")
        if seg is None or state.after_chase or state.dry_frames:
            self.rt.sleep(0.055)
            return True
        pier = self._coastal_masks(frame)
        keys = sand_return_keys(
            seg, ocean_mask=self.last_ocean_mask, pier_mask=pier, frame=frame,
            reef_boxes=[r.box for r in self.reefs], patrol_dir=self.patrol_dir,
        )
        if keys:
            self._walk(*keys)
            try:
                self.rt.sleep(0.22 if keys == ("forward",) else 0.16)
            finally:
                self._walk()
        elif state.turns < 24:
            # Sensitivity varies across PCs. A nominal turn is not proof that the
            # camera has seen the whole coastline. Stop at the first clear lane.
            self._camera(round((30 if self.patrol_dir != "ccw" else -30) * self._yaw_scale))
            state.turns += 1
            self.rt.sleep(0.105)
        else:
            raise _Abort("浅滩周围没有找到可通行的沙带，已停止寻岸。")
        return True

    def _reset_scan(self) -> None:
        self.initial_looks = 0
        self._scan_best = None

    def _retreat_from_seagrass(self, frame: Frame, seg: Frame) -> None:
        """Stop before reef steering. Move away from open water once if the rear lane is clear."""
        self._walk()
        self._sync_sprint(frame, want=False, mode="recovery")
        self.reef_orbiter.reset(task_time.monotonic(), apply_cooldown=True)
        self.path_memory.reset_reference()
        rear = seg[151:178, 132:188]
        rock_behind = any(r.box[0] < 752 and r.box[2] > 528 and r.box[3] >= 565 for r in self.reefs)
        if rock_behind or np.mean(rear == SEG_SHALLOW_SHOAL) < 0.75 or np.any(rear == SEG_DEEP_OCEAN):
            self._trace("海草坡后方没有安全退路，停步找沙滩。")
            return
        self._trace("海草坡前方是深海，停步后向后退一步找沙滩。")
        self._hold_guarded("backward", 0.32)

    def _initial_look(
        self, seg_mask: Frame | None = None, frame: Frame | None = None, *, pier_mask: Frame | None = None,
        sand_only: bool = False,
    ) -> bool:
        """Take 12 evenly spaced views. A lateral beach patch needs its own yaw correction."""
        self._walk()
        if self.initial_looks >= _MAX_INITIAL_LOOKS:
            best = self._scan_best
            self._reset_scan()
            if best is not None and self._probe_shore(best, sand_only=sand_only):
                return True
            # Keep looking at live frames without opening the map or starting another
            # full turn right away. A valid beach route can resume on the very next frame.
            self._scan_retry_at = task_time.monotonic() + _SCAN_RETRY_S
            self.last_seg_mask = self.last_ocean_mask = self.reef_frame = None
            self.reefs.clear()
            self.path_memory.reset_reference()
            self._trace("未找到安全的沙滩路线，停步观察，发现可走的沙滩后继续巡逻。")
            return False

        if self.initial_looks == 0:
            if task_time.monotonic() < self._scan_retry_at:
                return False
            self._trace("海草坡附近寻找可走的沙滩。" if sand_only else "前方未见可通行的海岸线，原地环视寻找海面和沙滩。")
            if frame is not None:
                self._sync_sprint(frame, want=False, mode="recovery")
        step_deg = _INITIAL_LOOK_DEG if self.patrol_dir == "ccw" else -_INITIAL_LOOK_DEG
        hint = shore_recovery_hint(
            seg_mask, frame, ocean_mask=self.last_ocean_mask, pier_mask=pier_mask, sand_only=sand_only,
        )
        if hint is not None and (self._scan_best is None or hint.score > self._scan_best.score):
            # The scan ends facing its starting direction. Store the shortest turn from there.
            yaw = (self.initial_looks * step_deg + hint.yaw_deg + 180.0) % 360.0 - 180.0
            self._scan_best = ShoreHint(hint.score, yaw, hint.kind)
        self._camera(round(step_deg * self._yaw_scale))
        self.initial_looks += 1
        return False

    def _probe_shore(self, best: ShoreHint, *, sand_only: bool = False) -> bool:
        """Recheck the selected view before each unsprinted step, including when starting on grass."""
        dx = round(best.yaw_deg * self._yaw_scale)
        while dx:
            turn = max(-240, min(240, dx))
            self._camera(turn)
            dx -= turn
            self.rt.sleep(0.06)
        self._trace(f"环视发现{best.kind}，回转 {best.yaw_deg:+.0f}° 后检查前方地面。")
        for attempt in range(3):
            frame = self._frame()
            if self._blocked(frame):
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            pier = self._coastal_masks(frame)
            if is_pier_blocking_oblique(pier)[0]:
                return False
            seg = self._segment(frame)
            if seg is None or faces_seagrass_edge(seg):
                return False
            if is_beach_underfoot(seg):
                plan = plan_sand_edge_route(
                    seg, patrol_dir=self.patrol_dir, ocean_mask=self.last_ocean_mask, pier_mask=pier,
                )
                if plan is not None and (not sand_only or plan.mode in ("sand_edge", "dry_sand")):
                    if not plan.forward_clear or plan.pier_wall_ahead:
                        return False
                    self._trace("已重新找到海岸线，恢复巡航。")
                    return True
            if attempt == 2:
                break
            hint = shore_recovery_hint(seg, frame, ocean_mask=self.last_ocean_mask, pier_mask=pier, sand_only=sand_only)
            if hint is None or abs(hint.yaw_deg) > 18.0:
                return False
            if sand_only and np.mean(seg[85:138, 110:210] == SEG_DEEP_OCEAN) >= 0.15:
                return False
            self._sync_sprint(frame, want=False, mode="recovery")
            self._hold_guarded("forward", 0.32)
            self.rt.sleep(0.06)
        return False

    def _shore_step(self, seg_mask: Frame) -> bool:
        """One short sidestep toward the beach sand side when blocked/stalled."""
        if self.patrol_dir not in ("ccw", "cw"):
            return False
        step_dir = "left" if self.patrol_dir == "ccw" else "right"
        h, w = seg_mask.shape
        lane = seg_mask[round(h * 0.48):round(h * 0.78), round(w * 0.25):round(w * 0.45)] if step_dir == "left" else (
            seg_mask[round(h * 0.48):round(h * 0.78), round(w * 0.55):round(w * 0.75)]
        )
        if lane.size and float(np.mean(lane == SEG_DEEP_OCEAN)) > 0.15:
            return False
        self._walk(step_dir)
        try:
            self.rt.sleep(0.24)
        finally:
            self._walk()
        return True

    def _hold_guarded(self, direction: str, duration_s: float, *, detour: bool = False) -> bool:
        end_at = task_time.monotonic() + max(0.05, float(duration_s))
        next_check = 0.0
        try:
            while task_time.monotonic() < end_at:
                self._guard()
                if detour and task_time.monotonic() >= next_check:
                    frame = self._frame()
                    if self._blocked(frame):
                        raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
                    if not detour_ground_clear(self._segment(frame), direction):
                        self._trace("脱困方向已离开沙滩，停止绕行。")
                        return False
                    self._sync_sprint(frame, want=False, mode="detour")
                    next_check = task_time.monotonic() + 0.12
                self._walk(direction)
                self.rt.sleep(min(0.08, max(0.01, end_at - task_time.monotonic())))
            return True
        finally:
            self._walk()

    def _pier_flank_unstick(self, frame: Frame, attempt: int) -> None:
        """Escalating back-out + inland sand-ramp lateral arc to clear pier walls & coastal corners."""
        sprinting = _safe_is_sprinting(frame, vertical_scale=self.rt.capture_vertical_scale)
        plan = build_pier_unstick_plan(self.patrol_dir, attempt=attempt, sprinting=sprinting)
        self.unsticks += 1
        self._trace(
            f"检测到码头/障碍卡点（第 {attempt} 次），退后 {plan.back_s:.2f}s → "
            f"{'左' if plan.side_dir == 'left' else '右'}侧绕行 {plan.side_s:.2f}s 脱困。",
        )
        self._walk()
        if not self._hold_guarded("backward", plan.back_s, detour=True):
            return
        if plan.tap_jump:
            self._tap_binding(_SPACE_BINDING, hold_s=0.04)
            self.rt.sleep(0.10)
        if not self._hold_guarded(plan.side_dir, plan.side_s, detour=True):
            return
        self._camera(round(plan.reaim_deg * self._yaw_scale), in_patrol=True)
        self.rt.sleep(0.08)

    def _turnaround_to_loop_dir(self) -> None:
        """Closed-loop turnaround back to locked CW/CCW loop direction, stopping the moment shoreline aligns."""
        turn_sign = -1 if self.patrol_dir == "ccw" else 1
        self._trace(f"当前朝向与锁定巡航方向（{self.heading.direction_label}）相反，闭环回转继续环岛。")
        self._walk()
        for step in range(12):
            self._camera(turn_sign * round(15.0 * self._yaw_scale), in_patrol=True)
            self.rt.sleep(0.08)
            if step >= 3:
                chk_frame = self._frame()
                chk_seg = self._segment(chk_frame)
                self._coastal_masks(chk_frame)
                if chk_seg is not None and infer_patrol_dir(
                    chk_seg, ocean_mask=self.last_ocean_mask, strict=True,
                ) == self.patrol_dir:
                    return

    def _post_catch_sweep(self) -> tuple[BeachDetection | None, Frame]:
        """Glance only toward a previously detected neighbour. Avoid a full sweep after every catch."""
        self._walk()
        pref = self._sibling_hint_dir
        self._sibling_hint_dir = 0.0
        steps_deg = (18.0 * pref,) if pref else ()
        net_deg = 0.0
        last_frame: Frame | None = None
        for step_deg in steps_deg:
            self._camera(round(step_deg * self._yaw_scale), in_patrol=False)
            net_deg += step_deg
            self.rt.sleep(0.04)
            f = self._frame()
            last_frame = f
            if self._blocked(f):
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            found = select_priority_target(self._detect(f))
            if found is not None:
                self._trace(
                    f"收获后环视发现附近海鲜 {found.class_id}（{found.center[0]:.0f}, {found.center[1]:.0f}），立即追捕。",
                )
                return (found, f)
        if abs(net_deg) >= 1.0:
            self._camera(round(-net_deg * self._yaw_scale), in_patrol=False)
            self.rt.sleep(0.04)
            return (None, self._frame())
        return (None, last_frame if last_frame is not None else self._frame())

    def _record_path_step(self, now: float, *, phase: str = "patrol") -> None:
        held = tuple(k for k in _MOVEMENT if self._held(k))
        self.path_memory.step_motion(
            held,
            now,
            sprinting=(self._move_mode in ("cruise", "sprint_chase")),
            phase=phase,
        )

    def _escape_obstacle_loop(self, now: float) -> None:
        """Path-memory loop breaker: restore shoreline heading, step onto sand side, and clear the obstacle."""
        sand_side = "left" if self.patrol_dir == "ccw" else "right"
        self._trace(
            f"路径记忆检测到同一障碍点往复打转，恢复巡航朝向并沿{'左' if sand_side == 'left' else '右'}侧沙滩一次性绕离。",
        )
        self._walk()
        rejoin = self.path_memory.detour_rejoin_yaw_deg(max_turn_deg=110.0)
        if rejoin is not None and abs(rejoin) >= 8.0:
            self._camera(round(rejoin * self._yaw_scale), in_patrol=True)
            self.rt.sleep(0.06)
        if self._hold_guarded(sand_side, 0.85, detour=True):
            self._record_path_step(task_time.monotonic(), phase="detour")
            self._hold_guarded("forward", 1.55, detour=True)
        self._record_path_step(task_time.monotonic(), phase="detour")
        self.path_memory.mark_loop_escape(task_time.monotonic())

    def _contour_view(self, dx: int, *, down: bool, initial: bool = False) -> None:
        """Combine yaw and pitch, starting each survey at the downward camera limit."""
        self._walk()
        steps = (11 if initial else 5) if down else 4
        for i in range(steps):
            part = round(dx * (i + 1) / steps) - round(dx * i / steps)
            self._camera(part, 260 if down else -(_LEVEL_DY // steps), yaw_scale=_SURVEY_PX_PER_DEG)
            self.rt.sleep(0.025)
        self.rt.sleep(0.075 if down else _SURVEY_SETTLE_S)
        self.last_ocean_mask = self.last_seg_mask = self.reef_frame = None
        self.reefs.clear()

    def _contour_frame(self) -> Frame:
        frame = self._frame()
        if self._blocked(frame):
            self._walk()
            raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
        return frame

    def _survey_sample(self, frame: Frame) -> bool:
        """Confirm weak/edge hits without moving the camera between the two frames."""
        previous: list[BeachDetection] = []
        for attempt in range(2):
            hits = self._detect(frame, survey=True)
            target = select_priority_target([d for d in hits if scan_candidate(d, previous)])
            if target is not None:
                # The species strategy handles the prompt after braking for a lobster.
                self._pursue(target, frame, status_due=True)
                return True
            if not hits or attempt:
                break
            previous = hits
            self.rt.sleep(0.035)
            frame = self._contour_frame()
        return False

    def _sweep_level(self, dx: int, steps: int, seconds: float) -> bool:
        """Turn in place, sampling each new heading. Inference counts toward the sweep time."""
        start = task_time.monotonic()
        sent = 0
        for index in range(1, steps + 1):
            end = round(dx * index / steps)
            self._camera(end - sent, yaw_scale=_SURVEY_PX_PER_DEG)
            sent = end
            self.last_ocean_mask = self.last_seg_mask = self.reef_frame = None
            self.reefs.clear()
            due = start + (index - 1) * seconds / steps
            self.rt.sleep(max(_VIEW_SETTLE_S, due + _VIEW_SETTLE_S - task_time.monotonic()))
            if self._survey_sample(self._contour_frame()):
                return True
        return False

    def _survey_shoal(self, side: str, hint: BeachDetection | None) -> bool:
        """Look ahead first, then scan toward the flats or a specific overhead hint."""
        self._contour_view(0, down=False)
        frame = self._contour_frame()
        feet = _feet_row(frame, self.rt.capture_vertical_scale)
        if feet is not None and feet < _LEVEL_FEET_Y - 15:
            self._camera(0, -180)
            self.rt.sleep(_SURVEY_SETTLE_S)
            frame = self._contour_frame()
        if self._survey_sample(frame):
            return True
        dx = round(survey_yaw(side, hint) * _SURVEY_PX_PER_DEG)
        if dx:
            steps, duration = (_SURVEY_STEPS, 1.0) if hint is None else (2, 0.24)
            if self._sweep_level(dx, steps, duration):
                return True
        # Only an empty scan can undo its own turn. A chase changes position.
        self._contour_view(-dx, down=True)
        return False

    def _scan_after_harvest(self, side: str, previous_count: int) -> None:
        """Each new confirmed catch earns one more search. Misses never re-arm it."""
        dx = round((-360 if side == "right" else 360) * _SURVEY_PX_PER_DEG)
        while previous_count < self.catches < self.options.max_catches:
            previous_count = self.catches
            self._walk()
            if not self._sweep_level(dx, _RING_STEPS, 1.6):
                break

    def _probe_outer_water(self, water: Frame, pier: Frame | None) -> bool | _RouteSight:
        """Close a visible gap to open water without seeking dry sand or opening the map."""
        if ahead_horizon_ocean_ratio(water) < 0.08 or ahead_corridor_water_ratio(water) > 0.05:
            return False
        until = task_time.monotonic() + 2.2
        advanced = False
        try:
            while task_time.monotonic() < until:
                if pier is not None and np.any(pier[160:460, 530:750]):
                    break
                self._walk("forward")
                advanced = True
                self.rt.sleep(0.10)
                frame = self._contour_frame()
                pier = self._coastal_masks(frame)
                ocean = self.last_ocean_mask
                sight, reef = self._watch_route(frame, ocean, pier, check_reefs=True)
                if sight is not None:
                    return sight
                if ocean is None or reef:
                    break
                water = extend_ocean_with_surf(frame, ocean, pier_mask=pier)
                if (np.mean(water[110:600] > 0) >= 0.03 or ahead_corridor_water_ratio(water) > 0.05
                        or ahead_horizon_ocean_ratio(water) < 0.08):
                    break
        finally:
            self._walk()
        return advanced

    def _watch_route(
        self, frame: Frame, ocean: Frame | None, pier: Frame | None, *,
        level: bool = False, check_reefs: bool = False,
    ) -> tuple[_RouteSight | None, bool]:
        """Share a single inference between navigation hazards and seafood on each fresh view."""
        if self.options.patrol_only and not check_reefs:
            return None, False
        boxes = self.detector.detect(frame, confidence=min(0.45, self.options.confidence))
        self._guard()
        blocked = check_reefs and any(
            d.class_id == 14 and d.confidence >= 0.45 and d.box[0] < 745 and d.box[2] > 535
            and d.box[3] > 175 and d.box[1] < 450 for d in boxes
        )
        previous, self._route_previous = self._route_previous, []
        now = task_time.monotonic()
        if self.options.patrol_only or now < self.cooldown:
            return None, blocked
        self.last_ocean_mask = ocean
        if not level:
            self.last_seg_mask = None
        candidates = self._filter_detections(boxes, frame, update_reefs=False)
        visible = [
            d for d in candidates
            if (level or (d.confidence >= 0.55 and math.dist(d.center, (640, 420)) >= 55))
            and clear_of_pier(d, pier, level=level)
        ]
        if level:
            hits = [
                hit for d in visible
                if scan_candidate(d, []) and (hit := self._verify_distant_lobster(frame, d)) is not None
            ]
        else:
            # A faint overhead silhouette needs two frames. Suppress only the
            # failed hint, so a different animal can interrupt immediately.
            self._route_previous = visible
            ignored = self._empty_hint if now < self._route_hint_after else None
            hits = [
                d for d in visible
                if scan_candidate(d, previous, min_confidence=0.80)
                and not (ignored and ignored.class_id == d.class_id and math.dist(ignored.center, d.center) <= 120)
            ]
        target = select_priority_target(hits)
        if target is None:
            return None, blocked
        self._walk()
        self._route_previous = []
        return _RouteSight(target, frame if level else None), blocked

    def _find_outer_water(self, tracker: CoastalAdaptiveTracker, side: str | None) -> bool | _RouteSight:
        """Search once at eye level, stopping as soon as two fresh views agree."""
        self._contour_view(0, down=False)
        step = round((-30 if side == "left" else 30) * _SURVEY_PX_PER_DEG)
        for index in range(12):
            if index:
                self._camera(step, yaw_scale=_SURVEY_PX_PER_DEG)
                self.rt.sleep(0.11)
            for sample in range(2):
                if sample:
                    self.rt.sleep(0.06)
                frame = self._contour_frame()
                ocean, pier = segment_coastal_scene(frame, tracker=tracker)
                self._guard()
                ground = self._segment(frame)
                sight, reef = self._watch_route(frame, ocean, pier, level=True, check_reefs=True)
                if sight is not None:
                    return sight
                if reef or not level_water_ahead(frame, ocean, pier, ground):
                    break
            else:
                self._contour_view(0, down=True)
                return True
        self._contour_view(0, down=True)
        return False

    def _approach_outer_edge(self, tracker: CoastalAdaptiveTracker, side: str | None) -> _RouteSight | None:
        """Walk a verified bearing only across shallow water. Return control on sight of the edge."""
        deadline = task_time.monotonic() + 3.5
        reference: Frame | None = None
        moved_at = task_time.monotonic()
        try:
            while task_time.monotonic() < deadline:
                frame = self._contour_frame()
                ocean, pier = segment_coastal_scene(frame, tracker=tracker)
                self._guard()
                water = extend_ocean_with_surf(frame, ocean, pier_mask=pier)
                sight, reef = self._watch_route(frame, ocean, pier, check_reefs=True)
                if sight is not None:
                    return sight
                if pier is not None and np.any(pier[150:460, 520:760]):
                    break
                corridor = ahead_corridor_water_ratio(water)
                if float(np.mean(water[110:600] > 0)) >= 0.03 or corridor > 0.05:
                    self._walk()
                    if side and corridor > 0.15:
                        # Facing the drop-off. Put it back on the original side of the patrol.
                        yaw = -45 if side == "right" else 45
                        self._camera(round(yaw * _SURVEY_PX_PER_DEG), yaw_scale=_SURVEY_PX_PER_DEG)
                        self.rt.sleep(0.11)
                    return None
                if reef or not shoal_lane_clear(self._segment(frame)):
                    break
                now = task_time.monotonic()
                if reference is None or coastal_scene_motion(
                    reference, frame, ocean_side=None, ocean_mask=water,
                ) >= 2.0:
                    reference, moved_at = frame, now
                elif now - moved_at >= 0.8:
                    break
                if now >= deadline:
                    break
                self._walk("forward")
                self.rt.sleep(0.10)
        finally:
            self._walk()
        return None

    def _contour_rejoin(self) -> None:
        """Recompute the fishing line from the new position, even while wading."""
        self._contour_view(0, down=True)
        self._need_post_catch_sweep = False
        self._sibling_hint_dir = 0.0

    def _contour_patrol(self) -> None:
        """Use fishing's top-down contour controller, keeping the original ocean side."""
        tracker = CoastalAdaptiveTracker()
        clock = SurveyClock()
        self._contour_frame()
        self._trace("启用海钓外沿巡线。" if self.options.patrol_only else "启用海钓外沿巡线，行进约 5 秒后停步查看浅滩。")
        self._contour_view(0, down=True, initial=True)
        while self.catches < self.options.max_catches:
            sight = self._follow_contour(tracker, clock)
            self._walk()
            clock.since = None
            self._route_previous = []
            before = self.catches
            side = self.side or "right"
            if sight is not None and sight.level_frame is not None:
                self._pursue(sight.target, sight.level_frame, status_due=True)
                chased = True
            else:
                chased = self._survey_shoal(side, sight.target if sight is not None else None)
            if chased:
                self._scan_after_harvest(side, before)
                if self.catches >= self.options.max_catches:
                    return
                self._contour_rejoin()
            # Failed hints must not postpone the regular five-second sweep.
            if chased or sight is None:
                clock = SurveyClock()
            self._empty_hint = sight.target if sight is not None and not chased else None
            self._route_hint_after = task_time.monotonic() + 1.5

    def _follow_contour(self, tracker: CoastalAdaptiveTracker, clock: SurveyClock) -> _RouteSight | None:
        """Return a sighting from any navigation phase, or None for a timed survey."""
        progress = StaticStallDetector()
        last_bearing = 0.0
        last_frame = None
        missing = pivots = straight = deck_checks = 0
        outer_searches = 0
        near_pier = False
        pier_hold = 0
        held_pier = None
        boost_until = 0.0
        while True:
            frame = self._contour_frame()
            now = task_time.monotonic()
            if not self.options.patrol_only:
                self._status(frame)
            ocean, pier = segment_coastal_scene(frame, tracker=tracker)
            self._guard()
            self.last_ocean_mask = ocean
            self.last_seg_mask = None
            # Follow the same drop-off as fishing. Shallows are traversable here.
            water = extend_ocean_with_surf(frame, ocean, pier_mask=pier)
            ocean_ratio = float(np.mean(water[110:600] > 0))
            if self.side is None:
                found = detect_ocean_side(frame, water)
                if found:
                    self.heading.lock(ocean_side_to_patrol_dir(found))
            side = self.side
            obstacle = analyze_pier_obstacle(pier)
            if isinstance(obstacle, PierDetected) and pier is not None:
                held_pier = pier
                pier_hold = 2 if obstacle.triggers_bypass else 0
            elif pier_hold:
                pier_hold -= 1
            else:
                held_pier = None
            has_pier = held_pier is not None
            on_deck = pier is not None and np.mean(pier[390:460, 590:690] > 0) >= 0.55
            sight, _ = self._watch_route(frame, ocean, held_pier if held_pier is not None else pier)
            if on_deck:
                self._walk()
                clock.since = None
                deck_checks += 1
                if deck_checks > 2 or np.mean(ocean[465:600, 585:695] > 0) > 0.05:
                    raise _Abort("码头桥面没有安全退路，已停步。")
                self._sync_sprint(frame, want=False, mode="detour")
                self._hold_guarded("backward", 0.28)
                progress.reset_samples()
                continue
            deck_checks = 0
            if sight is not None:
                return sight
            if has_pier and not near_pier:
                self.pier_hits += 1
                self._trace("俯视巡线发现码头，暂停侧看，沿码头外缘绕行。")
            near_pier = has_pier
            plan = plan_coastal_contour_2d(
                water, side, **fishing_contour_options(held_pier, bumped=now < boost_until),
            ) if side and (ocean_ratio >= 0.03 or has_pier) else None
            if plan is None or not side:
                self._walk()
                clock.since = None
                last_frame = None
                progress.reset_samples()
                straight = 0
                missing += 1
                if missing > 12:
                    raise _Abort("俯视寻岸未找到可通行路线，停止以免打转。")
                self._sync_sprint(frame, want=False, mode="recovery")
                if missing <= 2:
                    probe = self._probe_outer_water(water, pier)
                    if isinstance(probe, _RouteSight):
                        return probe
                    if probe:
                        continue
                # Beyond camera range, more top-down yaw cannot reveal the outer edge.
                # Two short checks cover a transient loss. Then use the raised view.
                if missing >= 3 and not has_pier and ocean_ratio < 0.03:
                    if outer_searches >= 2:
                        raise _Abort("两次贴近外沿后仍未找回巡线，已停步。")
                    if outer_searches:
                        # Start beside the obstructed heading rather than walking into it again.
                        retry_yaw = 30 if side == "left" else -30
                        self._camera(round(retry_yaw * _SURVEY_PX_PER_DEG), yaw_scale=_SURVEY_PX_PER_DEG)
                    outer_searches += 1
                    bearing = self._find_outer_water(tracker, side)
                    if isinstance(bearing, _RouteSight):
                        return bearing
                    if not bearing:
                        raise _Abort("平视环扫未确认可通行的深海方向，已停步。")
                    sight = self._approach_outer_edge(tracker, side)
                    if sight is not None:
                        return sight
                    last_bearing = 0.0
                    pivots = 0
                    continue
                check_yaw = -30 if side == "left" else 30
                self._camera(round(check_yaw * _SURVEY_PX_PER_DEG), yaw_scale=_SURVEY_PX_PER_DEG)
                self.rt.sleep(0.11)
                continue
            missing = 0
            pivot, _, dx = contour_2d_steer_step(side, plan.bearing_deg, last_bearing)
            last_bearing = plan.bearing_deg
            if last_frame is not None and clock.since is not None:
                motion = coastal_scene_motion(last_frame, frame, ocean_side=side, ocean_mask=ocean)
                clock.observe(now, motion)
            last_frame = frame
            if pivot:
                self._walk()
                straight = 0
                pivots += 1
                if pivots > 16:
                    raise _Abort("沿岸转向未能收敛，已停步。")
                self._camera(dx, in_patrol=True)
                self.rt.sleep(0.085)
                progress.reset_samples()
                continue
            pivots = 0
            if self._held("forward") and progress.stalled(frame, ocean, side, now, water_mask_full=water):
                progress.unstick_attempts += 1
                if progress.unstick_attempts > 3:
                    raise _Abort("沿岸巡线持续受阻，已停步。")
                self._walk()
                self._sync_sprint(frame, want=False, mode="detour")
                self.unsticks += 1
                straight = 0
                boost_until = now + 3.5
                # Use fishing's temporary clearance rather than a sand-only escape.
                if np.mean(ocean[465:600, 585:695] > 0) <= 0.05 and (
                    held_pier is None or not np.any(held_pier[465:600, 585:695])
                ):
                    self._hold_guarded("backward", 0.25)
                progress.reset_samples()
                last_bearing = 0.0
                continue
            outer_searches = 0
            if (not self.options.patrol_only and not has_pier and now >= self.cooldown
                    and clock.due and abs(plan.bearing_deg) < 28):
                return None
            # Inference time is also travel time if W was already held on capture.
            moving_since = now if self._held("forward") else task_time.monotonic()
            self._walk("forward")
            corridor = ahead_corridor_water_ratio(water)
            clear = not has_pier and now >= boost_until and should_contour_2d_sprint(
                walking=True, plan=plan, ocean_ratio=ocean_ratio, ahead_corridor_ratio=corridor,
            )
            straight = straight + 1 if clear else 0
            sprint = not has_pier and now >= boost_until and should_contour_2d_sprint(
                walking=True, plan=plan, ocean_ratio=ocean_ratio, ahead_corridor_ratio=corridor,
                straight_patrol_ticks=straight,
                currently_sprinting=_safe_is_sprinting(frame, vertical_scale=self.rt.capture_vertical_scale),
            )
            self._sync_sprint(frame, want=sprint, mode="detour" if has_pier else "cruise" if sprint else "align")
            self._record_path_step(now, phase="detour" if has_pier else "patrol")
            if dx:
                self._camera(dx, in_patrol=True)
            if not has_pier:
                clock.since = moving_since
            self.rt.sleep(0.045)

    def _patrol(self) -> None:
        self._reset_scan()
        progress = StaticStallDetector()
        steering = PatrolSteering()
        settled_at = 0.0
        patrol_tick = 0
        cached_pier_mask: Frame | None = None
        pier_ahead = False
        pier_bypass_since: float | None = None
        pier_reentry_since: float | None = None
        pier_clear_streak = 0
        pier_clear_walk_s = 0.0
        pier_last_tick = 0.0
        pier_bypass_cooldown_until = 0.0
        pier_failures = 0
        pier_failed_at = -math.inf
        no_fwd_ticks = 0
        missing_ticks = stable_ticks = 0
        recent_reefs_at = -999.0
        last_reef_stamp_at = -999.0
        seeking_sand = False
        while self.catches < self.options.max_catches:
            patrol_tick += 1
            frame = self._frame()
            if self._blocked(frame):
                self._walk()
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            previous = self._last_approach_target
            recheck_pose = previous is not None and lobster_warning(previous) is not None
            dets = self._detect(frame, locked=previous if recheck_pose else None) if pier_bypass_since is None else []
            raw_seg = None
            if pier_bypass_since is None and (self.sand_return.pending or self.options.patrol_only):
                raw_seg = self._segment(frame)
                if self._return_to_sand(frame, raw_seg, task_time.monotonic()):
                    cached_pier_mask = None
                    pier_ahead = seeking_sand = False
                    no_fwd_ticks = missing_ticks = stable_ticks = 0
                    progress.reset_samples()
                    steering = PatrolSteering()
                    continue
            target = None if self.options.patrol_only else select_priority_target(dets)
            spotted_lobster = target is not None and get_species_strategy(target.class_id).cautious
            if spotted_lobster:
                # Brake and hold on the detection frame, before OCR, path bookkeeping and prompt matching.
                self._begin_sneak(frame)
            prompt = target is not None and not spotted_lobster and self._prompt(frame, fast=True)
            if prompt:
                self._walk()
            now = task_time.monotonic()
            can_pursue = not self.options.patrol_only and pier_bypass_since is None and (
                spotted_lobster or recheck_pose or prompt or (now >= self.cooldown and not self.prompt_used)
            )
            # An eligible runner with no catch prompt always enters _advance_visible,
            # where the first camera correction precedes the usual status check.
            fast_entry = (
                can_pursue and not prompt and target is not None
                and target.class_id in FLEEING_SMALL and not self._held("primary_action")
            )
            if not self.options.patrol_only and not fast_entry:
                self._status(frame)
            self._record_path_step(now, phase="detour" if pier_bypass_since is not None else "patrol")
            if can_pursue:
                if recheck_pose:
                    # A fresh animal may unblock the prompt after losing a warning pose.
                    self._last_approach_target = None
                    if target is not None and get_species_strategy(target.class_id).cautious:
                        self.prompt_used = False
                if target is not None:
                    self._need_post_catch_sweep = False
                    siblings = [d for d in dets if d is not target and math.dist(d.center, target.center) > 45.0]
                    if siblings:
                        sib = select_priority_target(siblings)
                        if sib is not None:
                            self._sibling_hint_dir = 1.0 if sib.center[0] >= PLAYER_SCREEN_CENTER[0] else -1.0
                elif not prompt and self._need_post_catch_sweep:
                    self._need_post_catch_sweep = False
                    if self._sibling_hint_dir:
                        target, frame = self._post_catch_sweep()
                    if target is not None:
                        prompt = self._prompt(frame, fast=not get_species_strategy(target.class_id).cautious)
                if target is not None:
                    self._reset_scan()
                    no_fwd_ticks = 0
                    missing_ticks = stable_ticks = 0
                    self.reef_orbiter.reset(now, apply_cooldown=False)
                    catches_before = self.catches
                    pursue_t0 = task_time.monotonic()
                    self._pursue(target, frame, prompt=prompt, resume_patrol=True, status_due=fast_entry)
                    self.reefs = []
                    self.reef_frame = None
                    # Only reset stall detector on a real catch or sustained chase (>= 2.5s),
                    # never on quick 0.4s failed locks over a boulder that would mask getting wedged!
                    if self.catches > catches_before or (task_time.monotonic() - pursue_t0) >= 2.5:
                        progress = StaticStallDetector()
                    steering = PatrolSteering()
                    cached_pier_mask = None
                    self.last_ocean_mask = None
                    pier_ahead = False
                    continue

            if raw_seg is None:
                raw_seg = self._segment(frame)
            on_beach = raw_seg is not None and is_beach_underfoot(raw_seg)
            if not seeking_sand and not self.initial_looks and raw_seg is not None and faces_seagrass_edge(raw_seg):
                self._retreat_from_seagrass(frame, raw_seg)
                progress.reset_samples()
                steering = PatrolSteering()
                pier_bypass_since = None
                pier_ahead = False
                cached_pier_mask = None
                no_fwd_ticks = missing_ticks = stable_ticks = 0
                seeking_sand = True
                continue
            if seeking_sand:
                # Shallows alone (including a second view of the same grass) cannot end recovery.
                pier = self._coastal_masks(frame)
                if raw_seg is not None and on_beach and np.mean(raw_seg[100:163, 72:248] == SEG_BEACH_SAND) >= 0.10:
                    route = plan_sand_edge_route(
                        raw_seg, patrol_dir=self.patrol_dir, ocean_mask=self.last_ocean_mask, pier_mask=pier,
                    )
                    if (
                        route is not None and route.mode in ("sand_edge", "dry_sand")
                        and route.forward_clear and not route.pier_wall_ahead
                    ):
                        seeking_sand = False
                        self._reset_scan()
                        self._trace("已离开海草坡，沿沙滩继续巡逻。")
                        continue
                if self._initial_look(raw_seg, frame, pier_mask=pier, sand_only=True):
                    seeking_sand = False
                self.rt.sleep(0.18)
                continue
            if pier_bypass_since is not None and self.patrol_dir in ("ccw", "cw"):
                p_mask = self._coastal_masks(frame)
                blocking, p_obs = is_pier_blocking_oblique(p_mask)
                ground_clear = p_mask is not None and detour_ground_clear(
                    raw_seg, ocean_mask=self.last_ocean_mask, pier_mask=p_mask,
                )
                sand_ahead = blocking and pier_forward_sand(raw_seg, p_mask, self.last_ocean_mask)
                if on_beach:
                    pier_reentry_since = None
                elif sand_ahead:
                    # Only probe a short distance from the verge, rechecking each frame.
                    if pier_reentry_since is None:
                        pier_reentry_since = now
                    sand_ahead = now - pier_reentry_since < 0.45
                if blocking or not ground_clear:
                    pier_clear_streak = 0
                    pier_clear_walk_s = 0.0
                else:
                    if pier_clear_streak and self._held("forward"):
                        pier_clear_walk_s += min(0.25, now - pier_last_tick)
                    pier_clear_streak += 1
                pier_last_tick = now
                step = compute_pier_bypass_step(
                    p_obs,
                    self.patrol_dir,
                    elapsed_s=now - pier_bypass_since,
                    clear_streak=pier_clear_streak,
                    clear_walk_s=pier_clear_walk_s,
                    ground_clear=ground_clear,
                    sand_ahead=sand_ahead,
                    side_clear=pier_sand_flank(raw_seg, p_mask, self.patrol_dir),
                    back_clear=detour_ground_clear(raw_seg, "backward", pier_mask=p_mask),
                )
                self._walk(*step.walk_keys)
                self._sync_sprint(frame, want=False, mode="detour")
                yaw = step.yaw_deg
                if step.cleared:
                    pier_failures = 0
                elif not step.active:
                    # Repeating the same retreat against the ramp leaves the camera
                    # facing the rail. Look down a visible sand lane and recheck it.
                    pier_failures = pier_failures + 1 if now - pier_failed_at < 10.0 else 1
                    pier_failed_at = now
                    if pier_failures >= 4:
                        raise _Abort("码头连续绕行受阻，已停步，避免在同一位置反复后退。")
                    if pier_failures >= 2 and blocking:
                        lane = sand_return_keys(
                            raw_seg, ocean_mask=self.last_ocean_mask, pier_mask=p_mask,
                            reef_boxes=[], patrol_dir=None,
                        )
                        if "left" in lane or "right" in lane:
                            yaw = -30.0 if "left" in lane else 30.0
                if yaw:
                    self._camera(round(yaw * self._yaw_scale), in_patrol=True)
                if not step.active:
                    pier_bypass_since = None
                    pier_clear_streak = 0
                    pier_ahead = False
                    cached_pier_mask = None
                    pier_bypass_cooldown_until = now + (3.0 if step.cleared else 1.5)
                    self.path_memory.finish_detour(now, grace_s=3.0)
                    self.path_memory.mark_obstacle(
                        "pier",
                        commit_side="left" if self.patrol_dir == "ccw" else "right",
                        now=now,
                    )
                    steering = PatrolSteering()
                    progress.reset_samples()
                    message = "已沿干沙通过码头，保持原巡航方向。" if step.cleared else "码头侧方通道受阻，停步重新判断沙滩。"
                    self._trace(message)
                    self.rt.sleep(0.08)
                    continue
                self.rt.sleep(0.05)
                continue

            seg_mask = raw_seg
            if frame is self.reef_frame and self.reefs:
                recent_reefs_at = now
            reef_boxes = (
                [d.box for d in self.reefs]
                if (frame is self.reef_frame or (now - recent_reefs_at) <= 0.45) and self.reefs
                else []
            )

            # Reuse MaaPetit's built-in `coastal_seg.onnx` every 2nd patrol frame for BOTH:
            # 1) sunset/dusk/night-robust `ocean_mask` (prevents sunset water being misread as sand/crabs!)
            # 2) wooden-pier `pier_mask` closed-loop bypass!
            if (
                self.pier_segmenter is not None
                and self.pier_segmenter.ready
                and (cached_pier_mask is None or pier_ahead or patrol_tick % 2 == 0 or self.initial_looks or not on_beach)
            ):
                cached_pier_mask = self._coastal_masks(frame)
                pier_ahead, pier_obs = is_pier_blocking_oblique(cached_pier_mask)
                if pier_ahead and not self.initial_looks:
                    self._walk()
                    self._sync_sprint(frame, want=False, mode="detour")
                    if now < pier_bypass_cooldown_until:
                        # Never hand an occluding pier back to the ordinary pivot controller.
                        self.rt.sleep(0.10)
                        continue
                    self.reef_orbiter.reset(now, apply_cooldown=False)
                    if self.patrol_dir is None and isinstance(pier_obs, PierDetected):
                        pier_cx = 0.5 * (pier_obs.pier_left_x + pier_obs.pier_right_x)
                        inferred = "ccw" if pier_cx >= 640.0 else "cw"
                        if self.heading.lock(inferred):
                            self._trace(f"根据木质码头方位锁定巡航方向：{self.heading.direction_label}。")
                    if self.patrol_dir in ("ccw", "cw") and (
                        on_beach or pier_sand_flank(raw_seg, cached_pier_mask, self.patrol_dir)
                        or pier_forward_sand(raw_seg, cached_pier_mask, self.last_ocean_mask)
                    ):
                        # Leave the lost-route counter intact when there is no safe way in.
                        no_fwd_ticks = missing_ticks = stable_ticks = 0
                        self.pier_hits += 1
                        self.path_memory.begin_detour()
                        pier_bypass_since = task_time.monotonic()
                        pier_reentry_since = None
                        pier_clear_walk_s = 0.0
                        pier_clear_streak = 0
                        self._trace("检测到木码头，保持镜头方向，沿可通行的沙地绕行。")
                        continue

            if on_beach and seg_mask is not None:
                seg_mask = heal_beach_seg_mask(
                    seg_mask,
                    frame,
                    pier_mask=cached_pier_mask,
                    ocean_mask=self.last_ocean_mask,
                )
                self.last_seg_mask = seg_mask

            # Continuous debounced anti-reversal check (sunset-aware): suppressed briefly right after
            # exiting a pier/reef detour so oblique exit frames never snap 180° back into the same obstacle!
            if (
                on_beach and not self.initial_looks and not pier_ahead
                and not self.path_memory.detour_grace_active(now)
                and self.heading.check_reversed(seg_mask, ocean_mask=self.last_ocean_mask, now=now)
            ):
                self._turnaround_to_loop_dir()
                cached_pier_mask = None
                self.path_memory.reset_reference()
                no_fwd_ticks = missing_ticks = stable_ticks = 0
                progress.reset_samples()
                steering = PatrolSteering()
                continue

            # Proactive hard reef collision-avoidance backed by `CoastalPathMemory`:
            # commits consistently to the sand side, caps yaw so we never flip CW<->CCW, and escapes loops!
            if on_beach and not pier_ahead and reef_boxes and self.initial_looks == 0:
                forced_side = self.path_memory.committed_side_near(now, kind="reef")
                avoid = compute_reef_avoidance(
                    reef_boxes,
                    seg_mask,
                    self.patrol_dir,
                    forced_side=forced_side,
                    yaw_from_cruise_deg=self.path_memory.yaw_from_cruise(),
                )
                if avoid.active:
                    self.reef_orbiter.reset(now, apply_cooldown=True)
                    if (now - last_reef_stamp_at) >= 0.85 and avoid.detour_side in ("left", "right"):
                        self.path_memory.mark_obstacle("reef", commit_side=avoid.detour_side, now=now)
                        last_reef_stamp_at = now
                    if self.patrol_dir in ("ccw", "cw") and self.path_memory.is_loop_trapped(now):
                        self._escape_obstacle_loop(now)
                        progress.reset_samples()
                        steering = PatrolSteering()
                        continue
                    if avoid.yaw_deg != 0.0:
                        self._camera(round(avoid.yaw_deg * self._yaw_scale), in_patrol=True)
                    self._walk(*avoid.walk_keys)
                    no_fwd_ticks = 0
                    if self.options.debug and now >= self.next_trace:
                        self.next_trace = now + 1.5
                        self._trace(
                            f"近距礁石避障：向{'左' if avoid.detour_side == 'left' else '右'}侧绕行"
                            f"（键={','.join(avoid.walk_keys)}，偏转 {avoid.yaw_deg:+.0f}°）。",
                        )
                    self.rt.sleep(0.03)
                    continue

            # Coastal reef perimeter orbiting ONLY on freshly detected reefs (never stale post-catch reefs!).
            if (
                on_beach and not self.initial_looks and not pier_ahead
                and not self.reef_orbiter.active
                and frame is self.reef_frame
                and self.reefs
                and self.patrol_dir in ("ccw", "cw")
            ):
                if self.reef_orbiter.maybe_start(self.reefs, seg_mask, self.patrol_dir, now):
                    self._trace("发现近岸礁石，绕行查看附近的虾、蟹和海胆。")
            if self.reef_orbiter.active and on_beach and not self.initial_looks:
                cmd = self.reef_orbiter.step(self.reefs, seg_mask, now)
                if cmd.yaw_deg != 0.0:
                    self._camera(round(cmd.yaw_deg * self._yaw_scale), in_patrol=True)
                if cmd.active and cmd.walk_keys:
                    self._walk(*cmd.walk_keys)
                    self.rt.sleep(0.02)
                    continue
                if cmd.done:
                    self._walk()
                    steering = PatrolSteering()

            plan: BeachRoute | None = (
                plan_sand_edge_route(
                    seg_mask,
                    patrol_dir=self.patrol_dir,
                    reef_boxes=reef_boxes,
                    pier_mask=cached_pier_mask,
                    ocean_mask=self.last_ocean_mask,
                    pier_ahead=pier_ahead,
                )
                if on_beach and seg_mask is not None
                else None
            )
            bearing = plan.bearing_deg if plan is not None else 0.0
            if plan is not None and reef_boxes and not plan.pier_wall_ahead:
                sand_pref = -1.0 if plan.patrol_dir == "ccw" else 1.0
                bearing = max(
                    -58.0,
                    min(58.0, bearing + reef_apf_avoidance_deg(reef_boxes, feet_y=540.0, preferred_side=sand_pref)),
                )
            pivot = plan is None or not plan.forward_clear or abs(bearing) > 52.0
            if plan is None or (pivot and (self.initial_looks or no_fwd_ticks >= 7)):
                self._walk()
                stable_ticks = 0
                missing_ticks += 1
                if not self.initial_looks and missing_ticks < 4:
                    self.rt.sleep(0.07)
                    continue
                no_fwd_ticks = 0
                self.reef_orbiter.reset(now, apply_cooldown=False)
                self._initial_look(raw_seg, frame, pier_mask=cached_pier_mask)
                if not self.initial_looks:
                    cached_pier_mask = None
                    missing_ticks = 0
                progress.reset_samples()
                steering = PatrolSteering()
                self.rt.sleep(0.18)
                continue

            missing_ticks = 0
            if self.initial_looks:
                stable_ticks += 1
                if stable_ticks < 3:
                    self.rt.sleep(0.07)
                    continue
            if self.heading.lock(plan.patrol_dir):
                self._trace(f"已锁定贴沙边巡航方向：{self.heading.direction_label}。")
            self._reset_scan()

            if not self._held("forward"):
                settled_at = now + 0.45
            elif now >= settled_at and seg_mask is not None:
                deep_full = cv2.resize(
                    (seg_mask == SEG_DEEP_OCEAN).astype(np.uint8) * 255,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                water_full = cv2.resize(
                    ((seg_mask == SEG_DEEP_OCEAN) | (seg_mask == SEG_SHALLOW_SHOAL)).astype(np.uint8) * 255,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                if progress.stalled(frame, deep_full, plan.ocean_side, now, water_mask_full=water_full):
                    progress.unstick_attempts += 1
                    self._pier_flank_unstick(frame, progress.unstick_attempts)
                    progress.reset_samples()
                    steering = PatrolSteering()
                    continue

            if pivot:
                self._walk()
                no_fwd_ticks += 1
            else:
                no_fwd_ticks = 0
                if plan.camera_deg is not None:
                    # Let the pier fall behind before correcting toward the water again.
                    strafe = plan.strafe
                    if strafe == plan.ocean_side and (plan.on_shallows or now < pier_bypass_cooldown_until):
                        strafe = None
                    patrol_keys = ("forward", strafe) if strafe else ("forward",)
                else:
                    patrol_keys = quantize_wasd_8way(bearing) if abs(bearing) >= 26.0 else ("forward",)
                if "backward" in patrol_keys:
                    patrol_keys = ("forward",)
                self._walk(*patrol_keys)
                self._sync_sprint(frame, want=plan.sprint_clear, mode="cruise" if plan.sprint_clear else "align")
                if plan.mode == "sand_edge" and abs(bearing) <= 24.0:
                    self.path_memory.record_cruising_heading()
            view = bearing if plan.camera_deg is None or pivot else plan.camera_deg
            yaw = steering.yaw(view, self._yaw_scale, pivot=pivot)
            if yaw:
                self._camera(yaw, in_patrol=True)
            if self.options.debug and now >= self.next_trace:
                self.next_trace = now + 2.0
                wall_tag = " [墙/码头避让]" if plan.pier_wall_ahead else ""
                self._trace(
                    f"贴沙巡航[{plan.mode}]{wall_tag} 偏角 {bearing:+.1f}°，转镜 {yaw:+d}，"
                    f"净转 {self.heading.patrol_yaw_deg:+.0f}°，浅滩={plan.on_shallows}，停步={pivot}。",
                )
            self.rt.sleep(0.05 if pivot else 0.008)

    def _ensure_tongs(self) -> bool:
        """Auto-equip beachcombing tongs via the Tab radial wheel (9 o'clock) before patrolling."""
        if not self.tongs_equip.tongs_action_ready:
            return True
        frame = self._frame()
        if is_map_overlay_frame(frame):
            raise _Abort("地图遮挡游戏画面，已停止赶海。")
        return ensure_tongs_equipped(self.rt, self.adapter, self.hud, self.tongs_equip, frame=frame)

    def _trace(self, text: str) -> None:
        if self.options.debug:
            self.rt.log(text, detail=True)

    def _save_summary(self, status: str, reason: str = "") -> None:
        """A hard exit cannot run finally. Keep the last confirmed count across restarts."""
        if self.summary_path is None:
            return
        try:
            write_json(self.summary_path, {
                "status": status, "catches": self.catches, "reason": reason,
                "updated_at": int(wall_time.time()),
            })
        except OSError:
            self.summary_path = None
            self.rt.log("无法保存赶海退出状态，本次仅记录消息日志。", after_stop=True)

    def run(self) -> bool:
        if self.summary_path is not None:
            previous = read_json(self.summary_path)
            if isinstance(previous, dict) and previous.get("status") == "running":
                count = previous.get("catches", 0)
                self.rt.log(f"上次赶海未记录结束，可能意外退出。最后确认收获 {count} 只。")
        self._save_summary("running")
        stop_status = "interrupted"
        stop_reason = "未正常结束"
        try:
            if not self.options.patrol_only and not self.tongs.ready:
                stop_reason = "缺少黄色赶海钳提示模板"
                return False
            if debug_hud.is_active():
                debug_hud.set_stage(
                    "patrolling",
                    "海岸巡逻赶海中",
                    f"目标 {self.options.max_catches} 次，策略 {self.options.target_mode}",
                    mode="beachcombing",
                    extra={"catches": 0, "max_catches": self.options.max_catches},
                    force=True,
                )
            while self.catches < self.options.max_catches:
                self.generation = self.adapter.generation
                try:
                    if not self.options.patrol_only and not self._ensure_tongs():
                        stop_status = "interrupted"
                        stop_reason = "切换赶海钳失败"
                        return False
                    if self.options.contour_patrol:
                        self._contour_patrol()
                    else:
                        self._level()
                        self._patrol()
                except _Rescan:
                    self.adapter.release()
                    self.cooldown = 0.0
                    continue
            stop_status = "completed"
            stop_reason = "已达到捕获上限。"
            return True
        except TaskStopped:
            stop_status = "stopped"
            stop_reason = "手动停止"
            raise
        except _Abort as exc:
            stop_status = "interrupted"
            stop_reason = str(exc)
            return False
        except Exception as exc:
            stop_reason = f"意外退出（{type(exc).__name__}）"
            raise
        finally:
            try:
                self.adapter.release()
                if self._harvest_stats is not None:
                    self._harvest_stats.finish(status=stop_status, stop_reason=stop_reason)
            except Exception as exc:
                stop_status = "interrupted"
                stop_reason = f"结束清理异常（{type(exc).__name__}），此前状态为{stop_reason}"
                raise
            finally:
                self._save_summary(stop_status, stop_reason)
                label = {"completed": "完成", "stopped": "停止", "interrupted": "中断"}[stop_status]
                self.rt.log(f"赶海{label}，确认收获 {self.catches} 只。{stop_reason}", after_stop=True)


@agent_action("maapetit.beachcombing")
class BeachcombingAction(CustomAction):
    def run(self, context, argv) -> bool:
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)
        options = _Options.parse(params)
        detector = get_beach_detector()
        if detector is None:
            runtime.log("赶海目标检测模型（beachcombing_det.onnx）不可用，请检查模型文件。")
            return False
        segmenter = get_beach_segmenter()
        if segmenter is None:
            runtime.log("赶海地形分割模型（beach_seg.onnx）不可用，请检查模型文件。")
            return False
        pier_segmenter = get_coastal_segmenter()
        network = NetworkReconnectGuard.from_context(context, params=params)
        return _BeachRun(
            runtime,
            detector,
            segmenter,
            options,
            network,
            pier_segmenter=pier_segmenter,
            summary_path=app_root() / "cache" / "beachcombing-last-run.json",
        ).run()
