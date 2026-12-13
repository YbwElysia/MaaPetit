"""斜平视贴沙滩靠海一侧绕岛赶海：模块化调度抓帧、优先级追踪、礁石环绕避障、防卡码头巡航与分种类捕捞策略。"""
from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time as wall_time

import cv2
from maa.custom_action import CustomAction
import numpy as np

from maapetit.agent.beachcombing.capture import FastWin32Grabber
from maapetit.agent.beachcombing.navigation import (
    BeachRoute,
    PatrolHeadingTracker,
    PatrolSteering,
    StaticStallDetector,
    build_pier_unstick_plan,
    compute_pier_bypass_step,
    heal_beach_seg_mask,
    infer_patrol_dir,
    is_forward_ground_beach,
    is_pier_blocking_oblique,
    path_hits_deep_ocean,
    patrol_dir_to_ocean_side,
    plan_sand_edge_route,
    score_coastal_water_view,
)
from maapetit.agent.beachcombing.path_memory import CoastalPathMemory
from maapetit.agent.beachcombing.reef import ReefOrbiter, compute_reef_avoidance, reef_apf_avoidance_deg
from maapetit.agent.beachcombing.species import ChaseContext, get_species_strategy
from maapetit.agent.beachcombing.tool import TongsEquipVision, ensure_tongs_equipped
from maapetit.agent.beachcombing.tracking import (
    CLAWED_FRONT,
    CLAWED_LOBSTER,
    CLAWED_RAISED,
    LANGOUSTINE,
    LANGOUSTINE_FRONT,
    ChaseSteering,
    PreemptDebouncer,
    TargetKalman2D,
    compute_chase_steering,
    desired_overhead_pitch,
    in_catch_zone,
    is_clamp_sweet_spot,
    is_near_level_target,
    match_target,
    project_oblique_shift,
    quantize_wasd_8way,
    reacquire_fast_target,
    select_priority_target,
    should_preempt_target,
    target_overlaps_player,
)
from maapetit.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
    BeachDetection,
    BeachDetectorAI,
    BeachSegmenterAI,
    get_beach_crop_detector,
    get_beach_detector,
    get_beach_segmenter,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_ai import CoastalSegmenterAI, PierDetected, get_coastal_segmenter
from maapetit.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    CoastalAdaptiveTracker,
    coastal_scene_motion,
    extract_shore_features,
    match_shore_progress,
)
from maapetit.agent import debug_hud
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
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
from maapetit.agent.navigation import map_return
from maapetit.agent.navigation.beacon_nav import SPRINT_GLOW_ROI, VK_LSHIFT, VK_SPACE, _is_sprinting
from maapetit.agent.navigation.controller import (
    MAX_CAMERA_PIXELS,
    ForegroundInput,
    _parse_win32_controller_info,
    relative_camera,
)
from maapetit.agent.network_recovery import NetworkFatal, NetworkReconnectGuard, NetworkRecovered, NetworkStopped
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped, task_time
from maapetit.agent.tongs_vision import CATCH_FAST_ROI, TongsVision


# Five -200 dy steps lift a steep top-down view to the standard oblique beachcombing view.
_LEVEL_DY = 1000
_LEVEL_FEET_Y = 540
_PITCH_STEP = 200
_NEAR_STEP = 140
_INITIAL_LOOK_DEG = 32.0
_MAX_INITIAL_LOOKS = 14
_MAX_MISSES = 12
_NO_CATCH_TIMEOUT = 180.0
_APPROACH_TIMEOUT = 15.0
_APPROACH_YAW_RUN_DEG = 26.0
_APPROACH_YAW_PIVOT_DEG = 42.0
_APPROACH_YAW_ARRIVAL_DEG = 14.0
_SPRINT_HYSTERESIS_S = 0.25
_POSE_TIMEOUT = 6.0
_CONFIRM_TIMEOUT = 2.8
_MAX_RECHASES = 2
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)
_SPACE_BINDING = Binding("key", VK_SPACE)
_MOVEMENT = ("forward", "backward", "left", "right")
# Per-species acquisition thresholds: keep rare lobsters (5..9) sensitive at `options.confidence` (0.25),
# while filtering low-confidence decorative beach shells / dry-sand props misclassified as small seafood (0..4).
_SMALL_SEAFOOD_MIN_CONF = 0.45
_SMALL_RECHASE_MIN_CONF = 0.38
_SMALL_DRY_SAND_MIN_CONF = 0.72
_SHELL_MIN_CONF = 0.75
_PATROL_DIRS = frozenset(("auto", "ccw", "cw"))
_MODES = {
    "all": frozenset(range(10)),
    "small": frozenset(range(5)),
    "lobster": CLAWED_LOBSTER,
    "langoustine": LANGOUSTINE,
}

_BEACH_MODE = FishingModeConfig(mode_label="赶海")
# Re-exported module aliases preserving backward compatibility for tests and diagnostics.
_FastWin32Grabber = FastWin32Grabber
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
    use_dml: bool = os.name == "nt"
    model_path: Path | None = None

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
            mode not in _MODES
            or direction not in _PATROL_DIRS
            or not 1 <= count <= 999
            or not 0.01 <= confidence <= 1.0
        ):
            raise ValueError("请检查赶海目标、巡航方向、数量 (1–999) 和置信度 (1%–100%)。")
        path = str(params.get("model_path") or "").strip()
        return cls(
            max_catches=count,
            confidence=confidence,
            target_mode=mode,
            patrol_direction=direction,
            auto_eat=params.get("auto_eat", True) is True,
            record_harvest=params.get("record_harvest", True) is True,
            debug=params.get("debug") is True,
            use_dml=params.get("use_dml", os.name == "nt") is True,
            model_path=Path(path) if path else None,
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
        crop_detector: BeachDetectorAI | None = None,
        pier_segmenter: CoastalSegmenterAI | None = None,
        harvest_tracker: HarvestSessionTracker | None = None,
    ) -> None:
        self.rt = runtime
        self.adapter: ForegroundInput = runtime._foreground_input()
        self.generation = self.adapter.generation
        self.detector = detector
        self.crop_detector = crop_detector
        self.segmenter = segmenter
        self.pier_segmenter = pier_segmenter
        self.options = options
        self.network = network
        self.tracker = CoastalAdaptiveTracker()
        self.heading = PatrolHeadingTracker(
            patrol_dir=None if options.patrol_direction == "auto" else options.patrol_direction,
        )
        self.path_memory = CoastalPathMemory()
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
        self.tongs = TongsVision()
        self.tongs_equip = TongsEquipVision()
        self.food = FoodVision()
        self.hud = FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        self.dialogue = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        self.initial_looks = 0
        self._scan_best_water = 0
        self._scan_best_step = 0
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
        self.last_catch = task_time.monotonic()
        self.next_status = 0.0
        self.cooldown = 0.0
        self._move_mode = "cruise"
        self._forward_since: float | None = None
        self._sprint_toggle_at = -999.0
        self._sprint_stop_at = -999.0
        self._sprint_last_frame: Frame | None = None
        self._need_fresh_after = 0.0
        parsed = _parse_win32_controller_info(getattr(getattr(runtime, "controller", None), "info", None))
        self._fast_grabber = FastWin32Grabber(parsed[0] if parsed is not None else None)
        self._next_ipc_sync = 0.0
        self._last_confirm_radiant = False
        self._last_confirm_new = False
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
        return map_return.YAW_PX_PER_DEG

    @property
    def _pitch_scale(self) -> float:
        return max(0.85, min(1.5, self._yaw_scale / map_return.YAW_PX_PER_DEG))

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
        # Never call adapter.release() to brake: a raised clawed lobster must keep MouseLeft held.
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

    def _sync_sprint(self, frame: Frame, *, want: bool, mode: str | None = None) -> None:
        """FSM-gated Sprint toggle (`LShift`) with steady-run hysteresis to eliminate toggle churn."""
        if mode is not None:
            self._move_mode = mode
        if frame is self._sprint_last_frame or self.rt.stopped or not self.adapter.foreground():
            return
        now = task_time.monotonic()
        if want:
            if self._forward_since is None or (now - self._forward_since) < _SPRINT_HYSTERESIS_S:
                return
            if (now - self._sprint_toggle_at) < 1.6:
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
        self.rt.log(f"赶海自动{'开启' if want else '关闭'}疾跑[{self._move_mode}]。", detail=True)

    def _camera(self, dx: int, dy: int = 0, *, in_patrol: bool = False) -> None:
        self._guard()
        dx = max(-MAX_CAMERA_PIXELS, min(MAX_CAMERA_PIXELS, int(dx)))
        dy = max(-280, min(280, int(dy)))
        if not relative_camera(self.rt.controller, dx, dy, humanize=False):
            self._guard()
            raise _Abort("无法控制赶海视角。")
        if dx != 0 or dy != 0:
            self._need_fresh_after = wall_time.monotonic()
        self.heading.record_yaw(dx, self._yaw_scale, in_patrol=in_patrol)
        if dx != 0 and self._yaw_scale > 0.0:
            self.path_memory.record_yaw(float(dx) / self._yaw_scale)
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
            if self._prompt(frame):
                self._walk()
                self._status(frame)
                target = select_priority_target(self._detect(frame))
                if target is not None or self.options.target_mode == "all":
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
    def _recovery(self) -> Generator[None]:
        """Release input and lift ONLY pitch back to oblique view — never unwind horizontal yaw blindly."""
        self.chase_dy = 0
        cancelled = False
        try:
            yield
        except (TaskStopped, _Rescan):
            cancelled = True
            raise
        finally:
            self.adapter.release()
            dy = self.chase_dy
            self.chase_dy = 0
            if (
                not cancelled
                and not self.rt.stopped
                and self.generation == self.adapter.generation
                and self.adapter.foreground()
            ):
                while dy > 0:
                    lift = min(240, dy)
                    self._camera(0, -lift)
                    dy -= lift
                    self.rt.sleep(0.06)
                self._guard()

    def _frame(self, *, fast: bool = False, in_chase: bool = False) -> Frame:
        self._guard()
        frame: Frame | None = None
        now_wall = wall_time.monotonic()
        if fast and now_wall < self._next_ipc_sync:
            frame = self._fast_grabber.grab(after_ts=self._need_fresh_after)
            if frame is not None:
                self._need_fresh_after = 0.0
        if frame is None:
            frame = self.rt.capture()
            self._need_fresh_after = 0.0
            self._next_ipc_sync = now_wall + (6.0 if in_chase else 3.5)
            self._guard()
            net = check_network_guard(self.network, self.rt, frame, self.hud, self.adapter)
            if isinstance(net, NetworkStopped):
                raise TaskStopped("重连期间已停止赶海。")
            if isinstance(net, NetworkFatal):
                raise _Abort(net.message)
            if isinstance(net, NetworkRecovered):
                raise _Rescan
        self._guard()
        self._check_timeout()
        return frame

    def _check_timeout(self) -> None:
        if task_time.monotonic() - self.last_catch >= _NO_CATCH_TIMEOUT:
            raise _Abort("连续 3 分钟没有确认到赶海收获，请检查赶海钳及角色位置。")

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
        """Species-aware confidence & terrain gate: rare lobsters stay sensitive; beach shells/junk rejected."""
        base = self.options.confidence
        if d.class_id in LANGOUSTINE or d.class_id in CLAWED_LOBSTER:
            return d.confidence >= base
        on_dry = self._on_inland_dry_ground(d.center)
        if d.class_id == 4:
            # Decorative shells on dry sand are non-catchable beach props; even in water require high confidence.
            if on_dry:
                return False
            return d.confidence >= max(_SHELL_MIN_CONF, base)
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
        allowed = _MODES[self.options.target_mode]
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
        warnings = [d for d in detections if d.class_id in (CLAWED_RAISED, LANGOUSTINE_FRONT)]
        fish_shadows = [d for d in detections if d.class_id == 13 and d.confidence >= 0.25]
        result = []
        for d in detections:
            if d.class_id not in allowed:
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
            if warnings and d.class_id not in (CLAWED_RAISED, LANGOUSTINE_FRONT):
                warning = match_target(d, warnings)
                x1, y1, x2, y2 = d.box
                if warning and x1 <= warning.center[0] <= x2 and y1 <= warning.center[1] <= y2:
                    continue
            result.append(d)
        return result

    def _detect(self, frame: Frame, *, confidence: float | None = None) -> list[BeachDetection]:
        if confidence is None:
            detections = self.detector.detect(frame, confidence=self.options.confidence)
            self._guard()
            return self._filter_detections(detections, frame, update_reefs=True, enforce_acquisition_gate=True)
        detections = self.detector.detect(frame, confidence=confidence)
        self._guard()
        return self._filter_detections(detections, frame, update_reefs=True, enforce_acquisition_gate=False)

    def _detect_crop(
        self, frame: Frame, center: tuple[float, float], *, confidence: float | None = None,
    ) -> list[BeachDetection] | None:
        if self.crop_detector is None or not self.crop_detector.ready:
            return None
        thr = self.options.confidence if confidence is None else confidence
        detections = self.crop_detector.detect_crop(frame, center, crop_size=512, confidence=thr)
        self._guard()
        return self._filter_detections(
            detections, frame, update_reefs=False, enforce_acquisition_gate=(confidence is None),
        )

    def _segment(self, frame: Frame) -> Frame | None:
        seg = self.segmenter.segment(frame)
        self._guard()
        mask = seg.mask if seg is not None else None
        self.last_seg_mask = mask
        return mask

    def _prompt(self, frame: Frame, *, fast: bool = False) -> bool:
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

    def _catch(self, frame: Frame, *, clawed: bool) -> Frame | None:
        self._walk()
        self._guard()
        self.prompt_used = True
        self.prompt_retry_at = math.inf
        if clawed or self._held("primary_action"):
            # Release IS the capture when holding MouseLeft (clawed lobster sneak, or if a langoustine/crab
            # flickered briefly to class 9 while sneaking); never call press_key while LMB is already held!
            self._set("primary_action", False)
            self.releases += 1
        elif not self.rt.press_key("primary_action", post_delay=0):
            self.prompt_retry_at = task_time.monotonic() + 2.5
            return None
        else:
            self.taps += 1
        self._guard()
        return frame

    def _approach(
        self, target: BeachDetection | None, frame: Frame, *, prompt: bool | None = None,
    ) -> Frame | None:
        """High-FPS closed-loop pursuit driven by per-species strategies, Kalman Lead-Intercept & APF reefs."""
        deadline = task_time.monotonic() + _APPROACH_TIMEOUT
        pose_since = None
        misses = 0
        close = False
        last_angle = 0.0
        expected = (0.0, 0.0)
        moved_big = False
        last_cam_turn_deg = 0.0
        last_cam_pitch_dy = 0
        prompt_streak = 0
        escape_dir = 0.0
        step_idx = 0
        in_arrival_now = False
        approach_wall_t0 = wall_time.monotonic()
        last_kf_wall = approach_wall_t0
        approach_frames = 0
        entry_cautious = target is not None and get_species_strategy(target.class_id).cautious
        if prompt is None:
            prompt = self._prompt(frame, fast=not entry_cautious)
        entry_brake = prompt or target is None or get_species_strategy(target.class_id).should_brake_on_entry(
            target, prompt_visible=prompt,
        )
        if entry_brake:
            self._walk()
            self._sync_sprint(frame, want=False, mode="sneak")
        if target is None:
            if prompt and self.options.target_mode == "all":
                return self._catch(frame, clawed=False)
            return None
        current = target
        kf = TargetKalman2D(*target.center)
        preempt_guard = PreemptDebouncer(min_hits=2)
        self.acquired += 1
        self.next_trace = 0.0
        x, y = target.center
        self.rt.log(
            f"跟踪赶海目标[{get_species_strategy(target.class_id).name}] {target.class_id}（{x:.0f}, {y:.0f}）。",
            detail=True,
        )
        try:
            while task_time.monotonic() < deadline:
                self._guard()
                step_idx += 1
                kind = current.class_id
                strategy = get_species_strategy(kind)
                scale = self.rt.capture_vertical_scale
                feet = 360 + (_LEVEL_FEET_Y - 360 - self.chase_dy * 0.06 / self._pitch_scale) * scale
                x, y = current.center
                raw_dist = math.hypot(x - PLAYER_SCREEN_CENTER[0], (feet - y) / max(0.5, scale))
                lead_s = strategy.lead_seconds(current, raw_dist)
                aim_xy = kf.lead_point(lead_s=lead_s) if lead_s > 0.0 else (x, y)
                pred_clamp_xy = kf.lead_point(0.22)
                prompt_streak = (prompt_streak + 1) if prompt else 0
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
                    prompt_streak=prompt_streak,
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
                    escape_dir=escape_dir,
                    last_angle=last_angle,
                )
                in_arrival_now = steer.in_arrival
                near = in_catch_zone(current)
                decision = strategy.decide(
                    ChaseContext(
                        target=current,
                        prompt_visible=prompt,
                        holding_primary=self._held("primary_action"),
                        in_catch_zone=near,
                        misses=misses,
                        was_waiting_pose=pose_since is not None,
                        raw_distance_px=raw_dist,
                        in_arrival=steer.in_arrival,
                        strafe_dir=steer.strafe_dir,
                        clamp_ready=clamp_ready,
                    )
                )

                if decision.action == "wait_pose":
                    self._walk()
                    self._sync_sprint(frame, want=False, mode=decision.move_mode)
                    if decision.hold_primary:
                        self._set("primary_action", True)
                    if pose_since is None:
                        pose_since = task_time.monotonic()
                        if decision.log_message:
                            self.rt.log(decision.log_message)
                    if task_time.monotonic() - pose_since >= _POSE_TIMEOUT:
                        return None
                elif decision.action == "start_sneak":
                    pose_since = None
                    self._walk()
                    self._sync_sprint(frame, want=False, mode=decision.move_mode)
                    self._set("primary_action", True)
                    misses = 0
                elif decision.action == "catch_release":
                    return self._catch(frame, clawed=True)
                elif decision.action == "catch_tap":
                    return self._catch(frame, clawed=False)
                else:
                    was_waiting = pose_since is not None
                    pose_since = None
                    close = close or (not misses and is_near_level_target(current, vertical_scale=scale))
                    # For fast small seafood (`not strategy.cautious`), NEVER slam the brakes on a single
                    # 55ms dropped frame (`misses == 1`) — keep sprint momentum continuous!
                    if misses >= (1 if strategy.cautious else 2):
                        self._walk()
                    elif misses == 0:
                        angle = steer.angle_deg
                        apf_deg = 0.0
                        if not steer.in_arrival and self.reefs:
                            pref_side = 1.0 if (x - PLAYER_SCREEN_CENTER[0]) >= 0.0 else -1.0
                            apf_deg = reef_apf_avoidance_deg(
                                [r.box for r in self.reefs],
                                feet_y=feet,
                                preferred_side=pref_side,
                                target_center=(x, y),
                            )
                            angle = max(-52.0, min(52.0, angle + apf_deg))
                        if abs(x - PLAYER_SCREEN_CENTER[0]) >= 24.0:
                            escape_dir = 1.0 if x > PLAYER_SCREEN_CENTER[0] else -1.0
                        moving = self._held("forward")
                        if not strategy.cautious:
                            # Compute camera yaw FIRST, then subtract `cam_turn_deg` from `ground_bearing_deg`
                            # so 8-way WASD covers ONLY the residual angle (eliminates camera+WASD double overshoot
                            # and keeps the avatar body facing dead-straight 12:00 when approaching to clamp!).
                            if steer.in_arrival:
                                yaw_cap, kd = _APPROACH_YAW_ARRIVAL_DEG, 0.28
                            else:
                                yaw_cap = _APPROACH_YAW_RUN_DEG if abs(steer.ground_bearing_deg) <= 67.5 else _APPROACH_YAW_PIVOT_DEG
                                kd = 0.16
                            yaw = _yaw_step(angle, last_angle, self._yaw_scale, limit=yaw_cap, deadband=2.2, kd=kd)
                            cam_turn_now = float(yaw) / self._yaw_scale
                            residual_bearing = steer.ground_bearing_deg - cam_turn_now
                            move_keys: list[str] = list(quantize_wasd_8way(residual_bearing))
                            advance = "forward" in move_keys
                            if abs(apf_deg) >= 8.0:
                                apf_side = "left" if apf_deg < 0.0 else "right"
                                move_keys = [k for k in move_keys if k not in ("left", "right")]
                                move_keys.append(apf_side)
                        else:
                            if steer.in_arrival:
                                aligned = abs(x - PLAYER_SCREEN_CENTER[0]) <= (165.0 if moving else 135.0) and steer.ahead_px > 12.0
                            else:
                                aligned = abs(angle) <= (32.0 if moving else 24.0) and steer.ahead_px > 18.0
                            advance = aligned and not (was_waiting and near)
                            move_keys = ["forward"] if advance else []
                            if abs(apf_deg) >= 8.0:
                                move_keys.append("left" if apf_deg < 0.0 else "right")
                            elif decision.allow_strafe and steer.strafe_dir is not None:
                                move_keys.append(steer.strafe_dir)
                            if steer.in_arrival:
                                yaw_cap, kd = _APPROACH_YAW_ARRIVAL_DEG, 0.28
                            else:
                                yaw_cap = _APPROACH_YAW_RUN_DEG if advance else _APPROACH_YAW_PIVOT_DEG
                                kd = 0.16
                            yaw = _yaw_step(angle, last_angle, self._yaw_scale, limit=yaw_cap, deadband=2.2, kd=kd)
                        last_angle = angle
                        want_dy = desired_overhead_pitch(current, vertical_scale=scale, max_dy=540)
                        if close and abs(x - PLAYER_SCREEN_CENTER[0]) <= 250.0 and y <= 560.0:
                            want_dy = max(want_dy, 360)
                        want_dy_scaled = round(want_dy * self._pitch_scale)
                        remaining = want_dy_scaled - self.chase_dy
                        down = min(round(_NEAR_STEP * self._pitch_scale), remaining) if remaining >= 40 else 0
                        if advance and steer.ahead_px > 135.0 and (step_idx == 1 or step_idx % 6 == 0):
                            seg_mask = self._segment(frame)
                            if seg_mask is not None and path_hits_deep_ocean(
                                seg_mask,
                                current.center,
                                ocean_mask=self.last_ocean_mask,
                                reef_boxes=[r.box for r in self.reefs],
                            ):
                                self._walk()
                                self.rt.log("目标路径经过深海，放弃追击并回到沙边。")
                                return None
                        # Engage synchronized 8-way WASD IMMEDIATELY alongside camera rotation (zero action/view lag!).
                        if move_keys:
                            self._walk(*move_keys)
                            self._sync_sprint(frame, want=decision.want_sprint, mode=decision.move_mode)
                        else:
                            self._walk()
                            if strategy.cautious:
                                self._sync_sprint(frame, want=False, mode=decision.move_mode)
                        moved_big = abs(yaw) > 90 or down != 0
                        last_cam_turn_deg = float(yaw) / self._yaw_scale
                        last_cam_pitch_dy = int(down)
                        if yaw or down:
                            self._camera(yaw, down)
                            self.chase_dy += down
                            expected = project_oblique_shift(yaw / self._yaw_scale, down, vertical_scale=scale)
                        else:
                            self._need_fresh_after = 0.0
                        now = task_time.monotonic()
                        if self.options.debug and now >= self.next_trace:
                            self.next_trace = now + 1.0
                            kvx, kvy = kf.vel
                            _, _, regime = kf.motion_state()
                            self.rt.log(
                                f"赶海跟踪[{strategy.name}/{self._move_mode}] {kind}（{x:.0f}, {y:.0f}）"
                                f"偏角 {angle:+.1f}°/地{steer.ground_bearing_deg:+.0f}°，转镜 ({yaw}, {down})，俯视={self.chase_dy}，"
                                f"v=({kvx:+.0f},{kvy:+.0f})[{regime}]，键={','.join(move_keys) or 'stop'}。",
                                detail=True,
                            )

                max_misses = 28 if self._held("primary_action") else _MAX_MISSES
                if misses >= max_misses:
                    self.rt.log(f"连续 {misses} 帧未匹配目标，恢复巡逻。")
                    return None
                self.rt.sleep(0.008 if moved_big else 0.004)
                moved_big = False
                frame = self._frame(fast=True, in_chase=True)
                now_wall = wall_time.monotonic()
                dt_kf = max(0.01, min(0.25, now_wall - last_kf_wall))
                last_kf_wall = now_wall
                approach_frames += 1
                if self._blocked(frame):
                    return None
                # For cautious lobsters (海螯虾/螯龙虾), scan the full central/upper-right catch ROI
                # (no predictive gating — trigger purely on the yellow tongs catch icon!).
                prompt = self._prompt(frame, fast=not strategy.cautious)
                if prompt and (strategy.cautious or misses > 0):
                    self._walk()
                pred_xy = kf.predict(dt_kf, cam_shift=expected)
                track_conf = max(0.14, self.options.confidence * 0.65)
                detections: list[BeachDetection] | None = None
                full_scan_ran = False
                use_crop = (
                    misses == 0
                    and not preempt_guard.pending
                    and (step_idx % 6 != 0)
                    and self.crop_detector is not None
                    and self.crop_detector.ready
                )
                if use_crop:
                    detections = self._detect_crop(frame, pred_xy, confidence=track_conf)
                match = (
                    match_target(current, detections, expected_shift=expected)
                    if detections is not None
                    else None
                )
                if match is None:
                    detections = self._detect(frame, confidence=track_conf)
                    full_scan_ran = True
                    match = match_target(current, detections, expected_shift=expected)
                    if match is None and current.class_id not in CLAWED_LOBSTER:
                        match = reacquire_fast_target(current, detections)
                # Mid-chase strict priority preemption (multi-frame debounced to reject 1-frame flickers):
                # 海螯虾 > 螯龙虾 > 小型虾蟹海胆贝壳.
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
                    cand = (
                        should_preempt_target(
                            current,
                            detections or (),
                            min_confidence=self.options.confidence,
                            in_arrival=in_arrival_now,
                            holding_sneak=self._held("primary_action"),
                        )
                        if detections
                        else None
                    )
                    better = preempt_guard.confirm(cand)
                    if better is not None:
                        self.rt.log(
                            f"发现更高优先级目标 {better.class_id}（{better.center[0]:.0f}, {better.center[1]:.0f}），"
                            f"切换追捕（原目标 {current.class_id}）。",
                            detail=True,
                        )
                        current, misses = better, 0
                        kf.reset(*better.center)
                        expected = (0.0, 0.0)
                        pose_since = None
                        continue
                if match is None:
                    misses += 1
                    self.missed += 1
                    kvx = kf.vel[0]
                    off_center = abs(current.center[0] - PLAYER_SCREEN_CENTER[0])
                    was_close = close or in_arrival_now or current.center[1] >= 310.0
                    fleeing_side = off_center >= 220.0 or abs(kvx) >= 65.0
                    should_turn_back = (
                        not self._held("primary_action")
                        and get_species_strategy(current.class_id).allow_lookback
                        and current.class_id not in (CLAWED_RAISED, LANGOUSTINE_FRONT)
                        and (
                            (fleeing_side and ((misses in (1, 3) and off_center >= 220.0) or misses in (2, 4)))
                            or (was_close and misses in (2, 3, 4))
                        )
                    )
                    if was_close and not fleeing_side and misses == 1 and not self._held("primary_action"):
                        # Single-frame close occlusion: tilt camera slightly steeper WITHOUT releasing W/Sprint!
                        rem = round(420 * self._pitch_scale) - self.chase_dy
                        if rem >= 40:
                            lift_cam = min(round(100 * self._pitch_scale), rem)
                            self._camera(0, lift_cam)
                            self.chase_dy += lift_cam
                            expected = project_oblique_shift(
                                0.0, lift_cam, vertical_scale=self.rt.capture_vertical_scale,
                            )
                            moved_big = True
                            last_cam_turn_deg = 0.0
                            last_cam_pitch_dy = int(lift_cam)
                    elif should_turn_back:
                        self._walk()
                        turn_dir = (
                            (1.0 if kvx > 35.0 else (-1.0 if kvx < -35.0 else escape_dir))
                            or (1.0 if current.center[0] >= PLAYER_SCREEN_CENTER[0] else -1.0)
                        )
                        chase_turn = round(turn_dir * 28.0 * self._yaw_scale)
                        lift_cam = 0
                        if misses <= 2 and current.center[1] >= 310.0:
                            rem = round(540 * self._pitch_scale) - self.chase_dy
                            if rem > 0:
                                lift_cam = min(round(_NEAR_STEP * self._pitch_scale), rem)
                        self._camera(chase_turn, lift_cam)
                        self.chase_dy += lift_cam
                        expected = project_oblique_shift(
                            chase_turn / self._yaw_scale, lift_cam, vertical_scale=self.rt.capture_vertical_scale,
                        )
                        moved_big = True
                        last_cam_turn_deg = float(chase_turn) / self._yaw_scale
                        last_cam_pitch_dy = int(lift_cam)
                    if misses >= 3 and detections and not self._held("primary_action"):
                        # When a CLOSE target was just occluded/passed over, finish the look-back search
                        # (misses 2..5) BEFORE letting a distant same-tier crab steal focus!
                        cur_tier = get_species_strategy(current.class_id).priority_tier
                        candidates = [
                            d
                            for d in detections
                            if self._passes_acquisition_gate(d)
                            and (
                                not was_close
                                or misses >= 6
                                or get_species_strategy(d.class_id).priority_tier < cur_tier
                                or math.dist(d.center, current.center) <= 260.0
                            )
                        ]
                        alt = select_priority_target(candidates)
                        if alt is not None:
                            current, misses = alt, 0
                            close = False
                            kf.reset(*alt.center)
                            preempt_guard.reset()
                            expected = (0.0, 0.0)
                else:
                    kf.update(
                        *match.center,
                        cam_turn_deg=last_cam_turn_deg,
                        cam_pitch_dy=last_cam_pitch_dy,
                    )
                    last_cam_turn_deg = 0.0
                    last_cam_pitch_dy = 0
                    if abs(kf.vel[0]) >= 45.0:
                        escape_dir = 1.0 if kf.vel[0] > 0 else -1.0
                    self.matched += 1
                    current, misses = match, 0
                    expected = (0.0, 0.0)
            self._walk()
            self.rt.log("赶海接近超时，恢复巡逻。")
            return None
        finally:
            self.chase_frames += approach_frames
            self.chase_wall_s += max(0.0, wall_time.monotonic() - approach_wall_t0)

    def _confirm(self, before: Frame, *, allow_rechase: bool = False) -> str | None:
        started = task_time.monotonic()
        deadline = started + _CONFIRM_TIMEOUT
        self._last_confirm_radiant = False
        self._last_confirm_new = False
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

    def _pursue(self, target: BeachDetection | None, frame: Frame, *, prompt: bool | None = None) -> None:
        name = None
        before = None
        cur_target = target
        cur_frame = frame
        cur_prompt = prompt
        with self._recovery():
            for attempt in range(_MAX_RECHASES + 1):
                before = self._approach(cur_target, cur_frame, prompt=cur_prompt)
                self._walk()
                if before is not None:
                    self.rt.log("已按黄色提示使用赶海钳，等待收获。", detail=True)
                elif self._held("primary_action") or (cur_target is not None and cur_target.class_id == LANGOUSTINE_FRONT):
                    self.prompt_used = True
                    self.prompt_retry_at = math.inf
                allow_rechase = (
                    before is not None
                    and attempt < _MAX_RECHASES
                    and (cur_target is None or get_species_strategy(cur_target.class_id).allow_rechase)
                )
                try:
                    name = self._confirm(before, allow_rechase=allow_rechase) if before is not None else None
                    break
                except _MissedClamp as missed:
                    self.rt.log("未夹中，继续追击附近移动目标。", detail=True)
                    cur_target = missed.target
                    cur_frame = missed.frame
                    cur_prompt = None
            if name is None and self.options.debug:
                self.rt.diagnostic(
                    "beachcombing", "目标丢失或未确认收获", image=before if before is not None else cur_frame,
                    details={"class_id": cur_target.class_id if cur_target is not None else None},
                )
        now = task_time.monotonic()
        if name is not None:
            self.catches += 1
            self.last_catch = now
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
            # `_confirm()` already waited for the catch toast/animation -> ZERO post-catch blind cooldown!
            # Immediately scan on the very next frame so clustered crabs right next to us are chained back-to-back.
            self.cooldown = 0.0
            self.prompt_used = False
            self.prompt_retry_at = 0.0
            self._need_post_catch_sweep = True
        else:
            self.cooldown = now + 0.35
            self._sibling_hint_dir = 0.0
            self._need_post_catch_sweep = False
            if before is not None and (cur_target is None or get_species_strategy(cur_target.class_id).allow_rechase):
                self.prompt_retry_at = self.cooldown
        self.heading.arm_post_chase_check()

    def _initial_look(self, seg_mask: Frame | None = None) -> None:
        """Scan in place for shoreline; after a full 360° scan, step ONLY toward ocean or clear beach sand."""
        water_score = score_coastal_water_view(seg_mask, ocean_mask=self.last_ocean_mask)
        if water_score > self._scan_best_water:
            self._scan_best_water = water_score
            self._scan_best_step = self.initial_looks
        if self.initial_looks >= _MAX_INITIAL_LOOKS:
            # Full 360° scan finished with no locked shoreline -> turn toward the direction with most
            # real ocean, and ONLY walk forward toward ocean or clear sand (NEVER into inland grass/trees!).
            turn_sign = 1 if self.patrol_dir == "ccw" else -1
            if self._scan_best_water >= 80:
                back_steps = max(0, self.initial_looks - self._scan_best_step) % _MAX_INITIAL_LOOKS
                if back_steps > _MAX_INITIAL_LOOKS // 2:
                    steps = _MAX_INITIAL_LOOKS - back_steps
                    rot = turn_sign
                else:
                    steps = back_steps
                    rot = -turn_sign
                for _ in range(steps):
                    self._camera(rot * round(_INITIAL_LOOK_DEG * self._yaw_scale), in_patrol=True)
                    self.rt.sleep(0.04)
                self.rt.log("环顾一圈未贴到水线，朝向海域短步移动重新寻岸。", detail=True)
                self._hold_guarded("forward", 1.0)
            elif is_forward_ground_beach(seg_mask, ocean_mask=self.last_ocean_mask):
                self.rt.log("环顾一圈未见深海，沿前方开阔沙滩短步寻岸。", detail=True)
                self._hold_guarded("forward", 0.9)
            self.initial_looks = 0
            self._scan_best_water = 0
            self._scan_best_step = 0
            return
        if self.initial_looks == 0:
            self.rt.log("前方未见清晰沙边或海岸线，原地平滑转镜寻找岸边。")
        turn_sign = 1 if self.patrol_dir == "ccw" else -1
        self._camera(turn_sign * round(_INITIAL_LOOK_DEG * self._yaw_scale), in_patrol=True)
        self.initial_looks += 1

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

    def _hold_guarded(self, direction: str, duration_s: float) -> None:
        self._walk(direction)
        end_at = task_time.monotonic() + max(0.05, float(duration_s))
        try:
            while task_time.monotonic() < end_at:
                self._guard()
                self.rt.sleep(min(0.08, max(0.01, end_at - task_time.monotonic())))
        finally:
            self._walk()

    def _pier_flank_unstick(self, frame: Frame, attempt: int) -> None:
        """Escalating back-out + inland sand-ramp lateral arc to clear pier walls & coastal corners."""
        sprinting = _safe_is_sprinting(frame, vertical_scale=self.rt.capture_vertical_scale)
        plan = build_pier_unstick_plan(self.patrol_dir, attempt=attempt, sprinting=sprinting)
        self.unsticks += 1
        self.rt.log(
            f"检测到码头/障碍卡点（第 {attempt} 次），退后 {plan.back_s:.2f}s → "
            f"{'左' if plan.side_dir == 'left' else '右'}侧绕行 {plan.side_s:.2f}s 脱困。",
            detail=True,
        )
        self._walk()
        self._hold_guarded("backward", plan.back_s)
        if plan.tap_jump:
            self._tap_binding(_SPACE_BINDING, hold_s=0.04)
            self.rt.sleep(0.10)
        self._hold_guarded(plan.side_dir, plan.side_s)
        self._camera(round(plan.reaim_deg * self._yaw_scale), in_patrol=True)
        self.rt.sleep(0.08)

    def _turnaround_to_loop_dir(self) -> None:
        """Closed-loop turnaround back to locked CW/CCW loop direction, stopping the moment shoreline aligns."""
        turn_sign = -1 if self.patrol_dir == "ccw" else 1
        self.rt.log(f"当前朝向与锁定巡航方向（{self.heading.direction_label}）相反，闭环回转继续环岛。", detail=True)
        self._walk()
        for step in range(6):
            self._camera(turn_sign * round(30.0 * self._yaw_scale), in_patrol=True)
            self.rt.sleep(0.06)
            if step >= 2:
                chk_frame = self._frame(fast=True)
                chk_seg = self._segment(chk_frame)
                chk_ocean: Frame | None = None
                if self.pier_segmenter is not None and self.pier_segmenter.ready:
                    c_res = self.pier_segmenter.segment(chk_frame)
                    self._guard()
                    chk_ocean = c_res.ocean_mask if c_res is not None else None
                    self.last_ocean_mask = chk_ocean
                if chk_seg is not None and infer_patrol_dir(chk_seg, ocean_mask=chk_ocean) == self.patrol_dir:
                    return

    def _post_catch_sweep(self) -> tuple[BeachDetection | None, Frame]:
        """Fast ~0.35s 250° glance around the catch spot to chain paired/clustered crabs back-to-back."""
        self._walk()
        pref = self._sibling_hint_dir
        if pref == 0.0:
            pref = 1.0 if self.patrol_dir == "ccw" else -1.0
        self._sibling_hint_dir = 0.0
        # Glance preferred side (+45°, +90°), then opposite side (-45°, -90°); return cleanly to 0° if empty.
        steps_deg = (45.0 * pref, 45.0 * pref, -135.0 * pref, -45.0 * pref)
        net_deg = 0.0
        last_frame: Frame | None = None
        for step_deg in steps_deg:
            self._camera(round(step_deg * self._yaw_scale), in_patrol=False)
            net_deg += step_deg
            self.rt.sleep(0.04)
            f = self._frame(fast=True)
            last_frame = f
            if self._blocked(f):
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            found = select_priority_target(self._detect(f))
            if found is not None:
                self.rt.log(
                    f"收获后环视发现附近海鲜 {found.class_id}（{found.center[0]:.0f}, {found.center[1]:.0f}），立即追捕。",
                    detail=True,
                )
                return (found, f)
        if abs(net_deg) >= 1.0:
            self._camera(round(-net_deg * self._yaw_scale), in_patrol=False)
            self.rt.sleep(0.04)
        return (None, last_frame if last_frame is not None else self._frame(fast=True))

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
        self.rt.log(
            f"路径记忆检测到同一障碍点往复打转，恢复巡航朝向并沿{'左' if sand_side == 'left' else '右'}侧沙滩一次性绕离。",
            detail=True,
        )
        self._walk()
        rejoin = self.path_memory.detour_rejoin_yaw_deg(max_turn_deg=110.0)
        if rejoin is not None and abs(rejoin) >= 8.0:
            self._camera(round(rejoin * self._yaw_scale), in_patrol=True)
            self.rt.sleep(0.06)
        self._hold_guarded(sand_side, 0.85)
        self._record_path_step(task_time.monotonic(), phase="detour")
        self._hold_guarded("forward", 1.55)
        self._record_path_step(task_time.monotonic(), phase="detour")
        self.path_memory.mark_loop_escape(task_time.monotonic())

    def _patrol(self) -> None:
        progress = StaticStallDetector()
        steering = PatrolSteering()
        settled_at = 0.0
        patrol_tick = 0
        cached_pier_mask: Frame | None = None
        pier_ahead = False
        pier_bypass_since: float | None = None
        pier_clear_streak = 0
        pier_bypass_cooldown_until = 0.0
        no_fwd_ticks = 0
        recent_reefs_at = -999.0
        last_reef_stamp_at = -999.0
        while self.catches < self.options.max_catches:
            patrol_tick += 1
            frame = self._frame(fast=True)
            if self._blocked(frame):
                self._walk()
                raise _Abort("检测到地图、对话或弹窗遮挡，已停止赶海。")
            prompt = self._prompt(frame, fast=True)
            if prompt:
                self._walk()
            self._status(frame)
            now = task_time.monotonic()
            self._record_path_step(now, phase="detour" if pier_bypass_since is not None else "patrol")
            if prompt or (now >= self.cooldown and not self.prompt_used):
                dets = self._detect(frame)
                target = select_priority_target(dets)
                if target is not None:
                    self._need_post_catch_sweep = False
                    siblings = [d for d in dets if d is not target and math.dist(d.center, target.center) > 45.0]
                    if siblings:
                        sib = select_priority_target(siblings)
                        if sib is not None:
                            self._sibling_hint_dir = 1.0 if sib.center[0] >= PLAYER_SCREEN_CENTER[0] else -1.0
                elif not prompt and self._need_post_catch_sweep:
                    self._need_post_catch_sweep = False
                    target, frame = self._post_catch_sweep()
                if target is not None or (prompt and self.options.target_mode == "all"):
                    self.reef_orbiter.reset(now, apply_cooldown=False)
                    catches_before = self.catches
                    pursue_t0 = task_time.monotonic()
                    self._pursue(target, frame, prompt=prompt)
                    self.reefs = []
                    self.reef_frame = None
                    # Only reset stall detector on a real catch or sustained chase (>= 2.5s),
                    # never on quick 0.4s failed locks over a boulder that would mask getting wedged!
                    if self.catches > catches_before or (task_time.monotonic() - pursue_t0) >= 2.5:
                        progress = StaticStallDetector()
                    steering = PatrolSteering()
                    cached_pier_mask = None
                    pier_ahead = False
                    pier_bypass_since = None
                    pier_clear_streak = 0
                    continue

            # Closed-loop wooden-pier bypass mode using MaaPetit's built-in `coastal_seg.onnx`:
            # walks cleanly past the pier on dry sand instead of oscillating with `_initial_look`!
            if (
                pier_bypass_since is not None
                and self.pier_segmenter is not None
                and self.pier_segmenter.ready
                and self.patrol_dir in ("ccw", "cw")
            ):
                c_res = self.pier_segmenter.segment(frame)
                self._guard()
                p_mask = c_res.pier_mask if c_res is not None else None
                blocking, p_obs = is_pier_blocking_oblique(p_mask)
                pier_clear_streak = 0 if blocking else (pier_clear_streak + 1)
                step = compute_pier_bypass_step(
                    p_obs,
                    self.patrol_dir,
                    elapsed_s=now - pier_bypass_since,
                    clear_streak=pier_clear_streak,
                    rejoin_yaw_deg=self.path_memory.detour_rejoin_yaw_deg(),
                )
                if step.yaw_deg != 0.0:
                    self._camera(round(step.yaw_deg * self._yaw_scale), in_patrol=True)
                else:
                    self._need_fresh_after = 0.0
                if not step.active:
                    self._walk()
                    pier_bypass_since = None
                    pier_clear_streak = 0
                    pier_ahead = False
                    cached_pier_mask = None
                    pier_bypass_cooldown_until = now + 2.5
                    self.path_memory.finish_detour(now, grace_s=3.0)
                    self.path_memory.mark_obstacle(
                        "pier",
                        commit_side="left" if self.patrol_dir == "ccw" else "right",
                        now=now,
                    )
                    steering = PatrolSteering()
                    progress.reset_samples()
                    self.rt.log("已从沙滩绕过木质码头，按路径记忆回正海岸朝向。", detail=True)
                    self.rt.sleep(0.08)
                    continue
                if step.walk_forward:
                    self._walk("forward")
                    self._sync_sprint(frame, want=True, mode="cruise")
                else:
                    self._walk()
                self.rt.sleep(0.05 if not step.walk_forward else 0.02)
                continue

            seg_mask = self._segment(frame)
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
                and (patrol_tick == 1 or patrol_tick % 2 == 0)
            ):
                c_res = self.pier_segmenter.segment(frame)
                self._guard()
                self.last_ocean_mask = c_res.ocean_mask if c_res is not None else None
                cached_pier_mask = c_res.pier_mask if c_res is not None else None
                pier_ahead, pier_obs = (
                    is_pier_blocking_oblique(cached_pier_mask)
                    if now >= pier_bypass_cooldown_until
                    else (False, None)
                )
                if pier_ahead:
                    self.pier_hits += 1
                    self.reef_orbiter.reset(now, apply_cooldown=False)
                    if self.patrol_dir is None and isinstance(pier_obs, PierDetected):
                        pier_cx = 0.5 * (pier_obs.pier_left_x + pier_obs.pier_right_x)
                        inferred = "ccw" if pier_cx >= 640.0 else "cw"
                        if self.heading.lock(inferred):
                            self.rt.log(f"根据木质码头方位锁定巡航方向：{self.heading.direction_label}。")
                    if self.patrol_dir in ("ccw", "cw"):
                        if isinstance(pier_obs, PierDetected) and pier_obs.near_feet_px >= 12000:
                            # Already touching the pier railing in water -> back out first, then bypass!
                            progress.unstick_attempts = min(3, progress.unstick_attempts + 1)
                            self._pier_flank_unstick(frame, progress.unstick_attempts)
                            progress.reset_samples()
                        pier_bypass_since = now
                        pier_clear_streak = 0
                        self.path_memory.begin_detour()
                        self.rt.log("内置码头检测发现前方木质码头，启动沿干沙闭环绕行。", detail=True)
                        continue

            if seg_mask is not None:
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
                not self.path_memory.detour_grace_active(now)
                and self.heading.check_reversed(seg_mask, ocean_mask=self.last_ocean_mask, now=now)
            ):
                self.path_memory.mark_obstacle(
                    "reversal",
                    commit_side="left" if self.patrol_dir == "ccw" else "right",
                    now=now,
                    ahead_dist=0.5,
                )
                if self.patrol_dir in ("ccw", "cw") and self.path_memory.is_loop_trapped(now):
                    self._escape_obstacle_loop(now)
                else:
                    self._turnaround_to_loop_dir()
                progress.reset_samples()
                steering = PatrolSteering()
                continue

            # Proactive hard reef collision-avoidance backed by `CoastalPathMemory`:
            # commits consistently to the sand side, caps yaw so we never flip CW<->CCW, and escapes loops!
            if not pier_ahead and reef_boxes and self.initial_looks == 0:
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
                    else:
                        self._need_fresh_after = 0.0
                    self._walk(*avoid.walk_keys)
                    no_fwd_ticks = 0
                    if self.options.debug and now >= self.next_trace:
                        self.next_trace = now + 1.5
                        self.rt.log(
                            f"近距礁石避障：向{'左' if avoid.detour_side == 'left' else '右'}侧绕行"
                            f"（键={','.join(avoid.walk_keys)}，偏转 {avoid.yaw_deg:+.0f}°）。",
                            detail=True,
                        )
                    self.rt.sleep(0.03)
                    continue

            # Coastal reef perimeter orbiting ONLY on freshly detected reefs (never stale post-catch reefs!).
            if (
                not pier_ahead
                and not self.reef_orbiter.active
                and frame is self.reef_frame
                and self.reefs
                and self.patrol_dir in ("ccw", "cw")
            ):
                if self.reef_orbiter.maybe_start(self.reefs, seg_mask, self.patrol_dir, now):
                    self.rt.log("发现近岸礁石，环绕侧探检查隐蔽龙虾/海螯虾。", detail=True)
            if self.reef_orbiter.active:
                cmd = self.reef_orbiter.step(self.reefs, seg_mask, now)
                if cmd.yaw_deg != 0.0:
                    self._camera(round(cmd.yaw_deg * self._yaw_scale), in_patrol=True)
                else:
                    self._need_fresh_after = 0.0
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
                if seg_mask is not None
                else None
            )
            if plan is None:
                self._walk()
                no_fwd_ticks = 0
                self._initial_look(seg_mask)
                progress.reset_samples()
                steering = PatrolSteering()
                self.rt.sleep(0.18)
                continue

            if self.heading.lock(plan.patrol_dir):
                self.rt.log(f"已锁定贴沙边巡航方向：{self.heading.direction_label}。")
            self.initial_looks = 0
            self._scan_best_water = 0
            self._scan_best_step = 0

            bearing = plan.bearing_deg
            if reef_boxes and not plan.pier_wall_ahead:
                sand_pref = -1.0 if self.patrol_dir == "ccw" else 1.0
                bearing = max(
                    -58.0,
                    min(58.0, bearing + reef_apf_avoidance_deg(reef_boxes, feet_y=540.0, preferred_side=sand_pref)),
                )
            pivot = (not plan.forward_clear) or abs(bearing) > 52.0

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
                if no_fwd_ticks >= 8 and self.patrol_dir in ("ccw", "cw"):
                    sea_sign = 1 if self.patrol_dir == "ccw" else -1
                    self._camera(sea_sign * round(26.0 * self._yaw_scale), in_patrol=True)
                    if not plan.pier_wall_ahead and is_forward_ground_beach(seg_mask, ocean_mask=self.last_ocean_mask):
                        self.rt.log("原地转镜停滞，向海侧短步前移破局。", detail=True)
                        self._hold_guarded("forward", 0.85)
                    else:
                        self.rt.log("原地转镜停滞且前方为草地/障碍，仅向海侧转镜不前进。", detail=True)
                    no_fwd_ticks = 0
                    progress.reset_samples()
                    steering = PatrolSteering()
                    continue
            else:
                no_fwd_ticks = 0
                # Synchronized patrol WASD + camera yaw: use 45° diagonal (`W+A`/`W+D`) on sharp curves!
                patrol_keys = quantize_wasd_8way(bearing) if abs(bearing) >= 26.0 else ("forward",)
                if "backward" in patrol_keys:
                    patrol_keys = ("forward",)
                self._walk(*patrol_keys)
                self._sync_sprint(frame, want=True, mode="cruise")
                if plan.mode in ("sand_edge", "shoal_drift") and abs(bearing) <= 24.0:
                    self.path_memory.record_cruising_heading()
            yaw = steering.yaw(bearing, self._yaw_scale, pivot=pivot)
            if yaw:
                self._camera(yaw, in_patrol=True)
            else:
                self._need_fresh_after = 0.0
            if self.options.debug and now >= self.next_trace:
                self.next_trace = now + 2.0
                wall_tag = " [墙/码头避让]" if plan.pier_wall_ahead else ""
                self.rt.log(
                    f"贴沙巡航[{plan.mode}]{wall_tag} 偏角 {bearing:+.1f}°，转镜 {yaw:+d}，"
                    f"净转 {self.heading.patrol_yaw_deg:+.0f}°，浅滩={plan.on_shallows}，停步={pivot}。",
                    detail=True,
                )
            self.rt.sleep(0.05 if pivot else 0.008)

    def _ensure_tongs(self) -> bool:
        """Auto-equip beachcombing tongs via the Tab radial wheel (9 o'clock) before patrolling."""
        if not self.tongs_equip.tongs_action_ready:
            return True
        return ensure_tongs_equipped(self.rt, self.adapter, self.hud, self.tongs_equip)

    def run(self) -> bool:
        if not self.tongs.ready:
            self.rt.log("缺少黄色赶海钳提示模板，无法启动赶海。")
            return False
        self.rt.log(f"开始沿岸赶海，目标 {self.options.max_catches} 次。自动检查并切换赶海钳。")
        if debug_hud.is_active():
            debug_hud.set_stage(
                "patrolling",
                "海岸巡逻赶海中",
                f"目标 {self.options.max_catches} 次，策略 {self.options.target_mode}",
                mode="beachcombing",
                extra={"catches": 0, "max_catches": self.options.max_catches},
                force=True,
            )
        stop_status = "completed"
        stop_reason = ""
        try:
            while self.catches < self.options.max_catches:
                self._check_timeout()
                self.generation = self.adapter.generation
                try:
                    if not self._ensure_tongs():
                        stop_status = "interrupted"
                        stop_reason = "切换赶海钳失败"
                        return False
                    self._level()
                    self._patrol()
                except _Rescan:
                    self.adapter.release()
                    self.cooldown = 0.0
                    continue
            stop_status = "completed"
            stop_reason = f"达到目标捕获次数 ({self.catches}/{self.options.max_catches})"
            return True
        except TaskStopped:
            stop_status = "stopped"
            stop_reason = "手动停止"
            raise
        except _Abort as exc:
            stop_status = "interrupted"
            stop_reason = str(exc)
            self.rt.log(f"赶海停止，已确认 {self.catches} 次。{exc}")
            return False
        except Exception as exc:
            stop_status = "interrupted"
            stop_reason = type(exc).__name__
            raise
        finally:
            self.adapter.release()
            self._fast_grabber.close()
            if self._harvest_stats is not None:
                self._harvest_stats.finish(status=stop_status, stop_reason=stop_reason)
            if self.options.debug:
                fps = (self.chase_frames / self.chase_wall_s) if self.chase_wall_s > 0.1 else 0.0
                fg_total = self._fast_grabber.fast_hits + self._fast_grabber.ipc_fallbacks
                fg_pct = (100.0 * self._fast_grabber.fast_hits / fg_total) if fg_total else 0.0
                self.rt.log(
                    f"赶海统计，巡航 {self.heading.direction_label} 净转 {self.heading.patrol_yaw_deg:+.0f}°"
                    f"（约 {self.heading.estimated_laps:.2f} 圈，纠偏 {self.heading.reversals_corrected} 次），"
                    f"锁定 {self.acquired} 次，跟踪匹配 {self.matched} 帧，未匹配 {self.missed} 帧，"
                    f"快抓 {self._fast_grabber.fast_hits}/{fg_total}（{fg_pct:.0f}%），追捕实测 {fps:.1f} FPS，"
                    f"水平转镜 {self.yaw_moves} 次，俯仰 {self.pitch_moves} 次，礁石环绕 {self.reef_orbiter.orbits_started} 次，"
                    f"路径里程 {self.path_memory.total_distance:.1f}（破环 {self.path_memory.loop_escapes} 次），"
                    f"码头检测 {self.pier_hits} 次，卡点脱困 {self.unsticks} 次，直接夹取 {self.taps} 次，松开夹取 {self.releases} 次，确认收获 {self.catches} 次。",
                    after_stop=True,
                )


@agent_action("maapetit.beachcombing")
class BeachcombingAction(CustomAction):
    def run(self, context, argv) -> bool:
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)
        options = _Options.parse(params)
        detector = get_beach_detector(options.model_path, use_dml=options.use_dml)
        if detector is None:
            runtime.log("赶海目标检测模型不可用，请检查模型路径和文件。")
            return False
        segmenter = get_beach_segmenter(use_dml=options.use_dml)
        if segmenter is None:
            runtime.log("赶海地形分割模型（beach_seg.onnx）不可用，请检查模型文件。")
            return False
        crop_detector = get_beach_crop_detector(use_dml=options.use_dml) if options.model_path is None else None
        pier_segmenter = get_coastal_segmenter()
        network = NetworkReconnectGuard.from_context(context, params=params)
        return _BeachRun(
            runtime,
            detector,
            segmenter,
            options,
            network,
            crop_detector=crop_detector,
            pier_segmenter=pier_segmenter,
        ).run()
