"""Top-down coastal patrol with short stationary surveys of the tidal flats."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from maapetit.agent.beachcombing_ai import SEG_DEEP_OCEAN, SEG_OTHER, SEG_SHALLOW_SHOAL, BeachDetection
from maapetit.agent.img_types import Frame


@dataclass
class SurveyClock:
    """Charge only intervals of forward travel with visible ground motion."""

    elapsed: float = 0.0
    since: float | None = None

    def observe(self, now: float, motion: float) -> None:
        if self.since is not None and motion >= 2.0:
            self.elapsed += max(0.0, min(0.45, now - self.since))
        self.since = None

    @property
    def due(self) -> bool:
        return self.elapsed >= 5.0


def survey_yaw(side: str, hint: BeachDetection | None) -> float:
    if hint is None:
        # The fishing contour runs on the OUTER edge of the flats.
        return -90.0 if side == "right" else 90.0
    x, y = hint.center
    return max(-105.0, min(105.0, math.degrees(math.atan2(x - 640, 420 - y))))


def scan_candidate(
    target: BeachDetection, previous: list[BeachDetection], *, min_confidence: float = 0.60,
) -> bool:
    """Edge hits and faint detections need a consistent second view after settling."""
    x, y = target.center
    if target.confidence >= min_confidence and 85 <= x <= 1195:
        return True
    return any(
        other.class_id == target.class_id and math.dist(other.center, (x, y)) <= 120.0
        for other in previous
    )


def clear_of_pier(target: BeachDetection, pier: Frame | None, *, level: bool) -> bool:
    """Reject a target on the deck or separated from the player by the pier."""
    if pier is None or not pier.size:
        return True
    h, w = pier.shape[:2]
    # Check a corridor from the player to the target, including its footprint.
    lane = np.zeros((h, w), np.uint8)
    x, y = target.center
    cv2.line(lane, (w // 2, round((540 if level else 420) * h / 720)),
             (round(x * w / 1280), round(y * h / 720)), (1,), max(1, round(44 * w / 1280)))
    return not np.any((pier > 0) & (lane > 0))


def level_water_ahead(frame: Frame, ocean: Frame, pier: Frame | None, ground: Frame | None) -> bool:
    """Require a broad, central patch of open sea below the sky, not just a blue horizon."""
    if ground is None or not ground.size or not ocean.size:
        return False
    if pier is not None and np.any(pier[42:500, 480:800]):
        return False
    # A level view can label distant reflections as sand. Only reject inland
    # vegetation here. Confirm the actual walking surface after pitching down.
    ground_full = cv2.resize(ground, (1280, 720), interpolation=cv2.INTER_NEAREST)
    # Across very wide grassy flats the deep-water strip can sit entirely above
    # the usual mid-distance band. Exclude the top-right HUD and bright sky.
    far = np.s_[42:148, 290:760]
    if (
        np.mean(ocean[far] > 0) >= 0.30
        and np.mean(ground_full[115:172, 420:760] == SEG_SHALLOW_SHOAL) >= 0.65
        and np.mean(ground_full[165:278, 420:830] == SEG_SHALLOW_SHOAL) >= 0.55
    ):
        hsv = cv2.cvtColor(frame[far], cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, np.array([97, 128, 52], np.uint8), np.array([121, 255, 227], np.uint8))
        sea = (blue > 0) & (ocean[far] > 0)
        if all(np.mean(part) >= 0.24 for part in np.array_split(sea, 3, axis=1)):
            return True
    band = np.s_[190:380, 380:900]
    water = ocean[band] > 0
    if np.mean(water) < 0.10:
        return False
    hsv = cv2.cvtColor(frame[band], cv2.COLOR_BGR2HSV)
    sky = cv2.inRange(hsv, np.array([92, 0, 210], np.uint8), np.array([122, 115, 255], np.uint8))
    water &= sky == 0
    ground_band = ground_full[band]
    if not water.any() or np.mean(ground_band[water] == SEG_OTHER) >= 0.25:
        return False
    water &= ground_band != SEG_OTHER
    # A blue rock or UI speck cannot bridge enough of the center of the view.
    return float(np.mean(water[:, 110:410])) >= 0.08 and np.count_nonzero(water.sum(axis=0) >= 12) >= 180


def shoal_lane_clear(ground: Frame | None) -> bool:
    """Test the two strips beside the avatar and the lane immediately ahead from above."""
    if ground is None or not ground.size:
        return False
    if ground.shape != (192, 320):
        ground = cv2.resize(ground, (320, 192), interpolation=cv2.INTER_NEAREST)
    if np.mean(ground[54:102, 135:185] == SEG_DEEP_OCEAN) >= 0.05:
        return False
    return all(float(np.mean(ground[58:106, x:x + 24] == SEG_SHALLOW_SHOAL)) >= 0.50 for x in (113, 183))
