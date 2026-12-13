"""A local, visually gated route for the desktop task view. Never feeds navigation."""
from __future__ import annotations

from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
import logging
import math
from pathlib import Path
import time

import cv2
import numpy as np

from maapetit.agent.beachcombing_ai import SEG_DEEP_OCEAN, SEG_SHALLOW_SHOAL
from maapetit.agent.file_io import write_json
from maapetit.agent.img_types import Frame


_LOG = logging.getLogger(__name__)
_SIZE = (320, 180)
_MAX_POINTS = 1200
_SAMPLE_S = 0.20


def _ground_moved(
    before: Frame, after: Frame, mask: Frame | None, right: float, forward: float, yaw: float,
) -> bool | None:
    """Test for ground flow along the intended step. None means insufficient evidence."""
    # Exclude HUD, the character, moving waves and the outer frame.
    roi = np.zeros_like(before)
    roi[45:150, 23:296] = 255
    roi[45:97, :100] = 0
    roi[:, 123:197] = 0
    if mask is not None:
        terrain = cv2.resize(mask, _SIZE, interpolation=cv2.INTER_NEAREST)
        roi[(terrain == SEG_DEEP_OCEAN) | (terrain == SEG_SHALLOW_SHOAL)] = 0
    if cv2.countNonZero(roi) < 500:
        return None
    # Pale, nearly uniform sand has much weaker corners than the rocks beside it.
    points = cv2.goodFeaturesToTrack(before, 96, 0.0005, 6, mask=roi)
    if points is None or len(points) < 6:
        return None
    new, status, error = cv2.calcOpticalFlowPyrLK(before, after, points, np.empty_like(points), winSize=(15, 15), maxLevel=2)
    if new is None or status is None or error is None:
        return None
    good = (status.ravel() == 1) & (error.ravel() < 24)
    p = points.reshape(-1, 2)[good]
    if len(p) < 6 or max(np.ptp(p, axis=0)) < 32:
        return None
    flow = new.reshape(-1, 2)[good] - p
    if float(np.median(np.linalg.norm(flow, axis=1))) < 0.65:
        return False
    # Small horizontal camera corrections can imitate a strafe. With W held
    # the vertical component still provides independent travel evidence.
    if abs(yaw) > 0.25:
        if abs(forward) < 0.4:
            return None
        right, forward = 0.0, math.copysign(1.0, forward)
    along = flow[:, 1] * forward - flow[:, 0] * right
    if float(np.mean(along > 0.75)) >= 0.56:
        return True
    return None


class CoastalRoute:
    """Accumulate key intervals, but accept travel only after checking fresh scenery."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.points: list[tuple[float, float, str, float]] = [(0.0, 0.0, "patrol", 0.0)]
        self.stalls: list[tuple[float, float, float]] = []
        self.state = "idle"
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coastal-route")
        self._pending: Future[None] | None = None
        self._last_write = -math.inf
        self._warned = False
        self._start: float | None = None
        self._last_tick: float | None = None
        self._sample_at = -math.inf
        self._elapsed = 0.0
        self._still_since: float | None = None
        self._before: Frame | None = None
        self._heading = 0.0
        self._phase = "patrol"
        self._dx = self._dy = self._pitch = 0.0
        self._x = self._y = 0.0

    def reset_view(self) -> None:
        """Do not connect unrelated observations across a pause or a reconnect."""
        self._before = self._last_tick = self._still_since = None
        self._dx = self._dy = self._pitch = 0.0
        self._sample_at = -math.inf

    def integrate(
        self, now: float, keys: Collection[str], heading: float, *, speed: float, pitch: int = 0,
    ) -> None:
        """Close a movement interval before a key change, camera turn or capture."""
        dt = 0.0 if self._last_tick is None else max(0.0, min(0.6, now - self._last_tick))
        self._last_tick = now
        self._pitch += abs(pitch)
        fwd = int("forward" in keys) - int("backward" in keys)
        side = int("right" in keys) - int("left" in keys)
        if not (fwd or side):
            return
        angle = math.radians(heading) + math.atan2(side, fwd)
        self._dx += math.sin(angle) * speed * dt
        self._dy += math.cos(angle) * speed * dt

    def observe(self, now: float, frame: Frame, mask: Frame | None, heading: float, phase: str) -> None:
        if now - self._sample_at < _SAMPLE_S:
            return
        if self._start is None:
            self._start = now
        elapsed = round(now - self._start, 2)
        self._elapsed = elapsed
        gray = cv2.cvtColor(cv2.resize(frame, _SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        distance = math.hypot(self._dx, self._dy)
        yaw = heading - self._heading
        state = "idle"
        if self._before is not None and distance >= 0.025:
            moved = None
            if abs(yaw) <= 6.0 and self._pitch < 10 and now - self._sample_at <= 0.8:
                bearing = math.atan2(self._dx, self._dy) - math.radians(self._heading)
                try:
                    moved = _ground_moved(self._before, gray, mask, math.sin(bearing), math.cos(bearing), yaw)
                except cv2.error:
                    moved = None
            if moved:
                self._x += self._dx
                self._y += self._dy
                if len(self.points) >= _MAX_POINTS:
                    # Keep the start and overall shape even in long sessions.
                    # Keep all recent points at full resolution for the 60-second view.
                    self.points = self.points[:-300:2] + self.points[-300:]
                self.points.append((round(self._x, 3), round(self._y, 3), phase, elapsed))
                state = "moving"
            elif moved is False:
                if self._still_since is None:
                    self._still_since = self._sample_at
                state = "stalled" if now - self._still_since >= 0.8 else "checking"
                if state == "stalled" and self.state != "stalled":
                    self.stalls.append((round(self._x, 3), round(self._y, 3), elapsed))
                    self.stalls = self.stalls[-64:]
            else:
                state = "uncertain"
        if state not in ("checking", "stalled"):
            self._still_since = None
        self._sample_at, self._before, self._heading = now, gray, heading
        self._phase, self.state = phase, state
        self._dx = self._dy = self._pitch = 0.0
        if now - self._last_write >= 0.4 and (self._pending is None or self._pending.done()):
            self._publish(running=True)
            self._last_write = now

    def _publish(self, *, running: bool) -> None:
        snapshot: dict[str, object] = {
            "running": running, "updated": round(time.time() * 1000), "elapsed": self._elapsed,
            "heading": round(self._heading % 360.0, 1), "phase": self._phase, "state": self.state,
            "points": list(self.points), "stalls": list(self.stalls),
        }
        self._pending = self._writer.submit(self._save, snapshot)

    def _save(self, snapshot: dict[str, object]) -> None:
        try:
            write_json(self.path, snapshot)
        except OSError:
            if not self._warned:
                self._warned = True
                _LOG.warning("赶海轨迹缓存不可写。", exc_info=True)

    def finish(self) -> None:
        # The caller has already released input. FIFO guarantees the final snapshot wins.
        self._publish(running=False)
        self._writer.shutdown()
