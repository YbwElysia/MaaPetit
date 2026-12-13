"""Exercise real ground optical flow without a game, account or window."""
import json

import numpy as np
import pytest

from maapetit.agent.beachcombing.route import CoastalRoute
from maapetit.agent.beachcombing_ai import SEG_BEACH_SAND, SEG_DEEP_OCEAN


@pytest.fixture
def scenery():
    texture = np.random.default_rng(51).integers(0, 210, (180, 320), dtype=np.uint8)
    return np.repeat(texture[..., None], 3, axis=2)


def test_wall_holds_position_despite_player_and_wave_animation_then_resumes(tmp_path, scenery):
    trace = CoastalRoute(tmp_path / "route.json")
    mask = np.full((180, 320), SEG_BEACH_SAND, np.uint8)
    mask[:, :128] = SEG_DEEP_OCEAN
    for tick in range(8):
        frame = scenery.copy()
        frame[:, :182] = np.roll(frame[:, :182], tick * 4, axis=0)
        trace.integrate(tick / 4, ["forward"], 0, speed=1)
        trace.observe(tick / 4, frame, mask, 0, "patrol")
    assert trace.state == "stalled" and len(trace.points) == len(trace.stalls) == 1
    trace.integrate(2, ["forward"], 0, speed=1)
    trace.observe(2, np.roll(scenery, 4, axis=0), mask, 0, "chase")
    assert trace.points[-1] == (0, 0.25, "chase", 2)
    trace.finish()
    doc = json.loads(trace.path.read_text(encoding="utf-8"))
    assert doc["running"] is False and doc["state"] == "moving"
    assert doc["points"][0][:2] == doc["stalls"][0][:2] == [0, 0]
    assert doc["points"][-1][2] == "chase"


def test_camera_and_pause_do_not_draw_travel_and_turn_changes_world_direction(tmp_path, scenery):
    trace = CoastalRoute(tmp_path / "route.json")
    for now, heading, keys, pitch in [
        (0, 0, [], 0), (0.25, 45, [], 0), (0.5, 90, ["forward"], 0), (0.75, 90, ["forward"], 60),
    ]:
        trace.integrate(now, keys, heading, speed=1, pitch=pitch)
        trace.observe(now, np.roll(scenery, int(now * 16), axis=0), None, heading, "patrol")
    assert len(trace.points) == 1
    trace.integrate(1, ["forward"], 90, speed=1)
    trace.observe(1, np.roll(scenery, 16, axis=0), None, 90, "detour")
    assert trace.points[-1] == (0.25, 0, "detour", 1)
    trace.reset_view()
    trace.integrate(31, ["forward"], 90, speed=1)
    trace.observe(31, scenery, None, 90, "patrol")
    assert len(trace.points) == 2
    trace.finish()


def test_short_strafe_between_captures_is_counted_only_with_ground_support(tmp_path, scenery):
    trace = CoastalRoute(tmp_path / "route.json")
    trace.integrate(0, [], 0, speed=1)
    trace.observe(0, scenery, None, 0, "patrol")
    trace.integrate(0.12, ["right"], 0, speed=0.5)
    trace.integrate(0.25, [], 0, speed=1)
    trace.observe(0.25, np.roll(scenery, -4, axis=1), None, 0, "chase")
    assert trace.points[-1] == (0.06, 0, "chase", 0.25)
    trace.integrate(0.5, ["forward"], 0, speed=1)
    trace.observe(0.5, scenery, np.full((192, 320), SEG_DEEP_OCEAN, np.uint8), 0, "chase")
    assert trace.state == "uncertain" and len(trace.points) == 2
    trace.finish()
