"""Offline beachcombing state machine regressions. No controller or live game is opened."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from maapetit.agent.action import beachcombing as beach
from maapetit.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
    BeachDetection,
    BeachSegResult,
)
from maapetit.agent.daily.exploration import DialogueHit
from maapetit.agent.daily.runtime import OCRHit, RESOURCE
from maapetit.agent.food_vision import FoodStatus
from maapetit.agent.game_keys import GameKeys
from maapetit.agent.network_recovery import NetworkOk, NetworkRecovered, NetworkStopped
from maapetit.agent.task_control import TaskStopped


def target(kind, x=640, y=360):
    return BeachDetection(kind, 0.93, (x - 25, y - 20, x + 25, y + 20))


def _sand_left_seg() -> BeachSegResult:
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    m[:36, :] = SEG_OTHER
    m[36:, :148] = SEG_BEACH_SAND
    return BeachSegResult(mask=m, sand_px=int(np.count_nonzero(m == SEG_BEACH_SAND)),
                          shoal_px=int(np.count_nonzero(m == SEG_SHALLOW_SHOAL)), deep_px=0)


class _Input:
    def __init__(self):
        self.bindings = GameKeys()
        self.generation = 0
        self.held = set()
        self.buttons = set()
        self.events = []

    def check(self):
        pass

    def foreground(self):
        return True

    def release_key(self, code):
        self.held.remove(code)
        self.events.append(("up", code))

    def _down(self, binding):
        held = self.buttons if binding.kind == "mouse" else self.held
        assert binding.code not in held
        held.add(binding.code)
        self.events.append(("down", binding.code))

    def _up(self, binding):
        held = self.buttons if binding.kind == "mouse" else self.held
        held.remove(binding.code)
        self.events.append(("up", binding.code))

    def release(self):
        for code in self.held | self.buttons:
            self.events.append(("cleanup", code))
        self.buttons.clear()
        self.held.clear()


@pytest.fixture
def blank():
    return np.full((720, 1280, 3), (110, 90, 75), dtype=np.uint8)


def _with_tool_icon(blank, filename="tongs_catch_icon.png", *, x=620, y=280):
    template = RESOURCE / "image" / "exploration" / filename
    rgba = cv2.imdecode(np.fromfile(str(template), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    h, w = rgba.shape[:2]
    frame = blank.copy()
    region = frame[y:y + h, x:x + w]
    alpha = rgba[:, :, 3:4] / 255
    region[:] = rgba[:, :, :3] * alpha + region * (1 - alpha)
    return frame


@pytest.fixture
def yellow(blank):
    return _with_tool_icon(blank)


@pytest.fixture
def camera(monkeypatch):
    move = Mock(return_value=True)
    monkeypatch.setattr(beach, "relative_camera", move)
    return move


@pytest.fixture
def run(monkeypatch, blank, camera):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(beach, "task_time", SimpleNamespace(monotonic=lambda: clock.now))
    rt = Mock(stopped=False, capture_vertical_scale=1.0)
    rt._foreground_input.return_value = _Input()
    rt.sleep.side_effect = lambda seconds: setattr(clock, "now", clock.now + seconds)
    rt.capture.return_value = blank
    rt.ocr.return_value = []
    rt.find_text.return_value = None
    rt.press_key.return_value = True
    network = Mock()
    network.check_and_recover.return_value = NetworkOk(blank)
    detector = Mock()
    detector.detect.return_value = []
    detector.detect_crop.return_value = []
    segmenter = Mock()
    segmenter.segment.return_value = _sand_left_seg()
    food, dialogue = Mock(), Mock()
    food.inspect.return_value = FoodStatus(True, False, True)
    dialogue.detect.return_value = None
    monkeypatch.setattr(beach, "FoodVision", Mock(return_value=food))
    monkeypatch.setattr(beach, "DialogueDetector", Mock(return_value=dialogue))
    monkeypatch.setattr(beach, "FishingVision", Mock())
    session = beach._BeachRun(
        rt, detector, segmenter, beach._Options(max_catches=1, record_harvest=False, contour_patrol=False), network,
    )
    session._blocked = Mock(return_value=False)
    return session


def assert_single_release(run):
    assert [event for event in run.adapter.events if event[1] == 0] == [("down", 0), ("up", 0)]
    assert run.releases == 1 and run.taps == 0
    assert not run.adapter.held and not run.adapter.buttons
    assert not any(code == run.adapter.bindings.get("slow_walk").code for _, code in run.adapter.events)
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("kind", [5, 6, 7, 8, 9, 10])
def test_first_lobster_sighting_brakes_and_holds_before_status_or_prompt(run, blank, kind):
    run._walk("forward", "left")
    run.detector.detect.return_value = [target(kind, x=631, y=205)]
    run.detector.detect_crop.return_value = run.detector.detect.return_value
    run._prompt = Mock(side_effect=AssertionError("prompt scan preceded brake"))

    def check_brake(frame):
        assert not run.adapter.held and run.adapter.buttons == {0}
        assert run.adapter.events[-3:] == [("up", ord("W")), ("up", ord("A")), ("down", 0)]
        raise TaskStopped("checked")

    run._status = check_brake
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    with pytest.raises(TaskStopped, match="checked"):
        run.run()
    assert not run.adapter.held and not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_first_clawed_sighting_interrupts_crab_crop_and_holds_before_prompt(run, blank, yellow):
    crab = target(1, y=180)
    clawed = target(7, x=633, y=210)
    run.detector.detect_crop.return_value = [clawed]
    run.detector.detect.return_value = [crab, clawed]

    def check_hold(frame, *, fast):
        assert not fast and not run.adapter.held and run._held("primary_action")
        return frame is yellow

    run._prompt = check_hold
    run.rt.capture.side_effect = [blank, yellow]
    assert run._approach(crab, blank, prompt=False) is yellow
    assert run.detector.detect.call_count == 1
    # Same-frame validation before preemption, then the normal tracking crop.
    assert run.detector.detect_crop.call_count == 2
    assert run._last_approach_target.class_id == 7
    assert_single_release(run)


@pytest.mark.parametrize("local", [[], [target(1, 505, 176)], [target(7, 595, 176)]])
def test_unverified_distant_side_lobster_cannot_hijack_a_crab(run, blank, local):
    crab = target(1, 789, 176)
    candidate = target(7, 505, 176)
    run.detector.detect_crop.return_value = local
    run.detector.detect.return_value = [crab, candidate]
    assert run._detect(blank) == [crab]
    run.rt.capture.side_effect = [blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(crab, blank)
    assert run._last_approach_target == crab
    assert ("down", 0) not in run.adapter.events


def test_scattered_side_hits_across_a_sweep_do_not_establish_a_permanent_lock(run, blank):
    run.options = replace(run.options, debug=True)
    candidate = target(7, 505, 176)
    run.detector.detect.side_effect = [[]] * 9 + [[candidate]] * 2 + [[]] * 28 + [TaskStopped("stuck")]
    assert run._approach(candidate, blank) is None
    assert run.missed == 37
    assert not any("已多帧确认" in args.args[0] for args in run.rt.log.call_args_list)


def test_distant_side_lobster_requires_sustained_evidence_then_can_search(run, blank, yellow):
    run.options = replace(run.options, debug=True)
    candidate = target(7, 546, 176)
    run.detector.detect.side_effect = [[candidate]] * 10 + [[]] * 33 + [[target(8, 546, 216)]] * 2
    run.rt.capture.side_effect = [blank] * 43 + [yellow] * 2
    sleep = run.rt.sleep.side_effect
    run.rt.sleep.side_effect = lambda seconds: sleep(max(seconds, 0.06))
    confirmed = []

    def log(message, **kwargs):
        if "已多帧确认" in message:
            confirmed.append(run.rt.capture.call_count)

    run.rt.log.side_effect = log
    assert run._approach(candidate, blank) is yellow
    assert len(confirmed) == 1 and 6 <= confirmed[0] <= 10
    assert ("down", ord("D")) in run.adapter.events
    assert_single_release(run)


def test_crop_loss_brakes_before_full_detector_and_keeps_tongs_down(run, blank, yellow):
    run.detector.detect_crop.side_effect = [[target(7)], []] + [[target(8)]] * 3

    def check_brake(frame, **kwargs):
        assert not run.adapter.held and run._held("primary_action")
        assert ("down", ord("W")) in run.adapter.events
        return [target(9 if run.rt.capture.call_count == 2 else 8)]

    run.detector.detect.side_effect = check_brake
    run.rt.capture.side_effect = [blank, blank] + [yellow] * 3
    assert run._approach(target(7), blank) is yellow
    assert_single_release(run)


def test_clawed_lobster_waits_for_lowered_claws_then_walks_and_releases_on_prompt(run, blank, yellow, camera):
    run.rt.capture.side_effect = [blank] * 5 + [yellow]
    run.detector.detect.side_effect = [
        [target(9, x=720, y=320)],
        [target(8, x=680, y=360)],
        [target(8, x=668, y=376)],
        [target(8, x=658, y=380)],
        [target(8, x=650, y=385)],
        [target(7, x=650, y=390)],
    ]
    assert run._approach(target(9, x=760, y=300), blank) is yellow
    assert_single_release(run)
    assert ("down", ord("W")) in run.adapter.events
    assert any(c.args[2] > 0 for c in camera.call_args_list)


def test_lost_clawed_lobster_cleans_up_hold_without_counting_a_clamp(run, blank):
    run.rt.capture.return_value = blank
    run.detector.detect.return_value = []
    run._confirm = Mock()
    run._pursue(target(9, x=1245, y=386), blank)
    assert run.adapter.events == [("down", 0), ("cleanup", 0)]
    assert not run.adapter.buttons and run.releases == 0
    run.rt.press_key.assert_not_called()
    run._confirm.assert_not_called()


@pytest.mark.parametrize("kind,x,y,sign", [(1, 600, 170, -1), (2, 960, 400, 1), (9, 800, 360, 1)])
def test_every_capture_5_to_12_gets_a_new_angle_and_no_blind_tap(run, blank, yellow, camera, kind, x, y, sign):
    views = []

    def capture():
        views.append(sum(c.args[1] for c in camera.call_args_list))
        if len(views) >= 5:
            if kind in (1, 2):
                assert run._held("forward")
            else:
                assert not run.adapter.held
            return yellow  # A prompt without the tracked animal must not trigger a tap during the sweep.
        return blank

    run.rt.capture.side_effect = capture
    assert run._approach(target(kind, x=x, y=y), blank, prompt=False) is None
    assert len(views) == (28 if kind == 9 else 12)
    assert all(a != b for a, b in zip(views[3:11], views[4:12]))
    assert (views[4] - views[3]) * sign > 0
    assert (views[9] - views[0]) * sign < 0
    assert views[11] == views[0]
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("kind", [0, 1, 2])
@pytest.mark.parametrize("in_shoal", [False, True])
def test_fleeing_seafood_runs_from_first_frame_through_loss_and_return_to_patrol(
    run, blank, yellow, kind, in_shoal, monkeypatch,
):
    monkeypatch.setattr(beach, "_safe_is_sprinting", lambda *a, **kw: False)
    run.detector.detect.return_value = []
    if not in_shoal:
        dry = _sand_left_seg().mask.copy()
        dry[36:, :195] = SEG_BEACH_SAND
        run.segmenter.segment.return_value = SimpleNamespace(mask=dry)

    def capture():
        assert run._held("forward")
        assert run.adapter.events.count(("down", 160)) == 1
        return yellow if run.rt.capture.call_count >= 3 else blank

    run.rt.capture.side_effect = capture
    run._pursue(target(kind, x=630, y=280), blank, prompt=False, resume_patrol=True)
    assert run.missed == 12 and run.sand_return.returning == in_shoal
    assert run._held("forward") == (not in_shoal)
    releases = [e for e, key in run.adapter.events if e in ("up", "cleanup") and key == ord("W")]
    assert releases == (["cleanup"] if in_shoal else [])
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("x,sign", [(31, -1), (1189, 1)])
def test_patrol_turns_on_first_box_before_status_path_and_sprint(run, blank, camera, x, sign):
    order = []
    run.detector.detect.return_value = [target(1, x, 183)]
    run.rt.capture.side_effect = [blank, TaskStopped("done")]
    camera.side_effect = lambda *a, **kw: order.append("camera") or True
    run._status = Mock(side_effect=lambda frame: order.append("status"))
    run.segmenter.segment.side_effect = lambda frame: order.append("terrain") or _sand_left_seg()
    run._sync_sprint = Mock(side_effect=lambda *a, **kw: order.append("sprint"))
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert order == ["camera", "status", "terrain", "sprint"]
    assert 208 < camera.call_args.args[1] * sign <= 336
    assert not run.adapter.held


def test_camera_follows_live_box_across_center_even_when_velocity_and_reef_disagree(run, blank, camera, monkeypatch):
    state = beach._ChaseState(target(1, 740, 195))
    run.reefs = [target(14, 690, 380)]
    monkeypatch.setattr(beach, "reef_apf_avoidance_deg", lambda *a, **kw: -28.0)
    monkeypatch.setattr(beach, "path_hits_deep_ocean", lambda *a, **kw: False)
    for x in (740, 540, 643):
        state.current = target(1, x, 195)
        state.kf.reset(1280 - x, 195)
        state.kf.state[2] = -500 if x > 640 else 500
        plan = run._plan_chase(state, prompt=False)
        assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
        assert run._held("forward")
    yaws = [c.args[1] for c in camera.call_args_list]
    assert len(yaws) == 2 and yaws[0] == -yaws[1] and yaws[0] > 0
    assert run._held("left")  # A reef affects footwork only.


@pytest.mark.parametrize("x,sign", [(595, -1), (640, 1), (677, 1)])
def test_overshot_crab_turns_and_runs_back_even_on_the_centerline(run, blank, camera, x, sign):
    state = beach._ChaseState(target(1, x, 689))
    run._walk("forward")
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert camera.call_args.args[1] * sign > 0
    assert state.turning_back and not run._held("forward")
    assert run._held("backward") or run._held("left" if sign < 0 else "right")
    run._search_missing_target(
        blank, state, plan, [], prompt=False, searching=False, near_body=True, level_y=689,
    )
    assert camera.call_args.args[1] * sign > 0
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert not run._held("forward")
    state.current, state.misses = target(1, 640, 200), 0
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert not state.turning_back and run._held("forward")


@pytest.mark.parametrize("obstacle", ["pier", "reef", "deep"])
def test_rear_chase_stops_at_a_blocked_reverse_lane(run, blank, obstacle):
    state = beach._ChaseState(target(1, 640, 655))
    run._walk("forward")
    if obstacle == "reef":
        run.reefs = [target(14, 645, 615)]
    elif obstacle == "pier":
        mask = np.zeros((192, 320), np.uint8)
        mask[160] = 255
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=None, pier_mask=mask)
    else:
        run.segmenter.segment.return_value.mask[161] = SEG_DEEP_OCEAN
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "abort"
    assert not run.adapter.held and run.taps == 0


@pytest.mark.parametrize("late", [False, True])
def test_blocked_return_only_watches_a_short_fresh_cue_without_moving(run, blank, yellow, late):
    run._search_lane_clear = Mock(return_value=False)
    run.detector.detect.return_value = [target(1, 661, 630)]
    run.rt.capture.side_effect = [blank] + [blank] * (20 if late else 7) + [yellow]
    outcome = run._approach(target(1, 661, 390), blank, prompt=False)
    assert outcome is (None if late else yellow)
    assert run.taps == int(not late)
    assert not run.adapter.held and ("down", ord("S")) not in run.adapter.events


def test_crab_after_turn_rechecks_stale_deep_water_but_keeps_real_ocean_veto(run, blank):
    crab = target(1, 678, 185)
    previous = target(1, 1109, 183)
    run.detector.detect.return_value = [crab]
    run.pier_segmenter = Mock(ready=True)
    for ocean in (0, 255):
        run.last_ocean_mask = np.full((720, 1280), 255, np.uint8)
        mask = np.full((720, 1280), ocean, np.uint8)
        run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=mask, pier_mask=None)
        run.last_seg_mask = np.full((192, 320), SEG_DEEP_OCEAN, dtype=np.uint8)
        run.segmenter.segment.return_value = SimpleNamespace(
            mask=np.full((192, 320), SEG_DEEP_OCEAN if ocean else SEG_SHALLOW_SHOAL, dtype=np.uint8),
        )
        found = run._detect(blank, locked=previous, confidence=0.18, expected_shift=(-430.0, 0.0))
        assert found == ([] if ocean else [crab])


def test_isolated_crab_label_change_only_matches_near_projected_box():
    before = target(2, 1189, 182)
    observed = target(1, 681, 176)
    assert beach.match_crab_after_turn(before, [observed], (-620, 0)) is observed
    for detections in ([observed, target(1, 790, 170)], [target(1, 682, 400)], [target(0, 682, 176)]):
        assert beach.match_crab_after_turn(before, detections, (-620, 0)) is None
    assert beach.match_crab_after_turn(before, [observed], (0, 0)) is None


@pytest.mark.parametrize("kind,misses", [(0, 1), (1, 6), (2, 3), (3, 4)])
def test_locked_prompt_stops_and_taps_before_detection_despite_occlusion(run, blank, yellow, kind, misses):
    run.detector.detect.side_effect = [[target(kind, 630, 169)]] + [[]] * misses
    run.rt.capture.side_effect = [blank] * (1 + misses) + [yellow]
    run.rt.press_key.side_effect = lambda *a, **kw: not run.adapter.held
    assert run._approach(target(kind, 635, 137), blank, prompt=False) is yellow
    assert run.matched == 1 and run.missed == misses and run.taps == 1
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


def test_stale_confirmed_chase_cannot_use_a_new_unrelated_icon(run, blank, yellow):
    crab = target(1, 635, 180)
    run.detector.detect.side_effect = [[crab]] + [[]] * 12

    def capture():
        if run.rt.capture.call_count == 2:
            run.rt.sleep(2.0)
            return yellow
        return blank

    run.rt.capture.side_effect = capture
    assert run._approach(crab, blank, prompt=False) is None
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("blocked", [False, True])
def test_cue_during_slow_inference_has_priority_but_cannot_bypass_overlay(run, blank, yellow, blocked):
    from threading import Event

    release = Event()
    crab = target(1, 650, 455)

    def slow_detector(*args, **kwargs):
        assert release.wait(2)
        return [crab]

    def capture():
        if run.rt.capture.call_count == 1:
            return blank
        release.set()
        return yellow

    run._blocked.side_effect = lambda frame: blocked and frame is yellow
    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = slow_detector
    assert run._approach(crab, blank, prompt=False) is (None if blocked else yellow)
    assert run.matched == run.missed == 0
    assert run.taps == int(not blocked) and not run.adapter.held


def test_crab_patch_updates_only_one_frame_before_full_detection(run, blank, camera):
    patch = np.random.default_rng(12).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    def scene(*centers):
        f = blank.copy()
        for x in centers:
            f[170:210, x - 25:x + 25] = patch
        return f

    first, second, third = scene(740), scene(550), scene(680)
    run.rt.capture.side_effect = [second, third, TaskStopped("done")]
    run.detector.detect.return_value = [target(1, 680, 190)]
    with pytest.raises(TaskStopped, match="done"):
        run._pursue(target(1, 740, 190), first, prompt=False)
    assert run.detector.detect.call_count == 1 and run.detector.detect.call_args.args[0] is third
    assert [np.sign(c.args[1]) for c in camera.call_args_list] == [1, -1, 1]
    assert run.taps == run.missed == 0
    assert beach.track_crab_patch(first, scene(550, 690), target(1, 740, 190), (-120, 0)) is None
    assert beach.track_crab_patch(first, blank, target(1, 740, 190), (-120, 0)) is None


def test_patch_alone_never_authorizes_clamp_on_yellow(run, blank, yellow, monkeypatch):
    monkeypatch.setattr(beach, "track_crab_patch", Mock(return_value=target(1, 660, 200)))
    run.rt.capture.side_effect = [yellow, TaskStopped("done")]
    run.detector.detect.return_value = []
    with pytest.raises(TaskStopped, match="done"):
        run._pursue(target(1, 740, 190), blank, prompt=False)
    assert run.detector.detect.call_count == 1 and run.missed == 1 and run.taps == 0


@pytest.mark.parametrize("obstacle", ["deep", "pier"])
def test_running_search_does_not_keep_going_into_a_blocked_lane(run, blank, obstacle):
    seg = _sand_left_seg().mask.copy()
    if obstacle == "deep":
        seg[80:160] = SEG_DEEP_OCEAN
    else:
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(
            ocean_mask=None, pier_mask=np.full((720, 1280), 255, dtype=np.uint8),
        )
    run.segmenter.segment.side_effect = [_sand_left_seg()] + [SimpleNamespace(mask=seg)] * 15
    run._pursue(target(1, y=220), blank, prompt=False, resume_patrol=True)
    assert run.missed < 12 and not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("found_on", [5, 8, 12])
def test_view_search_stops_on_relock(run, blank, yellow, camera, found_on):
    shell = target(3, x=620, y=380)
    run.detector.detect.side_effect = [[]] * (found_on - 1) + [[shell]]
    run.rt.capture.side_effect = [blank] * (found_on - 1) + [yellow]
    assert run._approach(shell, blank, prompt=False) is yellow
    assert run.matched == 1 and run.missed == found_on - 1
    assert run.rt.capture.call_count == found_on
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


@pytest.mark.parametrize("safe,warning", [(5, 6), (7, 9), (8, 9)])
def test_lobsters_hold_tongs_and_stop_even_for_a_distant_warning(run, blank, yellow, monkeypatch, safe, warning):
    run._walk("forward", "right")
    monkeypatch.setattr(beach, "_safe_is_sprinting", lambda frame, **kw: frame is blank)
    moving = {ord("W")}
    keys = []

    def capture():
        assert run._held("primary_action")
        keys.append(set(run.adapter.held))
        return yellow if len(keys) in (2, 3, 8 if warning == 9 else 6) else blank

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [
        [target(safe, y=130)],
        [target(warning, y=135)], [target(warning, y=140)],
        *([[target(safe, y=145)]] * 2 if warning == 9 else []),
        [target(safe, y=155)], [target(safe, y=190)], [target(safe, y=225)],
    ]
    assert run._approach(target(safe, y=130), blank) is yellow
    assert keys == [set(), moving] + [set()] * (5 if warning == 9 else 3) + [moving]
    assert run.adapter.events[2:8] == [
        ("up", ord("W")), ("up", ord("D")),
        ("down", beach.VK_LSHIFT), ("up", beach.VK_LSHIFT),
        ("down", 0), ("down", ord("W")),
    ]
    assert_single_release(run)


@pytest.mark.parametrize("warning,safe", [(6, 5), (9, 8)])
def test_lobster_warning_stops_until_safe_pose_even_with_yellow_button(run, yellow, warning, safe):
    run._walk("forward", "right")
    run.rt.capture.return_value = yellow
    required = 3 if warning == 9 else 1
    run.detector.detect.side_effect = [[target(warning)]] + [[target(safe)]] * required
    assert run._approach(target(warning), yellow) is yellow
    assert run.rt.capture.call_count == 1 + required
    assert run.adapter.events[2:4] == [("up", ord("W")), ("up", ord("D"))]
    assert_single_release(run)


@pytest.mark.parametrize("kind", range(4))
def test_direct_prompt_uses_one_click_and_unconfirmed_reward_does_not_count(run, yellow, kind):
    run._pursue(target(kind), yellow)
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)
    assert not run.adapter.events
    assert run.catches == 0 and beach.task_time.monotonic() >= beach._CONFIRM_TIMEOUT


@pytest.mark.parametrize("kind", [0, 5, 7])
def test_close_box_without_button_cannot_trigger_a_click(run, blank, kind):
    run._confirm = Mock()
    run._pursue(target(kind, y=460), blank)
    run.rt.press_key.assert_not_called()
    run._confirm.assert_not_called()
    expected_misses = 28 if kind in (5, 7) else beach._MAX_MISSES
    assert run.missed == expected_misses


@pytest.mark.parametrize("warning", [6, 9])
def test_lobster_warning_never_releases_until_user_stops(run, yellow, warning):
    run.rt.capture.side_effect = [yellow, yellow, TaskStopped("stop")]
    run.detector.detect.return_value = [target(warning)]
    run._confirm = Mock()
    with pytest.raises(TaskStopped, match="stop"):
        run._pursue(target(warning), yellow)
    assert run.adapter.events == [("down", 0), ("cleanup", 0)]
    assert run.catches == 0 and not run.adapter.buttons
    run._confirm.assert_not_called()
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("warning,safe", [(6, 5), (9, 7)])
def test_patrol_holds_through_long_warning_before_moving(run, yellow, warning, safe):
    run._walk("forward")
    def status(frame):
        assert not run.adapter.held and run._held("primary_action")
    run._status = status
    sleep = run.rt.sleep.side_effect
    run.rt.sleep.side_effect = lambda seconds: sleep(2.0)
    run._confirm = Mock(return_value="收获")
    run.rt.capture.return_value = yellow
    required = 3 if warning == 9 else 1
    run.detector.detect.side_effect = [[target(warning)]] * 5 + [[target(safe)]] * required
    run._patrol()
    assert run.detector.detect.call_count == 5 + required
    assert beach.task_time.monotonic() > 6.0 and run.catches == 1
    assert_single_release(run)


def test_distant_top_bar_lobster_rejected_and_cannot_steal_prompt(run, blank, yellow):
    # Top-bar/horizon false lobster at y=24 must be rejected by _filter_detections and never clamp on a prompt.
    from maapetit.agent.beachcombing.species import ChaseContext, get_species_strategy

    sky_lobster = target(7, x=626, y=24)
    assert run._filter_detections([sky_lobster], blank) == []
    dec = get_species_strategy(7).decide(
        ChaseContext(sky_lobster, True, True, False, 0, False, 520.0, False, None, clamp_ready=True)
    )
    assert dec.action == "approach"


def test_recovery_lifts_pitch_only_and_never_unwinds_horizontal_yaw(run, blank, camera):
    run.detector.detect.side_effect = [[target(0, 760, 460)], *([[]] * beach._MAX_MISSES)]
    run._pursue(target(0, 820, 460), blank)
    moves = camera.call_args_list
    assert all(c.kwargs == {"humanize": False} and abs(c.args[2]) <= 280 for c in moves)
    # Pitch goes down near target and lifts back to 0 on exit.
    assert sum(c.args[2] for c in moves) == 0 and any(c.args[2] > 0 for c in moves)
    # Horizontal yaw turns gently (capped <= 16 deg) and is NEVER blindly reversed in _recovery.
    assert moves[0].args[1] > 0
    assert moves[-1].args[1] == 0 and moves[-1].args[2] < 0


def test_far_chase_progressively_raises_overhead_and_restores(run, blank, yellow, camera):
    run.detector.detect.side_effect = [[target(0, y=y)] for y in [300, 360, 410, 455, 440]]
    run.rt.capture.side_effect = [blank] * 4 + [yellow]
    run._confirm = Mock(return_value="海胆")

    def click(*args, **kwargs):
        pitches = [c.args[2] for c in camera.call_args_list if c.args[2] != 0]
        # Progressively lifts camera overhead (+dy) as target approaches, up to 540px total.
        assert len(pitches) >= 3 and all(p > 0 for p in pitches) and sum(pitches) == 540
        return True

    run.rt.press_key.side_effect = click
    run._pursue(target(0, y=240), blank)
    # Full pitch sum returns cleanly to 0 after recovery.
    assert sum(c.args[2] for c in camera.call_args_list) == 0
    # The final yellow frame bypasses the fifth inference.
    assert run.catches == 1 and run.matched == 4
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


@pytest.mark.parametrize("interruption", ["stopped", "focus"])
def test_no_camera_unwind_after_cancellation_or_focus_loss(run, blank, camera, interruption):
    def capture():
        if interruption == "focus":
            run.adapter.generation += 1
        else:
            run.rt.stopped = True
        return blank

    run.rt.capture.side_effect = capture
    with pytest.raises(beach._Rescan if interruption == "focus" else TaskStopped):
        run._pursue(target(0, 690, 460), blank)
    assert camera.call_count == 1 and camera.call_args.args[2] > 0
    assert not run.adapter.held and not run.adapter.buttons


def _toast(text):
    return [OCRHit(text, (69, 400, 155, 24))] if text else []


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("True Lobster", ["螯龙虾 ×1"], None),
        ("True Lobster", ["", "", "True Lobster x1"], "螯龙虾"),
        ("海胆", ["Obtained: Hermit Crab (Radiant) x1"], "寄居蟹"),
        ("", ["获得了海螯虾 ×1"], "海螯虾"),
    ],
)
def test_confirmation_rejects_stale_toast_until_clean_gap(run, blank, before, after, expected):
    samples = iter([before, *after])
    run.rt.ocr.side_effect = lambda *, roi, frame: _toast(next(samples, after[-1])) if roi == beach.CATCH_TOAST_STACK_ROI else []
    assert run._confirm(blank) == expected
    run.rt.press_key.assert_not_called()


def test_only_confirmed_new_catch_dialogue_advances(run, blank):
    run.rt.capture_vertical_scale = 0.9
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        [OCRHit("我第一次捕获了「螯龙虾」！", (440, 599, 360, 21))] if roi[0] == 370 else []
    )
    hit = DialogueHit("teardrop", "arrow", 1, 1)
    run.dialogue.detect.side_effect = lambda *_a, **_kw: None if run.rt.press_key.called else hit
    assert run._confirm(blank) == "螯龙虾"
    run.rt.press_key.assert_called_once_with("skip", post_delay=0.45)


@pytest.mark.parametrize("mode", ["all", "small", "lobster", "langoustine"])
def test_target_scope_applies_to_saved_options_full_frame_and_crop(run, blank, mode):
    run.options = beach._Options.parse({"target_mode": mode})
    boxes = [target(i, x=100 + 65 * i) for i in range(15)]
    run.detector.detect.return_value = boxes
    run.detector.detect_crop.return_value = boxes
    assert run._detect(blank) == boxes[:4] + boxes[5:11]
    assert run.reefs == [boxes[14]]
    assert run._detect_crop(blank, (640, 360), confidence=0.15, locked=boxes[1]) == boxes[:4] + boxes[5:11]


@pytest.mark.parametrize("kind", [None, 4, 11, 12, 13, 14])
def test_yellow_prompt_alone_or_with_excluded_class_never_fires(run, yellow, kind):
    hit = target(kind) if kind is not None else None
    run.detector.detect.return_value = [hit] if hit else []
    run.rt.capture.side_effect = [yellow, TaskStopped("done")]
    run._begin_sneak = Mock(side_effect=AssertionError("excluded classes must never sneak"))
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert run._approach(hit, yellow, prompt=True) is None
    run.rt.press_key.assert_not_called()
    assert run.acquired == run.taps == run.releases == 0
    assert not any(code == 0 for _, code in run.adapter.events)


def test_options_parse_patrol_direction_and_ignore_fish_keep_spiny_lobster(run, blank):
    assert beach._Options.parse({}).patrol_direction == "auto"
    opts = beach._Options.parse({"patrol_direction": "cw", "max_catches": "50", "confidence": 0.3})
    assert opts.patrol_direction == "cw" and opts.max_catches == 50 and opts.confidence == 0.3
    with pytest.raises(ValueError):
        beach._Options.parse({"patrol_direction": "invalid"})
    run.detector.detect.return_value = [target(i, x=100 + 65 * i) for i in range(15)]
    assert [d.class_id for d in run._detect(blank)] == [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]


def test_patrol_only_ignores_crab_and_yellow_icon_and_keeps_reef_detection(run, yellow):
    run.options = beach._Options.parse({"patrol_only": True, "contour_patrol": False})
    assert not run.options.auto_eat and not run.options.record_harvest
    run._pursue = Mock(side_effect=AssertionError("chase disabled"))
    run._ensure_tongs = Mock(side_effect=AssertionError("do not change tools"))
    run._prompt = Mock(side_effect=AssertionError("do not scan catch prompt"))
    run._status = Mock(side_effect=AssertionError("do not eat"))
    run.detector.detect.return_value = [target(1)]
    dry = _sand_left_seg().mask.copy()
    dry[36:, :190] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    run.rt.capture.side_effect = [yellow] * 10 + [TaskStopped("done")]
    with pytest.raises(TaskStopped, match="done"):
        run.run()
    assert run.detector.detect.called and run.taps == run.releases == run.acquired == 0
    assert not run.adapter.buttons and not run.adapter.held
    assert ("down", ord("W")) in run.adapter.events
    run.rt.press_key.assert_not_called()


def test_shoal_entry_and_sand_rejoin_require_three_consecutive_frames():
    state = beach.SandReturn()
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    dry = np.full_like(wet, SEG_BEACH_SAND)
    mixed = wet.copy()
    mixed[:, :160] = SEG_BEACH_SAND
    for frame in [wet, wet, mixed, wet, None, wet, wet]:
        state.observe(frame)
        assert not state.returning
    for frame in [wet, dry, dry, mixed, wet, dry, None, dry, dry]:
        state.observe(frame)
        assert state.returning
    state.observe(dry)
    assert not state.returning


@pytest.mark.parametrize("direction,step", [("cw", "D"), ("ccw", "A")])
def test_shoal_return_precedes_next_pursuit_and_resumes_same_direction(run, blank, direction, step):
    run.patrol_dir = direction
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[:, 198:] = SEG_BEACH_SAND
    dry = wet.copy()
    dry[:, 103:] = SEG_BEACH_SAND
    if direction == "ccw":
        wet, dry = wet[:, ::-1], dry[:, ::-1]
    run.sand_return.finish_chase()
    run._detect = Mock(return_value=[target(1)])
    run._pursue = Mock(side_effect=TaskStopped("next"))
    run._need_post_catch_sweep = True
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for m in [wet, wet, wet, dry, dry, dry]]
    with pytest.raises(TaskStopped, match="next"):
        run._patrol()
    assert run.rt.capture.call_count == 6 and run.patrol_dir == direction
    assert ("down", ord(step)) in run.adapter.events
    assert not run._need_post_catch_sweep and not run.sand_return.returning
    run._pursue.assert_called_once()


@pytest.mark.parametrize("direction,sign", [("cw", 1), ("ccw", -1)])
def test_shoal_rejoin_checks_ocean_side_before_taking_another_target(run, blank, camera, direction, sign):
    run.patrol_dir = direction
    run.sand_return.returning = True
    reverse = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    reverse[:, 210:] = SEG_SHALLOW_SHOAL
    if direction == "ccw":
        reverse = reverse[:, ::-1]
    toward_water = np.full_like(reverse, SEG_BEACH_SAND)
    toward_water[:120] = SEG_DEEP_OCEAN
    aligned = reverse[:, ::-1]
    run._detect = Mock(return_value=[target(1)])
    run._pursue = Mock(side_effect=TaskStopped("resumed"))
    frames = [reverse] * 3 + [toward_water, aligned]
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for m in frames]
    with pytest.raises(TaskStopped, match="resumed"):
        run._patrol()
    assert run.rt.capture.call_count == 5
    assert [c.args[1] for c in camera.call_args_list] == [
        -sign * round(24 * run._yaw_scale), sign * round(18 * run._yaw_scale),
    ]
    assert not run.adapter.held and run.sand_return.align_turns == 0
    assert run.patrol_dir == direction
    run._pursue.assert_called_once()


@pytest.mark.parametrize("caught", [True, False])
def test_chase_remembers_submerged_feet_after_camera_restore(run, blank, caught):
    wet = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    wet[121:139, :] = SEG_SHALLOW_SHOAL  # Above the usual foot strip in the overhead view.
    run.segmenter.segment.return_value = SimpleNamespace(mask=wet)

    def cross_shoal(*args, **kwargs):
        run.chase_dy = 540
        for _ in range(3):
            run._chase_ground(blank)
        return blank if caught else None

    run._approach = Mock(side_effect=cross_shoal)
    run._confirm = Mock(return_value="螃蟹")
    run._pursue(target(1), blank, resume_patrol=True)
    assert run.chase_dy == 0 and run.sand_return.returning
    assert run.catches == int(caught)
    dry = np.full_like(wet, SEG_BEACH_SAND)
    assert run._return_to_sand(blank, dry, 1.0)
    assert not run._need_post_catch_sweep
    assert run._return_to_sand(blank, dry, 1.1)
    assert not run._return_to_sand(blank, dry, 1.2)


@pytest.mark.parametrize("water", [SEG_SHALLOW_SHOAL, SEG_DEEP_OCEAN])
def test_shoal_return_uses_both_sides_of_cloak_without_counting_water_as_dry(water):
    state = beach.SandReturn(returning=True)
    seg = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    seg[130:160, 135:185] = water
    for _ in range(3):
        state.observe(seg)
    assert state.returning
    seg[130:160, 135:185] = SEG_OTHER
    for _ in range(3):
        state.observe(seg)
    assert not state.returning


def test_far_sand_can_guide_short_steps_only_across_a_clear_shoal():
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[24:46, 65:259] = SEG_BEACH_SAND
    shelf[48:66] = SEG_DEEP_OCEAN  # The far surf line must be rechecked as we approach.
    shelf[81:144, 147:173] = SEG_OTHER
    def lane():
        return beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir="ccw")
    assert lane() == ("forward",)
    shelf[88:93] = SEG_DEEP_OCEAN
    assert not lane()
    shelf[88:93] = SEG_SHALLOW_SHOAL
    shelf[24:46] = SEG_OTHER
    assert not lane()


@pytest.mark.parametrize("side", ["left", "right"])
def test_far_sand_diagonal_goes_around_deep_corner_only_when_lane_is_clear(side):
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[22:48, 90:280] = SEG_BEACH_SAND
    shelf[80:145, :150] = SEG_DEEP_OCEAN
    if side == "left":
        shelf = shelf[:, ::-1].copy()
    assert beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir=None) == (
        "forward", side,
    )
    reef = (725, 350, 920, 515) if side == "right" else (360, 350, 555, 515)
    assert not beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[reef], patrol_dir=None)


def test_far_sand_on_a_shadowed_beach_guides_a_safe_sidestep_around_a_rock():
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[18:42] = SEG_OTHER
    shelf[86:128, :156] = SEG_DEEP_OCEAN
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    frame[18:42] = (171, 127, 156)
    masks = dict(ocean_mask=None, pier_mask=None, reef_boxes=[(797, 240, 1050, 345)], patrol_dir="ccw")
    assert not beach.sand_return_keys(shelf, **masks)
    assert beach.sand_return_keys(shelf, frame=frame, **masks) == ("right",)
    shelf[118:150, 205:221] = SEG_DEEP_OCEAN
    assert not beach.sand_return_keys(shelf, frame=frame, **masks)


def test_return_can_step_towards_distant_sand_only_on_a_clear_near_shelf():
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[40:63] = SEG_BEACH_SAND
    wet[85:100, 120:145] = SEG_DEEP_OCEAN
    wet[100:149, 138:182] = SEG_OTHER
    masks = dict(ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir="ccw")
    assert beach.sand_return_keys(wet, **masks) == ("forward",)
    wet[120:124] = SEG_DEEP_OCEAN
    assert not beach.sand_return_keys(wet, **masks)


def test_no_shoal_return_through_deep_water_or_pier():
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[:, 198:] = SEG_BEACH_SAND
    for obstruction in ("ocean_mask", "pier_mask"):
        masks = {"ocean_mask": None, "pier_mask": None}
        barrier = np.zeros_like(wet)
        barrier[:, 192:193] = 255
        masks[obstruction] = barrier
        assert not beach.sand_return_keys(wet, **masks, reef_boxes=[], patrol_dir="cw")


def test_patrol_locks_sand_edge_direction_and_sprints_continuously(run, blank, camera):
    # FSM sprint hysteresis waits >= 0.25s of steady forward cruise before toggling LShift (no jitter on tick 1!).
    dry = _sand_left_seg().mask.copy()
    dry[36:, :178] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    run.rt.capture.side_effect = [*([blank] * 36), TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.patrol_dir == "ccw" and run.side == "right"
    assert run.adapter.events[:3] == [("down", ord("W")), ("down", 160), ("up", 160)]
    assert run._held("forward")
    # Never spams LShift repeatedly during steady cruise.
    assert run.adapter.events.count(("down", 160)) == 1


def test_arrival_envelope_uses_strafe_assist_and_smooth_pd_yaw(run, blank, yellow, camera):
    # Target close and slightly right of feet: adds D micro-strafe while keeping sprint_chase (no walk/sprint churn).
    near_right = target(2, x=730, y=470)
    run.detector.detect.side_effect = [[near_right]]
    run.rt.capture.side_effect = [yellow]
    assert run._approach(near_right, blank, prompt=False) is yellow
    assert ("down", ord("D")) in run.adapter.events
    assert run._move_mode == "sprint_chase"


def test_pier_flank_unstick_backs_out_flanks_inland_and_escalates(run, blank, camera):
    run.patrol_dir = "cw"  # sand/ramp is on RIGHT
    run._pier_flank_unstick(blank, attempt=1)
    assert ("down", ord("S")) in run.adapter.events
    assert ("down", ord("D")) in run.adapter.events
    assert camera.call_args_list[-1].args[1] > 0  # re-aim right
    assert run.unsticks == 1
    # Attempt 3 flips to seaward (left) + taps Space jump when inland side is also walled.
    run.adapter.events.clear()
    run._pier_flank_unstick(blank, attempt=3)
    assert ("down", ord("S")) in run.adapter.events
    assert ("down", 32) in run.adapter.events  # VK_SPACE jump
    assert ("down", ord("A")) in run.adapter.events


def test_species_strategy_registry_and_mid_chase_priority_preemption(run, blank, yellow):
    from maapetit.agent.beachcombing.species import get_species_strategy

    assert get_species_strategy(5).name == "langoustine"
    assert get_species_strategy(9).name == "clawed_lobster"
    assert get_species_strategy(1).name == "small_seafood"
    assert get_species_strategy(7).priority_tier < get_species_strategy(5).priority_tier < get_species_strategy(1).priority_tier

    # Switch to the langoustine and hold the tongs before moving on the next frame.
    crab = target(1, x=640, y=180)
    lang = target(5, x=720, y=240)
    run.detector.detect.side_effect = [[crab, lang], [lang]]
    run.rt.capture.side_effect = [blank, yellow]
    assert run._approach(crab, blank, prompt=False) is yellow
    assert_single_release(run)


def test_raised_clawed_lobster_preempts_langoustine_on_first_sighting_without_releasing(run, blank, yellow):
    lang = target(5, y=140)
    clawed = target(9, x=770, y=245)
    states = []

    def capture():
        states.append((run._last_approach_target.class_id, set(run.adapter.held)))
        return blank if len(states) == 1 else yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[lang, clawed], [lang, clawed]] + [[target(7, x=765, y=255)]] * 3
    assert run._approach(lang, blank) is yellow
    assert states == [(5, set()), (9, set()), (9, set()), (7, set()), (7, set())]
    assert run._last_approach_target.class_id == 7
    assert_single_release(run)


def test_patrol_holds_heading_through_short_dropout_then_moves_onto_sand(run, blank, camera):
    blocked = BeachSegResult(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8), sand_px=0, shoal_px=0, deep_px=0)
    run.segmenter.segment.side_effect = [blocked, blocked, _sand_left_seg()]
    run.rt.capture.side_effect = [blank, blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    camera.assert_not_called()
    assert run.patrol_dir == "ccw" and run._held("forward") and run._held("left")


def test_progress_requires_real_forward_dy_not_turning(monkeypatch, blank):
    monkeypatch.setattr(beach, "coastal_scene_motion", Mock(return_value=0.1))
    monkeypatch.setattr(beach, "extract_shore_features", Mock(return_value=object()))
    # Pure rotation (angle=20, dy=0) must NOT clear stall!
    monkeypatch.setattr(beach, "match_shore_progress", Mock(return_value=(True, 30, 0.0, 2.0, 20.0)))
    progress = beach._Progress()
    mask = np.zeros(blank.shape[:2], dtype=np.uint8)
    for step in range(8):
        progress.stalled(blank, mask, "right", step * 0.5)
    assert progress.stalled(blank, mask, "right", 4.5)


def test_shore_step_steps_toward_beach_sand_side(run):
    seg = _sand_left_seg().mask
    run.patrol_dir = "ccw"
    assert run._shore_step(seg)
    assert run.adapter.events == [("down", ord("A")), ("up", ord("A"))]
    run.patrol_dir = "cw"
    assert run._shore_step(seg[:, ::-1].copy())
    assert run.adapter.events[-2:] == [("down", ord("D")), ("up", ord("D"))]


def test_seg_blocked_ahead_ignores_avatar_body_and_blocks_only_deep_ocean():
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    # Avatar body occupying y=45%..75%, x=42%..58% as SEG_OTHER must NEVER block chase!
    m[86:145, 134:186] = SEG_OTHER
    assert not beach._seg_blocked_ahead(m)
    # Real deep ocean ahead of the player's head (y=20%..44%) DOES block chase.
    m[38:84, 134:186] = SEG_DEEP_OCEAN
    assert beach._seg_blocked_ahead(m)


def test_initial_look_turns_seaward_and_yaw_scale_never_drifts_on_moving_crab(run, blank, yellow, camera):
    run.patrol_dir = "ccw"
    run._initial_look()
    assert camera.call_args_list[-1].args[1] > 0  # ccw sea is on RIGHT (+dx)
    run.patrol_dir = "cw"
    run._initial_look()
    assert camera.call_args_list[-1].args[1] < 0  # cw sea is on LEFT (-dx)

    # Even when a fast crab runs sideways during a turn, _yaw_scale stays rock-solid (no 14 px/deg inflation!).
    t0 = target(2, x=1160, y=330)
    t1 = target(2, x=760, y=330)
    run.detector.detect.side_effect = [[t1]]
    run.rt.capture.side_effect = [yellow]
    assert run._approach(t0, blank, prompt=False) is yellow
    assert run._yaw_scale == 8.0
    # Chase yaw steps are decisive for far-side targets yet bounded (<= 45 deg * 8 = 360px).
    chase_yaws = [abs(c.args[1]) for c in camera.call_args_list[2:]]
    assert chase_yaws and max(chase_yaws) >= 120 and all(y <= 360 for y in chase_yaws)


def test_pursue_immediately_rechases_when_clamp_misses_nearby_crab(run, blank, yellow):
    # Attempt 1 taps on yellow prompt; 0.45s later no toast/dialogue and crab is still visible nearby ->
    # _confirm raises _MissedClamp and _pursue immediately re-enters _approach and catches on attempt 2!
    crab = target(1, x=680, y=380)
    run.detector.detect.side_effect = lambda frame, confidence=0.25: [crab] if run.taps < 2 else []
    # 9 blank frames during confirm #1 (9 * 0.05s = 0.45s -> triggers _MissedClamp), then yellow on approach #2,
    # then blank frames during confirm #2 where catch toast appears.
    cap_n = {"n": 0}

    def fake_capture():
        cap_n["n"] += 1
        return yellow if cap_n["n"] == 10 else blank

    run.rt.capture.side_effect = fake_capture

    def fake_ocr(*, roi=None, frame=None):
        # Return catch toast only AFTER frame capture following tap #2 (not on stale `before` frame).
        if run.taps >= 2 and frame is blank and roi == beach.CATCH_TOAST_STACK_ROI:
            return _toast("获得了青蟹")
        return []

    run.rt.ocr.side_effect = fake_ocr
    run._pursue(crab, yellow, prompt=True)
    assert run.taps == 2
    assert run.catches == 1


def test_catch_releases_held_lmb_when_class9_flickers_to_langoustine(run, blank, yellow):
    # Regression (Round 17): holding MouseLeft from a transient class 9 (clawed_raised) detection
    # and then catching a class 5 (langoustine) on yellow prompt MUST release LMB instead of crashing!
    run._set("primary_action", True)
    assert run._held("primary_action")
    out = run._catch(yellow, clawed=False)
    assert out is yellow
    assert not run._held("primary_action")
    assert run.releases == 1 and run.taps == 0


def test_clawed_lobster_never_abandoned_to_distant_crab_on_brief_occlusion(run, blank, yellow):
    # While approaching a clawed lobster (9/7), brief occlusion with a distant crab (1) on screen must NOT
    # switch to the lower-priority crab. Only release the tongs after seeing the lobster again.
    distant_crab = target(1, x=450, y=120)
    run.rt.capture.side_effect = [blank] * 4 + [yellow] * 4
    run.detector.detect.side_effect = [[distant_crab]] * 4 + [[target(7, x=524, y=321)]] * 4
    assert run._approach(target(9, x=524, y=321), blank) is yellow
    assert_single_release(run)
    assert not run._held("primary_action")


@pytest.mark.parametrize("mode", ["all", "lobster"])
def test_clawed_lobster_warning_misread_as_langoustine_keeps_lock_and_freezes(run, blank, yellow, camera, mode):
    run.options = beach._Options(target_mode=mode)
    states = []

    def capture():
        states.append((run._last_approach_target.class_id, set(run.adapter.held), camera.call_count))
        return blank if len(states) == 1 else yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [
        [target(9, x=625, y=252)],
        *([[target(6, x=621, y=252)]] * 14),
        [target(9, x=620, y=255)],
        *([[target(8, x=621, y=256)]] * 3),
    ]
    assert run._approach(target(7, x=630, y=250), blank) is yellow
    assert len(states) == 19 and run.missed == 0
    assert all(kind == 9 and not held for kind, held, _ in states[1:17])
    assert all(not held for _, held, _ in states[17:])
    assert all(c.args[1] == 0 and 0 < c.args[2] <= beach._SNEAK_PITCH_STEP for c in camera.call_args_list)
    assert sum(c.args[2] for c in camera.call_args_list) <= 540
    assert run._last_approach_target.class_id == 8
    assert_single_release(run)


def test_overlapping_langoustine_warning_vetoes_clawed_lobster_motion_only_at_same_location(run, blank, yellow):
    clawed = target(7)
    conflict = target(6, x=645)
    assert run._filter_detections([clawed, target(6, x=720)], blank)[0] == clawed
    chosen = beach.select_priority_target(run._filter_detections([clawed, conflict], blank))
    assert chosen.class_id == 7 and chosen.warning_class_id == 6
    run.rt.capture.return_value = yellow
    run.detector.detect.return_value = [clawed]
    assert run._approach(chosen, yellow) is yellow
    assert run.rt.capture.call_count == 1
    assert_single_release(run)


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_occluded_lobster_uses_the_exact_resident_tongs_prompt(run, blank, camera, missing):
    from maapetit.agent.tongs_vision import TongsVision, extract_yellow_catch_candidates

    # The full resident-assist region includes the upper right of the avatar beyond the fast crop.
    icon = _with_tool_icon(blank, x=865, y=175)
    cands = extract_yellow_catch_candidates(icon)
    assert TongsVision().detect(icon, candidates=cands) is not None
    assert not run._prompt(icon, fast=True)
    run.rt.capture.side_effect = [blank] * (missing - 1) + [icon]
    run.detector.detect.return_value = []
    assert run._approach(target(7, y=415), blank) is icon
    assert run.missed == missing
    assert all(c.args[1] == 0 and c.args[2] == beach._SNEAK_PITCH_STEP for c in camera.call_args_list)
    assert camera.call_count == missing
    assert_single_release(run)


@pytest.mark.parametrize("case", ["bug", "gold", "rival", "warning", "late", "far"])
def test_missing_box_never_releases_for_an_unrelated_or_unsafe_prompt(run, blank, yellow, case):
    wrong = yellow
    if case == "bug":
        wrong = _with_tool_icon(blank, "bug_catch_icon.png")
    elif case == "gold":
        wrong = blank.copy()
        cv2.circle(wrong, (648, 302), 20, (30, 205, 250), -1)
    run.rt.capture.side_effect = [blank] * (3 if case == "late" else 0) + [wrong, TaskStopped("end")]
    run.detector.detect.return_value = [target(1, y=415)] if case == "rival" else []
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(target(9 if case == "warning" else 7, y=175 if case == "far" else 415), blank)
    assert not run.releases and not run.taps and not run.catches
    assert ("up", 0) not in run.adapter.events
    assert not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_lobster_pitch_progresses_from_first_sighting_and_restores_after_clamp(run, blank, yellow, camera):
    observed = []
    positions = [195, 220, 240, 260, 280, 300, 325, 350, 375, 395, 415]
    run.detector.detect.side_effect = [[target(7, y=y)] for y in positions]

    def capture():
        assert run._held("primary_action")
        observed.append(run.chase_dy)
        return yellow if len(observed) == len(positions) else blank

    run.rt.capture.side_effect = capture
    run._confirm = Mock(return_value="螯龙虾")
    run._pursue(target(7, y=180), blank)
    assert 0 < observed[0] <= beach._SNEAK_PITCH_STEP
    assert all(0 <= b - a <= beach._SNEAK_PITCH_STEP for a, b in zip(observed, observed[1:]))
    assert observed[-1] == 540 and len(set(observed)) >= 9
    assert sum(c.args[2] for c in camera.call_args_list) == 0 and run.chase_dy == 0
    assert_single_release(run)


@pytest.mark.parametrize("kind", [5, 7])
@pytest.mark.parametrize("direction", [-1, 1])
def test_sneak_turn_stops_walking_before_yaw(run, blank, yellow, camera, kind, direction):
    off_axis = target(kind, x=640 + direction * 120, y=410)
    held_during_turn = []

    def rotate(controller, dx, dy, **kwargs):
        if dx:
            held_during_turn.append(set(run.adapter.held))
            assert run._held("primary_action")
        return True

    camera.side_effect = rotate
    run.rt.capture.side_effect = [blank, blank, yellow]
    run.detector.detect.return_value = [off_axis]
    assert run._approach(off_axis, blank) is yellow
    assert held_during_turn and not any(held_during_turn)
    assert_single_release(run)


@pytest.mark.parametrize("kind", [5, 7])
def test_lobster_sweep_reacquisition_faces_original_heading_and_rechecks_prompt(run, blank, yellow, kind):
    original = target(kind, y=410)
    shifted = target(kind, x=640 + beach.project_oblique_shift(10, 0)[0], y=410)
    # Right look during a loss. The first yellow icon vanishes after we face the original line.
    run.detector.detect.side_effect = [[original]] * 8 + [[]] * 4 + [[shifted], [original], [original]]
    run.rt.capture.side_effect = [blank] * 12 + [yellow, blank, yellow]
    assert run._approach(original, blank) is yellow
    assert run.rt.capture.call_count == 15
    assert abs(run.heading.total_yaw_deg) < 0.1
    assert run.adapter.events[-3:] == [("down", ord("W")), ("up", ord("W")), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("x,side", [(640, "A"), (630, "D")])
def test_sideways_peek_cannot_release_until_facing_forward_again(run, blank, yellow, x, side):
    lobster = target(7, x=x, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []] + [[lobster]] * 2
    run.rt.capture.side_effect = [blank] * 10 + [yellow, yellow]
    assert run._approach(lobster, blank) is yellow
    assert run.rt.capture.call_count == 12
    assert run.adapter.events[-5:] == [
        ("down", ord(side)), ("up", ord(side)), ("down", ord("W")), ("up", ord("W")), ("up", 0),
    ]
    assert_single_release(run)


def test_patrol_has_no_inactivity_timeout_after_three_minutes(run, blank):
    run.rt.sleep(600.0)
    assert run._frame() is blank
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run._patrol = Mock(side_effect=TaskStopped("still patrolling"))
    with pytest.raises(TaskStopped, match="still patrolling"):
        run.run()
    run._patrol.assert_called_once()


@pytest.mark.parametrize("kind", [1, 6, 9])
def test_two_minutes_is_a_per_target_limit_and_only_excludes_the_old_box(run, blank, kind):
    run.options = replace(run.options, debug=True)
    obj = target(kind, y=370)
    run.detector.detect.return_value = [obj]
    def capture():
        assert run.rt.capture.call_count <= 6, "target timer was extended by matches or warnings"
        run.rt.sleep(30.0)
        return blank
    run.rt.capture.side_effect = capture
    run._pursue(obj, blank)
    assert run.rt.capture.call_count == 4
    assert not run.adapter.held and not run.adapter.buttons
    assert run.catches == run.taps == run.releases == 0
    assert any("2 分钟" in c.args[0] for c in run.rt.log.call_args_list)
    other = target(kind, x=930, y=370)
    run.detector.detect.return_value = [obj, other]
    assert run._detect(blank) == [other]
    run.rt.sleep(6.0)
    assert run._detect(blank) == [obj, other]


def test_timeout_also_breaks_obscured_locked_pose_without_stopping_patrol(run, blank):
    guard = target(9, y=380)
    run.detector.detect.return_value = [guard]
    run._blocked.side_effect = lambda frame: run.rt.capture.call_count >= 3
    def capture():
        assert run.rt.capture.call_count <= 6
        run.rt.sleep(30.0)
        return blank
    run.rt.capture.side_effect = capture
    run._pursue(guard, blank)
    assert run.rt.capture.call_count == 4
    assert not run.adapter.buttons and not run.adapter.held
    assert run.adapter.events.count(("cleanup", 0)) == 1
    run.rt.capture.side_effect = None
    run.rt.sleep(200.0)
    assert run._frame() is blank


def test_locked_lobster_holds_through_90_second_occlusion_and_peeks_at_full_pitch(run, blank, yellow):
    lobster = target(7, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[]] * 42 + [[target(8, x=752, y=404)]] * 2
    run._confirm = Mock(return_value="螯龙虾")
    sleep = run.rt.sleep.side_effect
    steps = []

    def elapsed(seconds):
        if seconds == beach._SNEAK_SIDE_STEP_S:
            assert run.chase_dy == 540 and run._held("primary_action")
            assert run.adapter.held in ({ord("A")}, {ord("D")})
            steps.append(next(iter(run.adapter.held)))
        sleep(seconds)

    def capture():
        assert run._held("primary_action") and not run.releases
        if run.rt.capture.call_count == 40:
            sleep(90.0)
        return yellow if run.rt.capture.call_count >= 51 else blank

    run.rt.sleep.side_effect = elapsed
    run.rt.capture.side_effect = capture
    run._pursue(lobster, blank)
    assert run.missed == 42 and run.catches == 1
    assert steps[:4] == [ord("A"), ord("A"), ord("D"), ord("D")]
    offset = 0
    extremes = []
    for key in steps:
        offset += 1 if key == ord("D") else -1
        assert abs(offset) * beach._SNEAK_SIDE_STEP_S <= 0.48
        if not offset:
            continue
        if not extremes or offset * extremes[-1] < 0:
            extremes.append(offset)
        elif abs(offset) > abs(extremes[-1]):
            extremes[-1] = offset
    assert [v * beach._SNEAK_SIDE_STEP_S for v in extremes[:3]] == pytest.approx([-0.24, 0.36, -0.48])
    assert_single_release(run)


@pytest.mark.parametrize(("x", "y"), [(671, 308), (859, 265)])
def test_raised_claws_stay_still_across_loss_and_side_flicker(run, blank, yellow, x, y):
    raised, side = target(9, x=x, y=y), target(7, x=x, y=y)
    run.detector.detect.side_effect = [[raised]] * 9 + [[]] * 32 + [[side]] * 2 + [[raised], [side], [], [side]] + [[side]] * 2
    run.rt.capture.side_effect = [blank] * 41 + [yellow] * 8
    assert run._approach(raised, blank) is yellow
    assert run.rt.capture.call_count == 49
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("raised_in_crop", [True, False])
def test_side_pose_cannot_override_same_frame_raised_claws(run, yellow, raised_in_crop):
    raised, side = target(9), target(7)
    run.detector.detect.side_effect = lambda *a, **kw: [side if raised_in_crop or run.rt.capture.call_count > 4 else raised]
    run.detector.detect_crop.side_effect = lambda *a, **kw: [
        raised if raised_in_crop and run.rt.capture.call_count <= 4 else side
    ]
    run.rt.capture.return_value = yellow
    assert run._approach(raised, yellow) is yellow
    assert run.rt.capture.call_count == 7
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("end", ["yellow", "timeout", "raised", "crop_raised", "blocked", "immediate"])
def test_lowered_during_turn_restores_yaw_then_advances_until_cue_or_two_seconds(run, blank, yellow, end):
    raised = target(9, y=410)
    side = target(7, x=640 + beach.project_oblique_shift(10, 0)[0], y=410)
    run.chase_dy = 540
    run.heading.total_yaw_deg = 74.0
    run.detector.detect.side_effect = [[raised]] * 3 + [[]] * 4 + [[side]] * 3 + [[target(7, y=410)]] + [
        [raised] if end == "raised" and i >= 3 else [] for i in range(30)
    ]
    run._search_lane_clear = Mock(side_effect=lambda *a: end != "blocked" or run.rt.capture.call_count < 14)
    if end == "crop_raised":
        run.detector.detect_crop.side_effect = lambda *a, **kw: [raised] if run.rt.capture.call_count >= 15 else []
    started = None

    def capture():
        nonlocal started
        tick = run.rt.capture.call_count
        assert run._held("primary_action")
        if tick <= 10:
            assert not run.adapter.held
            if tick >= 8:
                assert run.heading.total_yaw_deg == pytest.approx(84)
            return yellow if tick == 10 else blank
        assert run.heading.total_yaw_deg == pytest.approx(74)
        if tick == 11:
            assert not run.adapter.held
            return yellow if end == "immediate" else blank
        if run._held("forward"):
            assert run.adapter.held == {ord("W")}
            if started is None:
                started = run._forward_since
            assert beach.task_time.monotonic() - started < 2.0
            run.rt.sleep(0.10)
            return yellow if tick == 15 and end in ("yellow", "raised", "crop_raised") else blank
        assert started is not None
        duration = beach.task_time.monotonic() - started
        if end == "timeout":
            assert 2 <= duration < 2.18
        else:
            assert end in ("raised", "crop_raised", "blocked") and 0.29 <= duration < 0.65
        raise TaskStopped("checked brake")

    run.rt.capture.side_effect = capture
    if end in ("yellow", "immediate"):
        assert run._approach(raised, blank) is yellow
        assert run.rt.capture.call_count == (15 if end == "yellow" else 11)
        assert_single_release(run)
    else:
        with pytest.raises(TaskStopped, match="checked brake"):
            run._approach(raised, blank)
        assert run._held("primary_action") and not run.releases
    assert run.adapter.events.count(("down", ord("W"))) == (0 if end == "immediate" else 1)
    assert not any(code in (ord("A"), ord("D"), ord("S")) for _, code in run.adapter.events)


def test_short_glimpse_during_lateral_search_preserves_the_return_path(run, blank, yellow):
    lobster = target(7, y=415)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], [], [lobster], [], [], [lobster], [lobster]]
    run.rt.capture.side_effect = [blank] * 13 + [yellow] * 2
    assert run._approach(lobster, blank) is yellow
    sides = [code for event, code in run.adapter.events if event == "down" and code in (ord("A"), ord("D"))]
    assert sides == [ord("A"), ord("D")]
    assert_single_release(run)


def test_returning_warning_interrupts_first_wide_peek_immediately(run, blank, yellow):
    lobster = target(7, y=415)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []] + [[target(9, y=400)]] * 3 + [[lobster]] * 4
    run.rt.capture.side_effect = [blank] * 13 + [yellow] * 4
    assert run._approach(lobster, blank) is yellow
    assert run.adapter.events.count(("down", ord("A"))) == 1
    assert ("down", ord("D")) not in run.adapter.events
    assert_single_release(run)


def test_locked_lobster_requires_persistent_uncontested_icon_after_long_occlusion(run, blank, yellow):
    lobster = target(8, y=420)
    # One flash, a rival's icon, two cues to realign, then two new cues after the step.
    run.detector.detect.side_effect = [[lobster]] * 2 + [[]] * 30 + [[], [target(1, y=405)]] + [[]] * 4
    run.rt.capture.side_effect = [blank] * 32 + [yellow] * 6
    assert run._approach(lobster, blank) is yellow
    assert run.rt.capture.call_count == 38
    assert_single_release(run)


def test_locked_warning_and_temporary_overlay_never_release_or_walk(run, blank, yellow):
    raised = target(9, y=380)
    run._blocked.side_effect = [False, False, True, True] + [False] * 39
    run.rt.capture.return_value = yellow
    run.detector.detect.side_effect = [[raised]] * 2 + [[]] * 35 + [[raised]] + [[target(7, y=390)]] * 3
    assert run._approach(raised, blank) is yellow
    assert run.rt.capture.call_count == 43
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


def test_confirmed_lobster_holds_at_blocked_path_and_resumes_when_clear(run, blank, yellow, monkeypatch):
    guard = target(9, y=180)
    monkeypatch.setattr(beach, "path_hits_deep_ocean", Mock(return_value=True))
    run.rt.capture.side_effect = [blank] * 7 + [yellow]
    run.detector.detect.side_effect = [[guard], [guard]] + [[target(8, y=180)]] * 5 + [[target(7, y=225)]]
    assert run._approach(guard, blank) is yellow
    assert beach.path_hits_deep_ocean.called
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("blocked_side", ["left", "both", "rock", "ocean", "pier"])
def test_full_pitch_sidestep_respects_deep_water_and_reefs(run, blank, blocked_side):
    lock = beach.ClawedLobsterLock(sightings=3, confirmed_at=0.0)
    run._set("primary_action", True)
    run.chase_dy = 540
    m = _sand_left_seg().mask.copy()
    if blocked_side == "rock":
        run.reefs = [BeachDetection(14, 0.9, (410.0, 370.0, 545.0, 565.0))]
    elif blocked_side in ("ocean", "pier"):
        hazard = np.zeros((720, 1280), dtype=np.uint8)
        hazard[460:570, 490:555] = 255
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(
            ocean_mask=hazard if blocked_side == "ocean" else None,
            pier_mask=hazard if blocked_side == "pier" else None,
        )
    else:
        m[115:155, 90:137] = SEG_DEEP_OCEAN
        if blocked_side == "both":
            m[115:155, 183:230] = SEG_DEEP_OCEAN
    run.segmenter.segment.return_value = SimpleNamespace(mask=m)
    for _ in range(6):
        run._peek_around_lobster(blank, lock, 660.0)
        run.rt.sleep(1.0)
    # The first excursion must stop at its limit if the return lane is blocked.
    assert run.adapter.events == [("down", 0)] + (
        [] if blocked_side == "both" else [("down", ord("D")), ("up", ord("D"))] * 2
    )
    assert run._held("primary_action") and not run.adapter.held


def test_pier_appearing_between_search_steps_turns_back_early(run, blank):
    lock = beach.ClawedLobsterLock(sightings=3, confirmed_at=0.0)
    run._set("primary_action", True)
    run.chase_dy = 540
    run._peek_around_lobster(blank, lock, 671.0)
    assert lock.side_offset == -1
    pier = np.zeros((720, 1280), dtype=np.uint8)
    pier[460:570, 490:555] = 255
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=None, pier_mask=pier)
    run._peek_around_lobster(blank, lock, 671.0)
    assert lock.side_offset == 0 and run._held("primary_action")
    assert run.adapter.events[-2:] == [("down", ord("D")), ("up", ord("D"))]


def test_stopping_during_lateral_search_releases_held_tongs_and_movement(run, blank):
    lobster = target(7, y=420)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []]
    sleep = run.rt.sleep.side_effect

    def stop(seconds):
        if seconds == beach._SNEAK_SIDE_STEP_S:
            assert run._held("primary_action") and run._held("left")
            raise TaskStopped("manual stop")
        sleep(seconds)

    run.rt.sleep.side_effect = stop
    with pytest.raises(TaskStopped, match="manual stop"):
        run._pursue(lobster, blank)
    assert not run.adapter.held and not run.adapter.buttons
    assert run.adapter.events.count(("cleanup", 0)) == 1 and not run.releases
    run.rt.press_key.assert_not_called()


def test_lost_clawed_lobster_cannot_downgrade_or_use_unrelated_prompt(run, blank, yellow):
    run.rt.capture.return_value = yellow
    run.detector.detect.return_value = [target(5, x=1040, y=250)]
    assert run._approach(target(7), blank) is None
    assert run.missed == 28 and run._last_approach_target.class_id == 7
    assert not run.adapter.held
    run.rt.press_key.assert_not_called()


def test_stopping_during_sneak_releases_all_keys(run, blank):
    def stop():
        assert run._held("primary_action")
        if run.rt.capture.call_count == 1:
            return blank
        assert run._held("forward")
        raise TaskStopped("end")

    run.detector.detect.return_value = [target(5, y=240)]
    run.rt.capture.side_effect = stop
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(target(5, y=240), blank)
    assert not run.adapter.held and not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_small_seafood_keeps_sprint_in_arrival_and_looks_back_instead_of_hijacking_to_far_crab(
    run, blank, yellow, camera,
):
    from maapetit.agent.beachcombing.species import ChaseContext, get_species_strategy

    # Small seafood (0..4) keeps want_sprint=True even inside Arrival ring (no stop/walk/sprint stutter);
    # langoustine/clawed_lobster keep want_sprint=False (sneak).
    crab = target(1, x=660, y=420)
    small_dec = get_species_strategy(1).decide(
        ChaseContext(crab, False, False, False, 0, False, 120.0, True, "right")
    )
    lang_dec = get_species_strategy(5).decide(
        ChaseContext(target(5, 660, 420), False, False, False, 0, False, 120.0, True, None)
    )
    assert small_dec.want_sprint is True
    assert lang_dec.want_sprint is False

    # Close hermit crab (2) gets momentarily occluded while a distant crab (1) is visible at y=160:
    # on misses 1..4 it MUST look back for the hermit crab (not hijack to distant crab at miss 3!),
    # keep forward held on miss 1, and catch when hermit crab reappears on frame 4.
    hermit = target(2, x=640, y=420)
    far_crab = target(1, x=1040, y=160)
    run.rt.capture.side_effect = [blank, blank, blank, yellow]
    run.detector.detect.side_effect = [[far_crab], [far_crab], [far_crab], [hermit]]
    assert run._approach(hermit, blank, prompt=False) is yellow
    # Should have executed look-back yaw turns on misses 2..3 instead of switching to far_crab!
    yaw_turns = [c.args[1] for c in camera.call_args_list if c.args[1] != 0]
    assert len(yaw_turns) >= 2
    assert run.taps == 1


def test_confirmed_catch_sets_zero_cooldown_and_clears_stale_reefs_for_immediate_chaining(run, blank, yellow):
    # Immediate chaining is for dry sand. The default fixture puts both feet on the shoal.
    dry = _sand_left_seg().mask.copy()
    dry[36:, :195] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    crab1 = target(1, x=640, y=360)
    crab2 = target(1, x=840, y=340)
    run.options = beach._Options(max_catches=2)
    run.reefs = [BeachDetection(14, 0.90, (400.0, 220.0, 760.0, 500.0))]
    run.reef_frame = blank
    saw_crab2_patrol = {"n": 0}

    def fake_capture():
        if run.taps == 0:
            return yellow
        if run.catches == 1 and run.taps == 1:
            saw_crab2_patrol["n"] += 1
            # Patrol frame right after catch #1 (blank, no yellow yet!) -> locks crab2 via YOLO;
            # next frame inside _approach sees yellow prompt and catches crab2!
            return blank if saw_crab2_patrol["n"] == 1 else yellow
        return blank

    run.rt.capture.side_effect = fake_capture
    run.detector.detect.side_effect = lambda frame, confidence=0.25: [crab1] if run.catches == 0 else [crab2]

    def fake_ocr(*, roi=None, frame=None):
        if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI:
            return _toast("获得了青蟹")
        return []

    run.rt.ocr.side_effect = fake_ocr
    run._patrol()
    assert run.catches == 2
    assert run.acquired == 2
    assert run.cooldown == 0.0
    assert run.reef_orbiter.orbits_started == 0


def test_tongs_equip_vision_and_ensure_tongs_equipped_9_oclock_wheel(monkeypatch, blank):
    from maapetit.agent.beachcombing import tool as tongs_tool
    from maapetit.agent.fishing_vision import ROD_ACTION_ROI, WHEEL_BADGE_ROI

    equip = tongs_tool.TongsEquipVision()
    assert equip.tongs_action_ready

    # Synthesize a frame with the white tongs HUD icon inside ROD_ACTION_ROI -> fast-path score >= 0.9!
    tpl = equip._tongs_action_templates[1]  # scale 1.00
    tongs_frame = blank.copy()
    rx, ry, _, _ = ROD_ACTION_ROI
    th, tw = tpl.shape[:2]
    region = tongs_frame[ry + 30 : ry + 30 + th, rx + 25 : rx + 25 + tw]
    region[tpl > 0] = (250, 250, 250)
    assert equip.is_tongs_equipped(tongs_frame)
    assert not equip.is_tongs_equipped(blank)

    # Full Tab radial-wheel flow: starts on blank (not equipped), opens Tab wheel with cream tongs glyph
    # at 2:40 (810, 329), template-matches it, drags right (+170, -31), releases Tab, and verifies equipped!
    cam_moves = []
    monkeypatch.setattr(
        tongs_tool,
        "relative_camera",
        lambda ctrl, dx, dy, humanize=False: (cam_moves.append((dx, dy)), True)[1],
    )
    rt = Mock(stopped=False, capture_vertical_scale=1.0)
    rt.sleep.return_value = None
    rt.move.return_value = True
    rt.click.return_value = True
    wheel_frame = blank.copy()
    # Paint cream disc + dark tongs glyph at (810, 329) + golden highlight so BOTH template match & highlight pass.
    cv2.circle(wheel_frame, (810, 329), 42, (200, 235, 245), -1)
    wtpl = equip._wheel_tongs_templates[1]  # scale 1.00
    wh, ww = wtpl.shape[:2]
    wreg = wheel_frame[329 - wh // 2 : 329 - wh // 2 + wh, 810 - ww // 2 : 810 - ww // 2 + ww]
    wreg[wtpl > 0] = (45, 55, 70)
    assert equip.find_wheel_tongs_slot(wheel_frame) is not None
    wheel_hi_frame = wheel_frame.copy()
    wheel_hi_frame[299:359, 780:840] = (30, 210, 240)
    frames = iter([blank, wheel_frame, wheel_hi_frame, tongs_frame])
    rt.capture.side_effect = lambda: next(frames)

    def fake_find_text(keywords, *, roi=None, frame=None, ignore_case=False):
        if frame is wheel_frame and roi == WHEEL_BADGE_ROI:
            return OCRHit("工具焕新", (1050, 60, 120, 30))
        if frame is wheel_hi_frame and any("赶海" in k for k in keywords):
            return OCRHit("赶海钳", (770, 270, 80, 24))
        return None

    rt.find_text.side_effect = fake_find_text
    adapter = _Input()
    adapter.controller = Mock()
    adapter.controller.post_key_down.return_value.wait.return_value.succeeded = True
    hud = Mock(tool_tab_ready=True)
    hud.is_tool_visible.return_value = True
    hud.find_wheel_rod_slot.return_value = None

    assert tongs_tool.ensure_tongs_equipped(rt, adapter, hud, equip) is True
    assert cam_moves and cam_moves[0][0] > 140 and cam_moves[0][1] < 0
    assert not adapter.held  # Tab cleanly released!


def test_fish_shadow_overlap_and_coastal_ocean_mask_filter_false_crabs(run, blank):
    # Regression (Round 21 sunset): a crab detection overlapping a fish shadow (class 13) OR sitting
    # inside coastal_seg's ocean_mask must be rejected so we never chase fish shadows in sunset water!
    fish_box = BeachDetection(13, 0.55, (140.0, 390.0, 220.0, 460.0))
    crab_on_fish = BeachDetection(1, 0.36, (150.0, 400.0, 210.0, 450.0))
    crab_in_sunset_sea = BeachDetection(1, 0.35, (710.0, 395.0, 770.0, 445.0))
    real_crab_on_shoal = BeachDetection(1, 0.50, (900.0, 420.0, 960.0, 470.0))

    ocean_m = np.zeros((720, 1280), dtype=np.uint8)
    ocean_m[350:500, 650:820] = 255
    run.last_ocean_mask = ocean_m

    filtered = run._filter_detections(
        [fish_box, crab_on_fish, crab_in_sunset_sea, real_crab_on_shoal],
        blank,
    )
    assert filtered == [real_crab_on_shoal]


def test_acquisition_gate_rejects_shells_low_conf_junk_but_preserves_lobster_candidates(run, blank):
    seg_m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    seg_m[:, 160:] = SEG_BEACH_SAND  # right half (x >= 640) is dry inland sand with zero water
    run.last_seg_mask = seg_m

    dry_shell_as_crab = BeachDetection(1, 0.33, (740.0, 320.0, 790.0, 365.0))
    dry_shell_cls4 = BeachDetection(4, 0.88, (820.0, 360.0, 870.0, 405.0))
    low_water_crab = BeachDetection(1, 0.34, (240.0, 360.0, 290.0, 405.0))
    good_water_crab = BeachDetection(1, 0.52, (320.0, 360.0, 370.0, 405.0))
    rare_langoustine = BeachDetection(5, 0.28, (400.0, 300.0, 460.0, 360.0))
    rare_clawed = BeachDetection(7, 0.27, (480.0, 300.0, 540.0, 360.0))

    run.detector.detect.return_value = [
        dry_shell_as_crab,
        dry_shell_cls4,
        low_water_crab,
        good_water_crab,
        rare_langoustine,
        rare_clawed,
    ]
    assert run._detect(blank) == [good_water_crab, rare_langoustine, rare_clawed]


def _seagrass_seg():
    # No sand. Both forward wings see the ocean, a left reef and grass labelled as shoal at the feet.
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    m[:110, :] = SEG_DEEP_OCEAN
    m[88:150, 140:180] = SEG_OTHER
    m[90:, :62] = SEG_OTHER
    m[110:140, 210:] = SEG_DEEP_OCEAN
    return SimpleNamespace(mask=m)


@pytest.mark.parametrize("obstacle", ["left", "behind", "deep"])
def test_seagrass_retreat_checks_rear_and_resumes_on_real_sand(run, blank, camera, obstacle):
    slope = _seagrass_seg()
    if obstacle == "deep":
        slope.mask[155:174, 150:170] = SEG_DEEP_OCEAN
    rock = (520, 450, 740, 710) if obstacle == "behind" else (0, 338, 252, 711)
    run.detector.detect.side_effect = [[BeachDetection(14, 0.87, rock)], [], [], []]
    run.patrol_dir = "ccw"
    run.segmenter.segment.side_effect = [slope, slope, _sand_left_seg(), _sand_left_seg()]
    run.rt.capture.side_effect = [blank] * 4 + [TaskStopped("done")]
    run._walk("forward", "right")
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert run.adapter.events[2:4] == [("up", ord("W")), ("up", ord("D"))]
    assert run.adapter.events.count(("down", ord("S"))) == (1 if obstacle == "left" else 0)
    assert run._held("forward") and run._held("left")
    assert camera.call_count == 1


def test_seagrass_recovery_rejects_open_water_and_waits_after_one_scan(run, blank, camera):
    slope = _seagrass_seg()
    assert beach.faces_seagrass_edge(slope.mask)
    assert not beach.is_beach_underfoot(slope.mask)
    assert beach.shore_recovery_hint(slope.mask, blank) is None
    assert beach.plan_sand_edge_route(slope.mask, patrol_dir="cw") is None
    run.segmenter.segment.return_value = slope
    run.rt.capture.side_effect = [blank] * 21 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("S")), ("up", ord("S"))]
    assert camera.call_count == 12
    run.rt.press_key.assert_not_called()


def test_seagrass_scan_ignores_water_hint_and_stale_sand(run, blank):
    water = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    water[55:85, 50:130] = SEG_DEEP_OCEAN
    assert beach.shore_recovery_hint(water, blank) is not None
    assert beach.shore_recovery_hint(water, blank, sand_only=True) is None
    run.segmenter.segment.return_value = _seagrass_seg()
    assert not run._probe_shore(beach.ShoreHint(900, 0.0, "沙滩"), sand_only=True)
    assert not run.adapter.events


def test_initial_look_never_walks_forward_into_inland_grass_after_full_scan(run, blank, camera):
    # Regression (Round 23): when surrounded by inland grass/trees (`SEG_OTHER`), completing a full
    # 360° `_initial_look` scan must NOT blindly hold `"forward"` into the trees!
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    run.patrol_dir = "cw"
    for _ in range(beach._MAX_INITIAL_LOOKS):
        run._initial_look(grass)
    assert not run._initial_look(grass)
    assert [c.args[1] for c in camera.call_args_list] == [-240] * 12
    assert run.heading.estimated_laps == 0
    for _ in range(beach._MAX_INITIAL_LOOKS + 1):
        run._initial_look(grass)
    assert camera.call_count == 12
    run.rt.press_key.assert_not_called()
    assert ("down", ord("W")) not in run.adapter.events


def test_scan_returns_to_best_sand_view_rechecks_and_walks_from_grass(run, blank, camera):
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    sand = grass.copy()
    sand[55:90, 100:221] = SEG_BEACH_SAND
    run.patrol_dir = "ccw"
    for step in range(12):
        run._initial_look(sand if step == 10 else grass, blank)
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=sand), _sand_left_seg()]
    run._initial_look(grass, blank)
    assert [c.args[1] for c in camera.call_args_list] == [240] * 12 + [-240, -240]
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert run.initial_looks == 0
    run.rt.press_key.assert_not_called()


def test_stale_sand_direction_cannot_authorize_a_step_and_scan_preserves_locked_direction(run, blank):
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    run.segmenter.segment.return_value = SimpleNamespace(mask=grass)
    run.patrol_dir = "cw"
    run.path_memory.record_cruising_heading()
    run.path_memory.begin_detour()
    run._initial_look(_sand_left_seg().mask, blank)
    for _ in range(11):
        run._initial_look(grass, blank)
    assert not run._initial_look(grass, blank)
    assert not run.adapter.events and run.patrol_dir == "cw"
    assert run._scan_retry_at > beach.task_time.monotonic()
    assert run.path_memory.detour_rejoin_yaw_deg() is None
    assert run.last_ocean_mask is None and run.last_seg_mask is None
    run.rt.press_key.assert_not_called()


def test_pivot_only_plan_does_not_open_map(run, blank, camera, monkeypatch):
    plan = beach.BeachRoute("ccw", "right", "deep_edge", 38.0, False, False, False, False)
    monkeypatch.setattr(beach, "plan_sand_edge_route", Mock(return_value=plan))
    run.rt.capture.side_effect = [blank] * 26 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    run.rt.press_key.assert_not_called()
    assert not run.adapter.held


def test_visible_beach_resumes_patrol_during_scan_cooldown_without_map(run, blank, camera, monkeypatch):
    from maapetit.agent.navigation import map_return

    map_nav = Mock(side_effect=AssertionError("beachcombing must not open the map"))
    monkeypatch.setattr(map_return, "return_to_coast_via_map", map_nav)
    grass = SimpleNamespace(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8))
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run.tongs = Mock(ready=True)
    run._prompt = Mock(return_value=False)
    run.rt.capture.side_effect = [blank] * 19 + [TaskStopped("resumed")]
    run.segmenter.segment.side_effect = [grass] * 17 + [_sand_left_seg()] * 2
    with pytest.raises(TaskStopped, match="resumed"):
        run.run()
    map_nav.assert_not_called()
    run.rt.press_key.assert_not_called()
    assert run._level.call_count == 1 and camera.call_count == 12
    assert run.patrol_dir == "ccw"
    assert ("down", ord("W")) in run.adapter.events
    assert not run.adapter.held


def test_loop_escape_cancels_inland_flank_on_grass(run, blank):
    run.patrol_dir = "ccw"
    edge = _sand_left_seg().mask.copy()
    edge[116:154, 90:136] = SEG_OTHER
    run.segmenter.segment.return_value = SimpleNamespace(mask=edge)
    run._escape_obstacle_loop(1.0)
    assert ("down", ord("A")) not in run.adapter.events
    assert ("down", ord("W")) not in run.adapter.events


@pytest.mark.parametrize("patrol_dir,sign", [("cw", -1), ("ccw", 1)])
@pytest.mark.parametrize("region", ["feet", "ahead"])
def test_pier_bypass_brakes_and_turns_seaward_as_soon_as_beach_ends(run, blank, camera, patrol_dir, sign, region):
    run.patrol_dir = patrol_dir
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[80:275, 360:920] = 255
    clear = np.zeros_like(pier)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=m, ocean_mask=clear) for m in (pier, clear, clear)
    ]
    edge = _sand_left_seg().mask.copy()
    if region == "feet":
        edge[133:157] = SEG_OTHER
    else:
        edge[75:130] = SEG_OTHER
    run.segmenter.segment.side_effect = [_sand_left_seg(), _sand_left_seg(), SimpleNamespace(mask=edge)]
    run.rt.capture.side_effect = [blank, blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert camera.call_args_list[-1].args[1] * sign > 0
    assert not run.adapter.held and run.pier_hits == 1
    assert beach.task_time.monotonic() < 1.0


def test_pier_occlusion_keeps_dry_flank_and_heading_until_clear(run, blank, camera):
    run.options = replace(run.options, debug=True)
    run.patrol_dir = "ccw"
    # Ramp covers boots and forward view, but there is a clear sand strip on the left.
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[160:590, 560:] = 255
    empty = np.zeros_like(pier)
    sand = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    obscured = sand.copy()
    obscured[50:158, 140:] = SEG_OTHER
    run.pier_segmenter = Mock(ready=True)
    sequence = [pier] * 5 + [empty] * 4 + [pier] * 3 + [empty] * 34
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=mask, ocean_mask=empty) for mask in sequence
    ]
    run.segmenter.segment.side_effect = [
        SimpleNamespace(mask=obscured if mask is pier else sand) for mask in sequence
    ]
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events[:3] == [("down", ord("A")), ("up", ord("A")), ("down", ord("W"))]
    assert ("down", 160) not in run.adapter.events
    assert run.pier_hits == 1 and run.initial_looks == 0
    assert sum("已沿干沙通过码头" in c.args[0] for c in run.rt.log.call_args_list) == 1
    camera.assert_not_called()


def _pier_verge():
    # A large pier roof in the upper frame, grass just under the boots and a
    # strip of sand beside the left boot leading into a wide clear lane.
    pier = np.zeros((720, 1280), dtype=np.uint8)
    pier[:266, :830] = 255
    edge = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    edge[80:132, 100:250] = SEG_BEACH_SAND
    edge[126:144, 110:140] = SEG_BEACH_SAND
    edge[80:130, 140:180] = SEG_OTHER
    return pier, edge


@pytest.mark.parametrize("patrol_dir,inland", [("cw", "D"), ("ccw", "A")])
def test_distant_pier_verge_returns_to_sand_before_diagonal_bypass(run, blank, camera, patrol_dir, inland):
    run.options = replace(run.options, debug=True)
    run.patrol_dir = patrol_dir
    pier, edge = _pier_verge()
    if patrol_dir == "ccw":
        edge, pier = edge[:, ::-1].copy(), pier[:, ::-1].copy()
    assert not beach.is_beach_underfoot(edge)
    assert not beach.pier_sand_flank(edge, pier, patrol_dir)
    empty = np.zeros_like(pier)
    sand = np.full_like(edge, SEG_BEACH_SAND)
    sequence = [(pier, edge)] * 3 + [(pier, sand)] * 4 + [(empty, sand)] * 28
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=p, ocean_mask=empty) for p, _ in sequence
    ]
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for _, m in sequence]
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events[:3] == [("down", ord("W")), ("down", ord(inland)), ("up", ord(inland))]
    assert ("down", 160) not in run.adapter.events
    assert run.pier_hits == 1 and run.initial_looks == 0
    assert any("已沿干沙通过码头" in c.args[0] for c in run.rt.log.call_args_list)
    camera.assert_not_called()


@pytest.mark.parametrize("hazard", ["timeout", "pier", "ocean", "deep", "grass"])
def test_pier_verge_probe_is_bounded_and_rechecks_near_path(run, blank, camera, hazard):
    run.patrol_dir = "cw"
    pier, edge = _pier_verge()
    wall, ocean, terrain = pier.copy(), np.zeros_like(pier), edge.copy()
    if hazard == "pier":
        wall[400:420, 530:750] = 255
    elif hazard == "ocean":
        ocean[400:510, 530:750] = 255
    elif hazard == "deep":
        terrain[103:133, 130:190] = SEG_DEEP_OCEAN
    elif hazard == "grass":
        terrain[126:] = SEG_OTHER
    clear = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    blocked = SimpleNamespace(pier_mask=wall, ocean_mask=ocean)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [clear] * 2 + [blocked] * 12
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=edge)] * 2 + [SimpleNamespace(mask=terrain)] * 12
    run.rt.capture.side_effect = [blank] * 14 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert run.pier_hits == 1 and run.initial_looks == 0
    camera.assert_not_called()


@pytest.mark.parametrize("direction,turn", [("cw", -1), ("ccw", 1)])
def test_repeated_blocked_pier_turns_to_visible_sand_without_changing_loop(run, blank, camera, direction, turn):
    run.patrol_dir = direction
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[:, 680:] = 255
    if direction == "ccw":
        pier = pier[:, ::-1].copy()
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    run.segmenter.segment.return_value = SimpleNamespace(mask=np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8))
    run.rt.capture.side_effect = [blank] * 77 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.pier_hits == 2 and run.patrol_dir == direction
    assert camera.call_count == 1 and camera.call_args.args[1] * turn > 0
    assert not run.adapter.held and ("down", ord("W")) not in run.adapter.events


def test_impassable_pier_cannot_reset_lost_route_counter_forever(run, blank):
    run.patrol_dir = "cw"
    pier, edge = _pier_verge()
    edge.fill(SEG_OTHER)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    run.segmenter.segment.return_value = SimpleNamespace(mask=edge)
    run.rt.capture.side_effect = [blank] * 4 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert not run.adapter.events
    assert run.pier_hits == 0 and run.initial_looks == 1


def test_unconfirmed_route_cannot_restart_scan_on_every_frame(run, blank, camera):
    run.options = replace(run.options, debug=True)
    grass = SimpleNamespace(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8))
    sequence = [grass] * 4 + [_sand_left_seg(), grass] * 5
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    run.segmenter.segment.side_effect = sequence
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.initial_looks == 6
    assert sum("原地环视" in c.args[0] for c in run.rt.log.call_args_list) == 1
    assert not run.adapter.held


def test_reappearing_pier_during_cooldown_cannot_trigger_a_pivot(run, blank, camera):
    run.patrol_dir = "ccw"
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[100:440, 560:] = 255
    empty = np.zeros_like(pier)
    run.pier_segmenter = Mock(ready=True)
    sand = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    run.segmenter.segment.return_value = SimpleNamespace(mask=sand)
    count = 0

    def coastal_frame(frame):
        nonlocal count
        count += 1
        mask = empty if 2 <= count <= 31 else pier
        return SimpleNamespace(pier_mask=mask, ocean_mask=empty)

    run.pier_segmenter.segment.side_effect = coastal_frame
    run.rt.capture.side_effect = [blank] * 43 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.pier_hits == 1 and not run.adapter.held
    camera.assert_not_called()


def test_no_post_catch_spin_without_a_neighbour(run, blank, camera):
    run._need_post_catch_sweep = True
    run.rt.capture.side_effect = [blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    camera.assert_not_called()
    assert run._held("forward")


def test_open_map_does_not_trigger_any_map_input_before_equipping(run, blank, monkeypatch):
    frame = blank.copy()
    assert not beach.is_map_overlay_frame(frame)
    frame[650:] = (59, 64, 65)
    cv2.line(frame, (1214, 32), (1230, 48), (220, 240, 250), 7)
    cv2.line(frame, (1230, 32), (1214, 48), (220, 240, 250), 7)
    assert beach.is_map_overlay_frame(frame)
    run.rt.capture.side_effect = [frame, frame, blank, blank]
    run.tongs_equip = Mock(tongs_action_ready=True)
    equip = Mock(return_value=True)
    monkeypatch.setattr(beach, "ensure_tongs_equipped", equip)
    with pytest.raises(beach._Abort, match="地图遮挡"):
        run._ensure_tongs()
    run.rt.press_key.assert_not_called()
    equip.assert_not_called()


def test_inland_snowman_prop_rejected_as_reef_and_post_catch_sweep_chains_offscreen_crab(run, blank, yellow, camera):
    # Regression (Round 25):
    # 1) A class-14 detection sitting on dry sand/grass (snowman/fence, 0% water) is NOT a coastal reef;
    #    a real coastal boulder in/beside water IS kept.
    seg_m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    seg_m[54:, :180] = SEG_BEACH_SAND
    seg_m[54:, 200:] = SEG_SHALLOW_SHOAL
    run.last_seg_mask = seg_m
    snowman = BeachDetection(14, 0.80, (120.0, 240.0, 340.0, 520.0))
    coastal_rock = BeachDetection(14, 0.80, (860.0, 260.0, 1040.0, 480.0))
    run._filter_detections([snowman, coastal_rock], blank, update_reefs=True)
    assert run.reefs == [coastal_rock]

    # 2) After catching crab #1 when crab #2 ran off to the LEFT side (-45°), _post_catch_sweep
    #    glances toward the sibling hint direction first, spots crab #2 immediately, and returns it!
    crab2 = target(1, x=640, y=360)
    run._sibling_hint_dir = -1.0  # crab #2 was last seen on the left!
    run.detector.detect.side_effect = [[crab2]]
    run.rt.capture.side_effect = [blank]
    found, _ = run._post_catch_sweep()
    assert found is crab2
    assert camera.call_args_list[0].args[1] < 0  # glanced LEFT first toward crab #2!


def test_escape_obstacle_loop_restores_cruise_heading_and_clears_sand_side(run, blank, camera):
    run.patrol_dir = "ccw"
    run.path_memory.record_yaw(0.0)
    run.path_memory.record_cruising_heading()
    run.path_memory.record_yaw(60.0)  # drifted +60° seaward right into a boulder
    run._escape_obstacle_loop(10.0)
    # Must turn LEFT back toward 0° cruise heading, sidestep LEFT onto dry sand, then walk forward!
    assert camera.call_args_list[0].args[1] < 0
    assert ("down", ord("A")) in run.adapter.events
    assert ("down", ord("W")) in run.adapter.events
    assert run.path_memory.loop_escapes == 1
    assert run.path_memory.detour_grace_active(beach.task_time.monotonic() + 1.5)


@pytest.mark.parametrize("width,height,vertical,horizontal", [
    (1280, 720, 1.0, 1.0), (1152, 720, 0.9, 1.0), (1680, 720, 1.0, 1280 / 1680),
])
def test_patrol_and_chase_use_runtime_viewport_on_every_frame(run, width, height, vertical, horizontal):
    controller = SimpleNamespace(
        post_screencap=Mock(return_value=Mock(succeeded=True)),
        cached_image=np.full((height, width, 3), 80, dtype=np.uint8),
    )
    context = SimpleNamespace(get_node_data={}.get, tasker=SimpleNamespace(controller=controller, stopping=False))
    run.rt = beach.Runtime(context)
    for tick in range(1, 5):
        controller.cached_image.fill(80 + tick)
        frame = run._frame()
        assert frame.shape == (720, 1280, 3) and frame[0, 0, 0] == 80 + tick
        assert run.rt.capture_vertical_scale == pytest.approx(vertical)
        assert run.rt.capture_horizontal_scale == pytest.approx(horizontal)
        assert run.network.check_and_recover.call_args.args[1] is frame
    assert controller.post_screencap.call_count == run.network.check_and_recover.call_count == 4


def test_old_draft_parameters_cannot_override_bundled_models_or_global_backend(monkeypatch):
    params = {"model_path": "outside/resources.onnx", "use_dml": True}
    assert beach._Options.parse(params) == beach._Options.parse({})
    detector, segmenter = Mock(), Mock(return_value=None)
    monkeypatch.setattr(beach, "Runtime", Mock())
    monkeypatch.setattr(beach, "get_beach_detector", detector)
    monkeypatch.setattr(beach, "get_beach_segmenter", segmenter)
    action = beach.BeachcombingAction()
    assert action.run.__wrapped__(action, Mock(), SimpleNamespace(custom_action_param=params)) is False
    detector.assert_called_once_with()
    segmenter.assert_called_once_with()


def test_network_recovery_and_vitality_stop(run, blank):
    run.network.check_and_recover.return_value = NetworkRecovered(blank, 1)
    with pytest.raises(beach._Rescan):
        run._pursue(target(1), blank)
    run.network.check_and_recover.return_value = NetworkStopped(blank)
    with pytest.raises(TaskStopped):
        run._pursue(target(1), blank)
    run.rt.ocr.return_value = [OCRHit("联机生机值已耗尽", (420, 160, 210, 24))]
    with pytest.raises(beach._Abort, match="生机值"):
        run._status(blank)


def test_safe_food_runs_only_after_releasing_inputs(run, blank, monkeypatch):
    from maapetit.agent import food_vision

    run.food.inspect.return_value = FoodStatus(True, True, True)
    run.hud.is_tool_visible.return_value = True
    eat = Mock(return_value=(True, 1, blank))
    monkeypatch.setattr(food_vision, "perform_safe_eat", eat)
    run._walk("forward")
    with pytest.raises(beach._Rescan):
        run._status(blank)
    assert not run.adapter.held
    eat.assert_called_once()


def test_lobsters_never_use_predictive_lead_or_clamp_ready_and_capture_on_prompt_only(run, blank, yellow):
    from maapetit.agent.beachcombing.species import ChaseContext, get_species_strategy

    for kind in (5, 6, 7, 8, 9, 10):
        strat = get_species_strategy(kind)
        det = target(kind, x=640, y=380)
        assert strat.lead_seconds(det, 160.0) == 0.0
        # Even with clamp_ready=True and in_catch_zone=True, NEVER catches when prompt_visible=False!
        dec = strat.decide(
            ChaseContext(
                target=det,
                prompt_visible=False,
                holding_primary=(kind in (7, 8, 9)),
                in_catch_zone=True,
                misses=0,
                was_waiting_pose=False,
                raw_distance_px=90.0,
                in_arrival=True,
                strafe_dir=None,
                clamp_ready=True,
            )
        )
        assert dec.action not in ("catch_tap", "catch_release")

    for kind in (5, 7, 8):
        strat = get_species_strategy(kind)
        start = strat.decide(ChaseContext(target(kind), False, False, False, 0, False, 450.0, False, None))
        assert start.action == "start_sneak" and start.hold_primary
        ready = strat.decide(ChaseContext(target(kind), True, True, True, 0, False, 90.0, True, None, clamp_ready=False))
        assert ready.action == "catch_release" and not ready.hold_primary


def test_beachcombing_records_shore_harvest_stats_and_finishes_session(tmp_path, run, blank, yellow):
    import json
    from maapetit.agent.harvest_stats import HarvestSessionTracker, harvest_stats_path

    tracker = HarvestSessionTracker(
        "shore",
        mode="beachcombing",
        root=tmp_path,
        min_flush_interval_s=0.0,
    )
    run._harvest_stats = tracker
    run.options = beach._Options(max_catches=1, record_harvest=True, contour_patrol=False)
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    crab = target(1, x=640, y=360)
    run.detector.detect.return_value = [crab]
    run.rt.capture.side_effect = lambda: yellow if run.taps == 0 else blank

    def fake_ocr(*, roi=None, frame=None):
        if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI:
            return _toast("获得了草莓蟹的焕彩个体 x1")
        return []

    run.rt.ocr.side_effect = fake_ocr
    assert run.run() is True
    ledger_path = harvest_stats_path(tmp_path, "default")
    assert ledger_path.is_file()
    doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    shore = doc["kinds"]["shore"]
    assert shore["totals"]["total_catches"] == 1
    assert shore["totals"]["total_purple_catches"] == 1
    assert shore["totals"]["total_radiant_catches"] == 1
    assert shore["totals"]["species"]["草莓蟹"]["count"] == 1
    day_doc = next(iter(shore["days"].values()))
    assert day_doc["sessions"][0]["mode"] == "beachcombing"
    assert day_doc["sessions"][0]["status"] == "completed"


def test_fishing_contour_is_the_default_route():
    assert beach._Options.parse({}).contour_patrol
    assert beach._Options().contour_patrol
    assert not beach._Options.parse({"contour_patrol": False}).contour_patrol


def test_survey_only_counts_confirmed_motion_and_ignores_gaps():
    clock = beach.SurveyClock()
    clock.observe(8.0, 10)
    clock.since = 10
    clock.observe(10.4, 0)
    assert clock.elapsed == 0
    for i in range(20):
        clock.since = 11 + i
        clock.observe(11.25 + i, 8.5)
    assert clock.due and clock.elapsed == 5.0


@pytest.mark.parametrize(("side", "sign"), [("left", -1), ("right", 1)])
def test_contour_empty_survey_brakes_and_restores_heading(run, blank, camera, side, sign):
    run._walk("forward")
    run._pursue = Mock()
    assert not run._survey_shoal(side, None)
    assert not run.adapter.held and not run.adapter.buttons
    turns = [call.args[1] for call in camera.call_args_list]
    assert turns[:4] == [0] * 4
    assert turns[4:-5] == [-sign * 270] * 5
    assert sum(call.args[2] for call in camera.call_args_list[:4]) == -beach._LEVEL_DY
    assert sum(turns) == 0
    assert run.heading.patrol_yaw_deg == 0
    assert run.detector.detect.call_count == 6
    run.segmenter.segment.assert_not_called()
    assert 1.2 <= beach.task_time.monotonic() <= 1.6
    run._pursue.assert_not_called()


@pytest.mark.parametrize("matched", [True, False])
def test_contour_survey_ignores_old_box_and_confirms_edge_hits(run, blank, camera, matched):
    run._pursue = Mock()
    hits = iter([[target(1, 1235)], [target(1, 1220)] if matched else []])
    run.detector.detect.side_effect = lambda *args, **kwargs: next(hits, [])
    run.last_ocean_mask = np.full((720, 1280), 255, np.uint8)
    assert run._survey_shoal("right", target(2, 896)) == matched
    if matched:
        assert run._pursue.call_args.args[0].center == (1220, 360)
        assert run.heading.total_yaw_deg == 0  # confirmed straight ahead
    else:
        run._pursue.assert_not_called()
        assert run.heading.total_yaw_deg == pytest.approx(0)


def test_contour_survey_stops_on_popup(run, blank):
    run._blocked = Mock(return_value=True)
    run._walk("forward")
    with pytest.raises(beach._Abort):
        run._survey_shoal("left", None)
    assert not run.adapter.held
    run.detector.detect.assert_not_called()


@pytest.mark.parametrize("pier_present", [False, True])
def test_contour_tracks_open_water_like_fishing_even_on_a_wide_shoal(run, blank, monkeypatch, pier_present):
    from maapetit.agent.action import coastal_fishing as fishing

    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 960:] = 255
    pier = np.zeros_like(ocean)
    if pier_present:
        pier[35:135, 400:] = 255
    run.options = beach._Options.parse({"patrol_only": True, "patrol_direction": "ccw"})
    run._segment = Mock(side_effect=AssertionError("beach_seg must not choose the patrol lane"))
    run._return_to_sand = Mock(side_effect=AssertionError("no dry sand waypoint"))
    run._contour_frame = Mock(side_effect=[blank, blank, TaskStopped("end")])
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kwargs: (ocean, pier))
    trace = Mock(wraps=beach.plan_coastal_contour_2d)
    monkeypatch.setattr(beach, "plan_coastal_contour_2d", trace)
    with pytest.raises(TaskStopped):
        run.run()
    water, side = trace.call_args.args
    assert np.array_equal(water, fishing.extend_ocean_with_surf(blank, ocean, pier_mask=pier))
    assert side == "right"
    opts = trace.call_args.kwargs
    assert opts["pier_mask"] is (pier if pier_present else None)
    assert opts["desired_offset_px"] == 55.0
    assert opts["pier_extra_pad_px"] == 52.0 and opts["allow_pier_only"]
    assert opts["preview_px"] == 280 and opts["lookahead_px"] == (135 if pier_present else 165)
    assert beach.fishing_contour_options is fishing.fishing_contour_options
    assert beach.contour_2d_steer_step is fishing._contour_2d_steer_step
    assert beach.should_contour_2d_sprint is fishing._should_contour_2d_sprint
    if not pier_present:
        assert fishing.plan_coastal_contour_2d(water, side, **opts).bearing_deg > 30


def test_contour_patrol_only_skips_hint_and_survey(run, blank, monkeypatch):
    run.options = beach._Options(patrol_only=True, contour_patrol=True, record_harvest=False)
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 725:] = 255
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kwargs: (ocean, None))
    monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kwargs: 12.0)
    monkeypatch.setattr(beach.StaticStallDetector, "stalled", lambda *args, **kwargs: False)
    run._survey_shoal = Mock()
    run._status = Mock()
    run._segment = Mock(return_value=None)
    run._contour_frame = Mock(side_effect=[blank] * 120 + [TaskStopped("stop")])
    with pytest.raises(TaskStopped):
        run.run()
    assert run.side == "right" and not run.adapter.held
    run._survey_shoal.assert_not_called()
    run.detector.detect.assert_not_called()


@pytest.mark.parametrize("motion", [0.0, 10.0])
def test_contour_clock_includes_inference_while_walking_only(run, blank, motion, monkeypatch):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 725:] = 255
    run.options = beach._Options(contour_patrol=True, record_harvest=False)
    monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kwargs: motion)
    monkeypatch.setattr(beach.StaticStallDetector, "stalled", lambda *args, **kwargs: False)
    def slow_coastal_scene(*args, **kwargs):
        run.rt.sleep(0.16)
        return ocean, None

    monkeypatch.setattr(beach, "segment_coastal_scene", slow_coastal_scene)
    run._segment = Mock(side_effect=AssertionError("no beach segmentation while cruising"))
    run._status = Mock()
    run._contour_frame = Mock(side_effect=[blank] * 33 + [TaskStopped("end")])
    run._survey_shoal = Mock(side_effect=TaskStopped("survey"))
    run._ensure_tongs = Mock(return_value=True)
    with pytest.raises(TaskStopped):
        run.run()
    if motion:
        run._survey_shoal.assert_called_once_with("right", None)
        assert 5.0 < beach.task_time.monotonic() < 6.5
    else:
        run._survey_shoal.assert_not_called()
    assert not run.adapter.held


def test_fish_shadow_cannot_start_a_survey_chase(run, blank):
    run._pursue = Mock()
    run.detector.detect.return_value = [target(13, 865), target(1, 865)]
    assert not run._survey_shoal("right", None)
    run._pursue.assert_not_called()


def test_wet_chase_rejoins_fishing_contour_without_dry_sand(run, blank):
    run.options = beach._Options.parse({})
    run.patrol_dir = "ccw"
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8))
    run._return_to_sand = Mock(side_effect=AssertionError("must not seek a dry waypoint"))
    run._approach = Mock(return_value=None)
    run._confirm = Mock(return_value=None)
    for _ in range(4):
        run._chase_ground(blank)
    run._pursue(target(1), blank)
    run._contour_view = Mock()
    run._contour_rejoin()
    assert not run.sand_return.pending and run.side == "right"
    run._contour_view.assert_called_once_with(0, down=True)
    run._return_to_sand.assert_not_called()


def test_contour_horizon_probe_checks_pier_and_stops_on_reacquisition(run, blank):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:90, :] = 255
    assert not run._probe_outer_water(ocean, np.full_like(ocean, 255))
    run.last_ocean_mask = np.full_like(ocean, 255)
    run._coastal_masks = Mock(return_value=None)
    assert run._probe_outer_water(ocean, None)
    assert not run.adapter.held and run._coastal_masks.call_count == 1


@pytest.mark.parametrize("appears_at", [1, 3, 6])
def test_shoal_survey_pursues_on_confirmation_at_each_heading(run, blank, appears_at):
    run._walk("forward")
    run._pursue = Mock()
    frames = [blank.copy() for _ in range(7)]
    run.rt.capture.side_effect = frames

    def detect(frame, **kwargs):
        assert not run.adapter.held
        run.rt.sleep(0.16)
        return [target(1, 525)] if frame is frames[appears_at - 1] else []

    run.detector.detect.side_effect = detect
    assert run._survey_shoal("right", None)
    assert run.rt.capture.call_count == appears_at
    run._pursue.assert_called_once()
    assert run._pursue.call_args.args[1] is frames[appears_at - 1]
    assert run.heading.total_yaw_deg == -18.0 * (appears_at - 1)


def test_shoal_survey_confirms_edge_hit_at_deadline_once(run, blank):
    run._pursue = Mock()

    def detect(frame, **kwargs):
        run.rt.sleep(0.30)
        return [target(1, 1235)] if run.detector.detect.call_count >= 4 else []

    run.detector.detect.side_effect = detect
    assert run._survey_shoal("right", None)
    assert run.detector.detect.call_count == 5
    run._pursue.assert_called_once()


def test_shoal_survey_respects_stop_during_longer_look(run, blank):
    run._walk("forward")
    run.rt.capture.side_effect = [blank] * 3 + [TaskStopped("cancelled")]
    run._pursue = Mock()
    with pytest.raises(TaskStopped, match="cancelled"):
        run._survey_shoal("right", None)
    assert not run.adapter.held and not run.adapter.buttons
    run._pursue.assert_not_called()


@pytest.mark.parametrize("side,sign", [("right", -1), ("left", 1)])
def test_new_harvest_sweeps_one_ring_without_walking_or_rejoining_early(run, blank, camera, side, sign):
    run.options = replace(run.options, max_catches=3, contour_patrol=True)
    run.catches = 1
    run._walk("forward")

    def detect(frame, **kwargs):
        assert not run.adapter.held and not run.adapter.buttons
        run.rt.sleep(0.135)
        return []

    run.detector.detect.side_effect = detect
    run._scan_after_harvest(side, 0)
    assert [c.args[1:] for c in camera.call_args_list] == [(sign * 675, 0)] * 8
    assert 1.0 <= beach.task_time.monotonic() <= 2.0
    assert run.heading.total_yaw_deg == sign * 360
    assert run.heading.patrol_yaw_deg == 0
    assert run.detector.detect.call_count == 8
    run.rt.log.assert_not_called()


@pytest.mark.parametrize("confirmed,maximum,expected_views", [(False, 3, 0), (True, 1, 0), (True, 3, 8)])
def test_only_confirmed_catch_below_limit_earns_a_scan(run, yellow, confirmed, maximum, expected_views):
    run.options = replace(run.options, max_catches=maximum, contour_patrol=True)
    run._approach = Mock(return_value=yellow)
    run._confirm = Mock(return_value="海胆" if confirmed else None)
    run._pursue(target(3), yellow)
    run._scan_after_harvest("right", 0)
    assert run.catches == int(confirmed)
    assert run.detector.detect.call_count == expected_views


def test_ring_stops_on_target_and_repeats_only_for_a_new_harvest(run, blank):
    run.options = replace(run.options, max_catches=5, contour_patrol=True)
    run.catches = 1
    run.detector.detect.side_effect = [[], [target(10)], [target(2)]]

    def pursue(hit, frame, **kwargs):
        if hit.class_id == 10:
            run.catches += 1

    run._pursue = Mock(side_effect=pursue)
    run._scan_after_harvest("right", 0)
    assert [c.args[0].class_id for c in run._pursue.call_args_list] == [10, 2]
    assert run.catches == 2
    assert run.detector.detect.call_count == 3
    assert run.segmenter.segment.call_count == 2
    assert run.heading.total_yaw_deg == -135


def test_ring_aborts_on_popup_without_input_or_chase(run, blank):
    run.options = replace(run.options, max_catches=3, contour_patrol=True)
    run.catches = 1
    run._blocked.side_effect = [False, True]
    run._pursue = Mock()
    with pytest.raises(beach._Abort):
        run._scan_after_harvest("right", 0)
    assert not run.adapter.held and not run.adapter.buttons
    run._pursue.assert_not_called()


@pytest.mark.parametrize("fault,expected", [(TaskStopped("stop"), "stopped"), (RuntimeError("boom"), "interrupted")])
def test_run_reports_exit_even_before_first_catch_and_recognizes_incomplete_run(run, tmp_path, fault, expected):
    run.summary_path = tmp_path / "summary.json"
    beach.write_json(run.summary_path, {"status": "running", "catches": 7})
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run._patrol = Mock(side_effect=fault)
    with pytest.raises(type(fault)):
        run.run()
    messages = [c.args[0] for c in run.rt.log.call_args_list]
    assert len(messages) == 2 and "7 只" in messages[0] and "收获 0 只" in messages[1]
    assert run.rt.log.call_args.kwargs["after_stop"]
    data = beach.read_json(run.summary_path)
    assert data["status"] == expected and data["catches"] == 0
    assert ("手动停止" if expected == "stopped" else "RuntimeError") in data["reason"]


@pytest.mark.parametrize("direction,side,sign", [("ccw", "right", 1), ("cw", "left", -1)])
def test_wide_shoal_rejoin_uses_level_view_before_giving_up(run, blank, camera, monkeypatch, direction, side, sign):
    run.options = beach._Options.parse({"patrol_only": True, "patrol_direction": direction})
    run.patrol_dir = direction
    run.catches = 4
    shoal = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    run._segment = Mock(return_value=shoal)
    run._sync_sprint = Mock()
    run._return_to_sand = Mock(side_effect=AssertionError("no dry sand detour"))
    water = np.zeros((720, 1280), np.uint8)
    level = water.copy()
    level[170:320, 110:1170] = 255
    edge = water.copy()
    edge[:, 900:] = 255
    if side == "left":
        edge = np.fliplr(edge).copy()
    saw_level = 0
    advanced = False
    planned = False

    def scene(frame, **kwargs):
        nonlocal saw_level, advanced
        last_pitch = next((c.args[2] for c in reversed(camera.call_args_list) if c.args[2]), 0)
        if last_pitch < 0:
            assert not run._held("forward")
            saw_level += 1
            return (level if saw_level > 1 else water), None
        if run._held("forward"):
            assert saw_level >= 3
            advanced = True
        return (edge if advanced else water), None

    def plan(mask, ocean_side, **opts):
        nonlocal planned
        assert advanced and ocean_side == side and np.array_equal(mask, edge)
        planned = True
        return SimpleNamespace(bearing_deg=0.0, preview_bearing_deg=0.0, dist_to_lane_px=0.0)

    def frame():
        if planned and run._held("forward"):
            raise TaskStopped("resumed")
        return blank

    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda _f, ocean, **kw: ocean)
    monkeypatch.setattr(beach, "plan_coastal_contour_2d", plan)
    run._contour_frame = Mock(side_effect=frame)
    with pytest.raises(TaskStopped, match="resumed"):
        run._contour_patrol()
    assert run.side == side and run.catches == 4
    turns = [c.args[1] for c in camera.call_args_list if c.args[1]]
    assert turns and all(dx * sign > 0 for dx in turns)
    assert not run.sand_return.pending


@pytest.mark.parametrize("obstacle", ["sky", "top", "inland", "rock", "pier", "flash", "side"])
def test_level_water_rejects_false_or_blocked_bearings(run, blank, monkeypatch, camera, obstacle):
    mask = np.zeros((720, 1280), np.uint8)
    mask[170:330, 150:1130] = 255
    pier = np.zeros_like(mask)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    if obstacle == "sky":
        blank[mask > 0] = (248, 214, 165)
    elif obstacle == "top":
        mask[185:] = 0
    elif obstacle == "inland":
        ground[:] = SEG_OTHER
    elif obstacle == "rock":
        run.detector.detect.return_value = [target(14, 620, 290)]
    elif obstacle == "pier":
        pier[250:380, 690:735] = 255
    elif obstacle == "side":
        mask[:, :820] = 0
    run._segment = Mock(return_value=ground)
    run._contour_frame = Mock(return_value=blank)

    def scene(frame, **kwargs):
        if obstacle == "flash" and run._contour_frame.call_count > 1:
            return np.zeros_like(mask), pier
        return mask, pier

    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    assert not run._find_outer_water(beach.CoastalAdaptiveTracker(), "right")
    assert run._contour_frame.call_count in (12, 13)
    assert sum(c.args[1] for c in camera.call_args_list) == 11 * 450
    assert camera.call_args.args[2] > 0
    assert not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("obstacle", ["deep", "inland", "reef", "pier", "still", "cancel", "time"])
def test_rejoin_probe_stops_on_unsafe_ground_or_stall(run, blank, monkeypatch, obstacle):
    water = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(water)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    run._segment = Mock(return_value=ground)
    run._walk = Mock(wraps=run._walk)
    run._contour_frame = Mock(return_value=blank)
    if obstacle == "pier":
        pier[300:400, 600:680] = 255
    elif obstacle == "deep":
        ground[65:98, 135:185] = SEG_DEEP_OCEAN
    elif obstacle == "inland":
        ground[:] = SEG_BEACH_SAND
    elif obstacle == "reef":
        run.detector.detect.return_value = [target(14, 560, 350)]
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (water, pier))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: water)
    if obstacle == "time":
        monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kw: 12.0)
    if obstacle == "cancel":
        run._contour_frame.side_effect = [blank, TaskStopped("cancel")]
        with pytest.raises(TaskStopped, match="cancel"):
            run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right")
    else:
        run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right")
    if obstacle == "still":
        assert 0.8 <= beach.task_time.monotonic() <= 1.0
    elif obstacle == "time":
        assert 3.5 <= beach.task_time.monotonic() < 3.7
    elif obstacle != "cancel":
        assert not any(c.args for c in run._walk.call_args_list)
    assert not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("side,correction", [("right", -675), ("left", 675)])
def test_rejoin_probe_turns_out_of_frontal_water_to_preserve_direction(run, blank, monkeypatch, camera, side, correction):
    water = np.zeros((720, 1280), np.uint8)
    water[180:400, 510:780] = 255
    run._contour_frame = Mock(return_value=blank)
    run._walk = Mock(wraps=run._walk)
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (water, None))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: water)
    run._approach_outer_edge(beach.CoastalAdaptiveTracker(), side)
    assert not any(c.args for c in run._walk.call_args_list)
    assert [c.args[1] for c in camera.call_args_list] == [correction]


@pytest.mark.parametrize("view", ["open", "sky", "inland", "rock", "edge", "sand", "ridge", "pier"])
def test_level_water_far_strip_above_seagrass(run, blank, view):
    # Wide grass flats can leave only y=40..100 of dark open sea in a level view.
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[30:130, 180:1100] = 255
    blank[42:100, 180:1100] = (185, 125, 16)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    ground[:25] = SEG_OTHER
    if view == "sky":
        blank[30:130] = (250, 190, 100)
    elif view == "inland":
        ground[:] = SEG_OTHER
    elif view == "rock":
        ocean[:, 530:] = 0
    elif view == "edge":
        ocean[:, :565] = 0
    elif view == "sand":
        blank[30:130] = (168, 110, 188)
    elif view == "ridge":
        ground[31:46] = SEG_BEACH_SAND
    pier = np.zeros_like(ocean)
    if view == "pier":
        pier[80:120, 545:650] = 255
    assert beach.level_water_ahead(blank, ocean, pier, ground) is (view == "open")


@pytest.mark.parametrize("misses", [1, 4, 11])
def test_spiny_lobster_uses_tongs_prompt_even_when_reef_blocks_realign(run, blank, misses):
    lobster = target(10, 582, 310)
    cue = _with_tool_icon(blank, x=620, y=128)
    run.rt.capture.side_effect = [blank] * (misses - 1) + [cue, TaskStopped("missed prompt")]
    run._face_approach_line = Mock(return_value=None)
    run._search_lane_clear = Mock(return_value=False)
    assert run._approach(lobster, blank) is cue
    assert run.rt.capture.call_count == misses
    assert_single_release(run)


@pytest.mark.parametrize("phase", ["straight", "turn", "pier", "lost", "level", "approach", "probe"])
def test_contour_spots_target_during_navigation(run, blank, monkeypatch, phase):
    run.options = beach._Options(max_catches=1, patrol_direction="ccw", record_harvest=False)
    run.patrol_dir = "ccw"
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 850:] = 255
    empty = np.zeros_like(ocean)
    horizon = empty.copy()
    horizon[:90] = 255
    pier = empty.copy()
    pier[35:135, 400:] = 255
    patch = target(1, 465, 260)
    run._status = Mock()
    run._sync_sprint = Mock()
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    run._coastal_masks = Mock(return_value=None)
    run._contour_view = Mock()
    run._contour_frame = Mock(side_effect=[blank] * 12 + [TaskStopped("missed target")])
    run._survey_shoal = Mock(return_value=True)
    run._pursue = Mock()
    run._scan_after_harvest = Mock(side_effect=TaskStopped("chased"))

    def scene(frame, **kw):
        if phase == "probe":
            return horizon, None
        if phase in ("level", "approach", "lost"):
            return empty, None
        return ocean, pier if phase == "pier" else None

    def detect(frame, **kw):
        raised = not run._contour_view.call_args.kwargs["down"]
        if phase == "level":
            return [patch] if raised else []
        if phase == "approach":
            return [patch] if run._contour_view.call_count >= 3 else []
        if phase == "probe":
            return [patch] if run._held("forward") else []
        if phase == "straight":
            return [patch] if run.detector.detect.call_count == 2 else []
        return [patch]

    run.detector.detect.side_effect = detect
    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda f, sea, **kw: sea)
    monkeypatch.setattr(beach, "level_water_ahead", lambda *args: True)
    monkeypatch.setattr(beach, "contour_2d_steer_step", lambda *args: (phase == "turn", 0, 0))
    with pytest.raises(TaskStopped, match="chased"):
        run._contour_patrol()
    assert not run.adapter.held
    if phase == "level":
        run._pursue.assert_called_once_with(patch, blank, status_due=True)
        run._survey_shoal.assert_not_called()
    else:
        run._survey_shoal.assert_called_once_with("right", patch)
    if phase == "straight":
        assert run._contour_frame.call_count == 3


def test_route_sighting_requires_consistency_and_pauses_only_the_rejected_hint(run, blank):
    crab = replace(target(1, 460, 250), confidence=0.66)
    run.detector.detect.return_value = [crab, target(14, 600, 300)]
    assert run._watch_route(blank, None, None, check_reefs=True) == (None, True)
    sight, blocked = run._watch_route(blank, None, None, check_reefs=True)
    assert blocked and sight.target == crab and run.detector.detect.call_count == 2
    run._empty_hint, run._route_hint_after = crab, 1.5
    run.detector.detect.return_value = [target(1, 457, 249), target(0, 800, 230)]
    assert run._watch_route(blank, None, None)[0].target.class_id == 0


@pytest.mark.parametrize("obstacle", ["pier", "fish", "ocean", "player"])
def test_route_rejects_hazards_even_with_a_confident_box(run, blank, obstacle):
    ocean = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(ocean)
    hits = [target(1, 380, 250)]
    if obstacle == "pier":
        pier[315:355, 490:530] = 255
    elif obstacle == "ocean":
        ocean[:, :440] = 255
    elif obstacle == "fish":
        hits.append(target(13, 390, 250))
    else:
        hits = [target(1, 640, 420)]
    run.detector.detect.return_value = hits
    for _ in range(2):
        assert run._watch_route(blank, ocean, pier) == (None, False)


@pytest.mark.parametrize("kind, x, clear, steps", [(6, 640, True, 2), (6, 400, True, 0), (6, 640, False, 0), (9, 640, True, 0), (9, 640, False, 0)])
def test_langoustine_stalled_three_seconds_advances_one_step_only(run, blank, yellow, kind, x, clear, steps):
    waiting = target(kind, x, 295)
    safe = target(5 if kind == 6 else 7, x, 309)
    run._search_lane_clear = Mock(return_value=clear)
    sleep = run.rt.sleep.side_effect
    advances = []

    def wait(seconds):
        if run._held("forward"):
            assert run._held("primary_action") and 0 < seconds <= 0.12
            advances.append(beach.task_time.monotonic())
        sleep(seconds)

    def capture():
        assert not run.adapter.held and run._held("primary_action")
        sleep(0.5)
        return blank if run.rt.capture.call_count < 15 else yellow

    run.rt.sleep.side_effect = wait
    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[waiting]] * 14 + [[safe]] * 3
    assert run._approach(waiting, blank) is yellow
    assert len(advances) == steps
    if steps:
        assert 3 <= advances[0] < 3.6 and 3 <= advances[1] - advances[0] < 3.7
    assert_single_release(run)


def test_langoustine_flickering_to_raised_at_same_spot_never_changes_species(run, blank, yellow):
    lang = target(5, 635, 295)
    raised = target(9, 639, 295)
    run.rt.capture.side_effect = [blank, yellow, TaskStopped("stuck waiting for wrong species")]
    run.detector.detect.side_effect = [[raised], [lang]]
    assert run._approach(lang, blank) is yellow
    assert run._last_approach_target.class_id == 5
    assert not any(event[1] == ord("W") for event in run.adapter.events)
    assert_single_release(run)


def test_langoustine_late_prompt_preempts_due_step(run, blank, yellow):
    run._search_lane_clear = Mock(return_value=True)

    def capture():
        run.rt.sleep(3.2)
        return yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.return_value = [target(5, y=300)]
    assert run._approach(target(6, y=296), blank) is yellow
    run._search_lane_clear.assert_not_called()
    assert_single_release(run)


@pytest.mark.parametrize("lost", [False, True])
def test_langoustine_checks_yellow_immediately_after_the_step(run, blank, yellow, lost):
    waiting = target(6, 630, 301)
    run._search_lane_clear = Mock(return_value=True)
    def capture():
        assert run._held("primary_action") and not run._held("forward")
        if run.rt.capture.call_count == 1:
            run.rt.sleep(3.2)
            return blank
        if run.rt.capture.call_count == 2:
            return yellow
        raise TaskStopped("missed post-step cue")

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[waiting], [] if lost else [waiting]]
    assert run._approach(waiting, blank) is yellow
    assert run.adapter.events == [("down", 0), ("down", ord("W")), ("up", ord("W")), ("up", 0)]
    assert_single_release(run)
