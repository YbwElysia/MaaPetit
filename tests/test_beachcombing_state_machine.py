"""Offline beachcombing state machine regressions. No controller or live game is opened."""
from __future__ import annotations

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


@pytest.fixture
def yellow(blank):
    template = RESOURCE / "image" / "exploration" / "tongs_catch_icon.png"
    rgba = cv2.imdecode(np.fromfile(str(template), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    h, w = rgba.shape[:2]
    frame = blank.copy()
    region = frame[280:280 + h, 620:620 + w]
    alpha = rgba[:, :, 3:4] / 255
    region[:] = rgba[:, :, :3] * alpha + region * (1 - alpha)
    return frame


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
    segmenter = Mock()
    segmenter.segment.return_value = _sand_left_seg()
    food, dialogue = Mock(), Mock()
    food.inspect.return_value = FoodStatus(True, False, True)
    dialogue.detect.return_value = None
    monkeypatch.setattr(beach, "FoodVision", Mock(return_value=food))
    monkeypatch.setattr(beach, "DialogueDetector", Mock(return_value=dialogue))
    monkeypatch.setattr(beach, "FishingVision", Mock())
    session = beach._BeachRun(
        rt, detector, segmenter, beach._Options(max_catches=1, record_harvest=False), network,
    )
    session._blocked = Mock(return_value=False)
    return session


def test_raised_claws_brake_keep_primary_and_require_new_yellow_frame(run, blank, yellow):
    adapter = run.adapter
    run._walk("forward", "left")
    run._set("primary_action", True)
    captured = []

    def capture():
        captured.append((set(adapter.held), set(adapter.buttons)))
        return [yellow, blank, yellow][len(captured) - 1]

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[target(9)], [target(8)], [target(7)]]
    assert run._approach(target(9), yellow) is yellow
    assert captured == [(set(), {0})] * 3
    assert adapter.events.count(("down", 0)) == 1
    assert adapter.events.count(("up", 0)) == 1
    assert adapter.events[-1] == ("up", 0)
    assert not adapter.buttons and not adapter.held
    run.rt.press_key.assert_not_called()


def test_front_sneaks_through_detection_gap_and_never_taps_on_release(run, blank, yellow):
    run.adapter.bindings = GameKeys(values={"primary_action": "MouseRight"})
    run.rt.capture.side_effect = [blank, blank, yellow, yellow]
    run.detector.detect.side_effect = [[target(8)], [target(0)], [target(9)], [target(7)]]
    assert run._approach(target(8), blank) is yellow
    assert run.adapter.events == [("down", 1), ("down", ord("W")), ("up", ord("W")), ("up", 1)]
    run.rt.press_key.assert_not_called()


def test_langoustine_front_stops_until_side_pose(run, yellow):
    run._walk("forward", "right")
    run.rt.capture.return_value = yellow
    run.detector.detect.side_effect = [[target(6)], [target(5)]]
    assert run._approach(target(6), yellow) is yellow
    assert run.rt.capture.call_count == 2
    assert run.adapter.events[-2:] == [("up", ord("W")), ("up", ord("D"))]
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


@pytest.mark.parametrize("kind", range(5))
def test_direct_prompt_uses_one_click_and_unconfirmed_reward_does_not_count(run, yellow, kind):
    run._pursue(target(kind), yellow)
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)
    assert not run.adapter.events
    assert run.catches == 0 and beach.task_time.monotonic() >= beach._CONFIRM_TIMEOUT


@pytest.mark.parametrize("kind", [0, 5])
def test_close_box_without_button_cannot_trigger_a_click(run, blank, kind):
    run._confirm = Mock()
    run._pursue(target(kind, y=460), blank)
    run.rt.press_key.assert_not_called()
    run._confirm.assert_not_called()
    assert run.missed == beach._MAX_MISSES


@pytest.mark.parametrize("kind", [6, 9])
def test_blocking_pose_timeout_only_releases_for_cleanup(run, yellow, kind):
    run.rt.capture.return_value = yellow
    run.detector.detect.return_value = [target(kind)]
    run._confirm = Mock()
    run._pursue(target(kind), yellow)
    assert run.adapter.events == ([("down", 0), ("cleanup", 0)] if kind == 9 else [])
    assert run.catches == 0 and run.cooldown > beach.task_time.monotonic()
    run._confirm.assert_not_called()
    run.rt.press_key.assert_not_called()


def test_raised_pose_survives_yellow_during_detection_loss_until_clear_pose(run, yellow):
    run.rt.capture.return_value = yellow
    run.detector.detect.side_effect = [[], [], [target(9)], [], [target(7)]]
    assert run._approach(target(9), yellow) is yellow
    assert run.rt.capture.call_count == 5
    assert run.adapter.events == [("down", 0), ("up", 0)]
    run.rt.press_key.assert_not_called()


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
    assert run.catches == 1 and run.matched == 5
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


def test_options_parse_patrol_direction_and_ignore_fish_and_spiny_lobster(run, blank):
    assert beach._Options.parse({}).patrol_direction == "auto"
    opts = beach._Options.parse({"patrol_direction": "cw", "max_catches": "50", "confidence": 0.3})
    assert opts.patrol_direction == "cw" and opts.max_catches == 50 and opts.confidence == 0.3
    with pytest.raises(ValueError):
        beach._Options.parse({"patrol_direction": "invalid"})
    run.detector.detect.return_value = [target(i, x=100 + 65 * i) for i in range(15)]
    # All mode catches 0..9 only (strictly ignores 10 spiny lobster, 13 fish shadow, 14 reef rock).
    assert [d.class_id for d in run._detect(blank)] == list(range(10))


def test_patrol_locks_sand_edge_direction_and_sprints_continuously(run, blank, camera):
    # FSM sprint hysteresis waits >= 0.25s of steady forward cruise before toggling LShift (no jitter on tick 1!).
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
    assert get_species_strategy(5).priority_tier < get_species_strategy(7).priority_tier < get_species_strategy(1).priority_tier

    # While chasing a far crab (1), a higher-priority langoustine (5) appears -> preempts immediately!
    crab = target(1, x=640, y=180)
    lang = target(5, x=720, y=240)
    run.detector.detect.side_effect = [[crab, lang], [lang]]
    run.rt.capture.side_effect = [blank, yellow]
    assert run._approach(crab, blank, prompt=False) is yellow
    assert run.taps == 1 and run.releases == 0


def test_patrol_scans_in_place_when_all_blocked_then_starts_walking(run, blank, camera):
    blocked = BeachSegResult(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8), sand_px=0, shoal_px=0, deep_px=0)
    run.segmenter.segment.side_effect = [blocked, blocked, _sand_left_seg()]
    run.rt.capture.side_effect = [blank, blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert [c.args[1] for c in camera.call_args_list[:2]] == [-256, -256]
    assert run.patrol_dir == "ccw" and run._held("forward")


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
    assert run._yaw_scale == beach.map_return.YAW_PX_PER_DEG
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


def test_held_sneak_lobster_never_abandoned_to_distant_crab_on_brief_occlusion(run, blank, yellow):
    # Regression (Round 17 f=472->475): while holding MouseLeft on a raised clawed lobster (9),
    # 3 frames of occlusion with a distant crab (1) on screen must NOT switch to the crab;
    # when the yellow prompt appears on frame 5, releasing LMB catches the lobster cleanly!
    distant_crab = target(1, x=450, y=60)
    run.rt.capture.side_effect = [blank, blank, blank, blank, yellow]
    run.detector.detect.side_effect = [
        [distant_crab], [distant_crab], [distant_crab], [distant_crab], [target(7, x=524, y=321)],
    ]
    assert run._approach(target(9, x=524, y=321), blank) is yellow
    assert run.releases == 1 and run.taps == 0
    assert not run._held("primary_action")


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
    # Regression (Round 19): after catching crab #1, zero blind cooldown & cleared stale reefs so
    # crab #2 right next to the player is locked immediately on the next patrol frame!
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


def test_acquisition_gate_rejects_dry_sand_shells_and_low_conf_junk_while_keeping_lobsters(run, blank):
    # Regression (Round 23): decorative beach shells on dry sand (class 4 or misread low-conf class 1)
    # must be rejected, while rare langoustines (5..6) & clawed lobsters (7..9) stay sensitive at 0.25!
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


def test_initial_look_never_walks_forward_into_inland_grass_after_full_scan(run, blank, camera):
    # Regression (Round 23): when surrounded by inland grass/trees (`SEG_OTHER`), completing a full
    # 360° `_initial_look` scan must NOT blindly hold `"forward"` into the trees!
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    run.patrol_dir = "cw"
    for _ in range(beach._MAX_INITIAL_LOOKS + 1):
        run._initial_look(grass)
    assert ("down", ord("W")) not in run.adapter.events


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


def test_network_recovery_and_vitality_stop(run, blank):
    run.network.check_and_recover.return_value = NetworkRecovered(blank, 1)
    with pytest.raises(beach._Rescan):
        run._pursue(target(9), blank)
    run.network.check_and_recover.return_value = NetworkStopped(blank)
    with pytest.raises(TaskStopped):
        run._pursue(target(9), blank)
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

    for kind in (5, 6, 7, 8, 9):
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

    # Langoustine (5) and Clawed Lobster (7, holding LMB) capture ONLY once prompt_visible=True.
    assert (
        get_species_strategy(5)
        .decide(ChaseContext(target(5), True, False, True, 0, False, 90.0, True, None, clamp_ready=False))
        .action
        == "catch_tap"
    )
    assert (
        get_species_strategy(7)
        .decide(ChaseContext(target(7), True, True, True, 0, False, 90.0, True, None, clamp_ready=False))
        .action
        == "catch_release"
    )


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
    run.options = beach._Options(max_catches=1, record_harvest=True)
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
