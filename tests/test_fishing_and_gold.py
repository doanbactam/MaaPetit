"""Offline regression tests for fishing harvest OCR parsing, rod equip keys, and gold filtering."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()
from action import coastal_fishing as cf_mod  # noqa: E402
import coastal_vision as cv_mod  # noqa: E402
from coastal_vision import (  # noqa: E402
    CastReticle,
    FishShadow,
    normalize_fish_target_quality,
    select_fish_shadows,
)
import fishing_vision as fv_mod  # noqa: E402
from game_keys import Binding  # noqa: E402


def _fish(
    cx: float,
    cy: float,
    *,
    dist: float,
    is_gold: bool = False,
    source: str = "primary",
) -> FishShadow:
    return FishShadow(
        cx=cx,
        cy=cy,
        area_px=300,
        peak_contrast=40.0,
        box=(int(cx) - 15, int(cy) - 15, 30, 30),
        dist_to_player=dist,
        is_gold=is_gold,
        source=source,
    )


class _FakeJob:
    def __init__(self, ok: bool = True):
        self.succeeded = ok

    def wait(self):
        return self


class _FakeController:
    def __init__(self):
        self.downs: list[int] = []
        self.clicks: list[int] = []

    def post_key_down(self, vk: int):
        self.downs.append(vk)
        return _FakeJob(True)

    def post_click_key(self, vk: int):
        self.clicks.append(vk)
        return _FakeJob(True)

    def post_move(self, x: int, y: int):
        return _FakeJob(True)


class _FakeAdapter:
    def __init__(self, controller: _FakeController):
        self.controller = controller
        self.held: set[int] = set()
        self.released: list[int] = []

    def check(self):
        pass

    def release(self):
        pass

    def release_key(self, vk: int):
        self.held.discard(vk)
        self.released.append(vk)


class TestFishingHarvestAndRodEquip(unittest.TestCase):
    def test_extract_catch_name_and_summary(self) -> None:
        self.assertEqual(fv_mod.extract_catch_name(["花鳉 ×1"]), "花鳉")
        self.assertEqual(fv_mod.extract_catch_name(["钓到了「红鲤鱼」！"], dialogue_only=True), "红鲤鱼")
        self.assertIsNone(fv_mod.extract_catch_name(["哇好大一条！"], dialogue_only=True))
        self.assertIsNone(fv_mod.extract_catch_name(["点击屏幕继续", "新纪录 28.5厘米"]))

        summary = fv_mod.format_harvest_summary(Counter({"花鳉": 3, "青鱼": 1}), total_catches=5)
        self.assertEqual(summary, "花鳉 ×3、青鱼 ×1（未识别名称 ×1）")

    def test_resolve_tool_ring_vk(self) -> None:
        self.assertEqual(fv_mod._resolve_tool_ring_vk(SimpleNamespace()), fv_mod.VK_TAB)
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("key", ord("Q"))))),
            ord("Q"),
        )
        # Non-keyboard or invalid codes must fall back cleanly to VK_TAB.
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("mouse", 3)))),
            fv_mod.VK_TAB,
        )
        self.assertEqual(
            fv_mod._resolve_tool_ring_vk(SimpleNamespace(game_keys=SimpleNamespace(get=lambda _: Binding("key", 0)))),
            fv_mod.VK_TAB,
        )

    def test_ensure_fishing_rod_equipped_uses_configured_key(self) -> None:
        custom_vk = ord("Q")
        ctrl = _FakeController()
        adapter = _FakeAdapter(ctrl)
        badge_hits = iter([True, True, True])

        class _FakeRuntime:
            stopped = False
            controller = ctrl
            game_keys = SimpleNamespace(get=lambda name: Binding("key", custom_vk))

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _seconds):
                pass

            def find_text(self, texts, roi=None, frame=None):
                if "工具焕新" in texts:
                    return SimpleNamespace(text="工具焕新") if next(badge_hits, False) else None
                return None

            def click(self, x, y, post_delay=0.0):
                return True

            def log(self, msg, **kw):
                pass

        checks = iter([False, True])
        vision = SimpleNamespace(
            rod_action_ready=True,
            is_fishing_rod_equipped=lambda _frame: next(checks, True),
            find_wheel_rod_slot=lambda _frame: (642, 206),
            is_wheel_slot_highlighted=lambda _frame, _xy: True,
        )

        with patch("navigation.controller.relative_camera", return_value=True):
            ok = fv_mod.ensure_fishing_rod_equipped(_FakeRuntime(), adapter, vision)
        self.assertTrue(ok)
        self.assertEqual(ctrl.downs, [custom_vk])
        self.assertEqual(adapter.released, [custom_vk])
        self.assertEqual(ctrl.clicks, [custom_vk])
        self.assertNotIn(fv_mod.VK_TAB, ctrl.downs)
        self.assertFalse(adapter.held)


class TestGoldFishTargetFiltering(unittest.TestCase):
    def test_normalize_and_select_fish_shadows(self) -> None:
        self.assertEqual(normalize_fish_target_quality(None), "all")
        self.assertEqual(normalize_fish_target_quality("invalid"), "all")
        self.assertEqual(normalize_fish_target_quality(" GOLD_ONLY "), "gold_only")
        self.assertEqual(normalize_fish_target_quality("gold_priority"), "gold_priority")

        n1 = _fish(400, 300, dist=120, is_gold=False)
        g1 = _fish(350, 280, dist=200, is_gold=True)
        n2 = _fish(420, 320, dist=240, is_gold=False)
        g2 = _fish(300, 260, dist=290, is_gold=True)
        mixed = [n1, g1, n2, g2]

        self.assertEqual(select_fish_shadows(mixed, "all"), [n1, g1, n2, g2])
        self.assertEqual(select_fish_shadows(mixed, "gold_priority"), [g1, g2, n1, n2])
        self.assertEqual(select_fish_shadows(mixed, "gold_only"), [g1, g2])
        self.assertEqual(select_fish_shadows([n1, n2], "gold_only"), [])

    def test_verify_fish_multi_angle_respects_target_quality(self) -> None:
        action = cf_mod.CoastalFishingAction()
        n1 = _fish(420, 300, dist=140, is_gold=False)
        g1 = _fish(360, 290, dist=230, is_gold=True)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            sleep=lambda _s: None,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        )
        adapter = SimpleNamespace(check=lambda: None)

        moves: list[tuple[int, int]] = []
        with patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]):
            # gold_only: frame1 has gold, both frame2 & transient retry frame2b only have ordinary fish -> reject & restore yaw.
            with patch.object(cf_mod, "detect_fish_shadows", side_effect=[[g1], [n1], [n1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "left", target_quality="gold_only")
            self.assertIsNone(fish)
            self.assertEqual(yaw, 0)
            self.assertEqual(moves, [(-65, 0), (65, 0)])

            # Transient surf-shimmer retry: frame2 misses once, frame2b recovers -> confirms without restoring yaw.
            moves.clear()
            with patch.object(cf_mod, "detect_fish_shadows", side_effect=[[g1], [], [g1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "left", target_quality="gold_only")
            self.assertIsNotNone(fish)
            self.assertTrue(fish.is_gold)
            self.assertEqual(yaw, -65)
            self.assertEqual(moves, [(-65, 0)])

            moves.clear()
            with patch.object(cf_mod, "detect_fish_shadows", side_effect=[[n1, g1], [n1, g1]]):
                fish, yaw = action._verify_fish_multi_angle(rt, adapter, "right", target_quality="gold_priority")
            self.assertIsNotNone(fish)
            self.assertTrue(fish.is_gold)
            self.assertEqual(yaw, 65)

    def test_aim_gold_only_pass_through_and_flicker_guard(self) -> None:
        gold_target = _fish(250, 300, dist=300, is_gold=True)
        intervening_ordinary = _fish(500, 300, dist=140, is_gold=False)
        flickered_gold_body = _fish(255, 300, dist=295, is_gold=False)
        distant_ordinary = _fish(520, 420, dist=130, is_gold=False)

        fish_seq = iter([
            [intervening_ordinary, gold_target],
            [distant_ordinary, flickered_gold_body],
            [gold_target],
        ])
        ret_seq = iter([
            CastReticle("hit", 500, 300, 0.9, 0.9, 0, 100),
            CastReticle("miss", 380, 300, 0.9, 0.4, 8, 80),
            CastReticle("hit", 260, 300, 0.95, 0.95, 0, 120),
        ])

        coastal = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)
        moves: list[tuple[int, int]] = []

        with (
            patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", side_effect=lambda _f, **kw: next(fish_seq, [gold_target])),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=gold_target,
                ocean_side="left",
                target_quality="gold_only",
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (260, 300))
        self.assertEqual(len(moves), 2)
        self.assertLess(moves[0][0], 0)
        self.assertLess(moves[1][0], 0)

    def test_glowing_blue_surf_band_excluded_from_ocean_and_fish_detection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Synthetic night coastal scene: dark wet sand on left, bright electric-blue lacy
        # surf ribbon with dark enclosed pockets in middle, calm deep teal ocean + real
        # dark fish shadow on right.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :340] = (50, 56, 76)  # dark wet sand
        frame[:, 340:560] = (46, 52, 70)  # surf zone base
        frame[:, 560:] = (116, 84, 0)  # calm deep ocean (H~98, S=255, V=116, B-G=32)

        # Bright glowing blue surf band (H~104, V=225, B-G=75) with dark lacy pockets.
        cv_mod.cv2.rectangle(frame, (360, 120), (540, 620), (225, 150, 30), -1)
        for py in (250, 380, 490):
            cv_mod.cv2.ellipse(frame, (450, py), (28, 18), 15, 0, 360, (70, 52, 22), -1)

        # Real dark fish silhouette inside calm deep ocean on the right.
        cv_mod.cv2.ellipse(frame, (960, 360), (42, 18), 0, 0, 360, (68, 42, 6), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean)

        # Glowing surf band must not be swallowed into ocean or flagged as fish.
        self.assertEqual(int(ocean[380, 450]), 0)
        self.assertEqual(len(fishes), 1)
        self.assertGreater(fishes[0].cx, 850.0)

    def test_sunset_dusk_ocean_and_cool_chroma_fish_detection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Synthetic sunset coastal scene: warm red sunset beach on left, pink surf band,
        # green shallow reef strip, dark slate-violet sunset ocean on right with a cooler,
        # more saturated steel-blue fish silhouette matching ocean brightness.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :360] = (68, 62, 138)  # warm red sunset beach (R >> B)
        frame[:, 360:430] = (145, 118, 138)  # bright pink-lavender sunset surf foam
        frame[:, 430:560] = (62, 92, 48)  # green shallow reef (G > B)
        frame[:, 560:] = (64, 52, 46)  # muted slate-violet sunset deep ocean (R/B ~ 0.72)

        # Real sunset fish: same/similar brightness V, stronger blue chroma & saturation.
        cv_mod.cv2.ellipse(frame, (920, 300), (36, 16), 0, 0, 360, (74, 56, 36), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean)

        self.assertEqual(int(ocean[360, 200]), 0)  # beach excluded
        self.assertEqual(int(ocean[360, 395]), 0)  # pink surf foam excluded
        self.assertEqual(int(ocean[360, 500]), 0)  # green reef excluded
        self.assertEqual(int(ocean[360, 920]), 255)  # dusk deep ocean segmented
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 920.0, delta=15.0)
        self.assertAlmostEqual(fishes[0].cy, 300.0, delta=15.0)

    def test_night_bright_rim_fish_detected_while_purple_surf_lace_rejected(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Dark night ocean (BGR=(70, 50, 24) -> H~103, S~167, V~70) with shore grass on bottom.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (70, 50, 24)
        frame[500:, :] = (58, 108, 48)  # night grass shore

        # Real underwater night fish: neutral/cyan-shifted bright Fresnel rim (H~102, V~90).
        cv_mod.cv2.ellipse(frame, (620, 240), (24, 12), 0, 0, 360, (86, 62, 32), -1)
        cv_mod.cv2.ellipse(frame, (620, 240), (24, 12), 0, 0, 360, (96, 70, 36), 2)

        # Moonlight purple-indigo surf foam patch (H~107, dH=+4, V~94) -> must be rejected.
        cv_mod.cv2.ellipse(frame, (920, 240), (26, 14), 0, 0, 360, (94, 56, 34), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean)

        self.assertEqual(int(ocean[240, 620]), 255)
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 620.0, delta=15.0)
        self.assertAlmostEqual(fishes[0].cy, 240.0, delta=15.0)

    def test_peak_crimson_plum_sunset_ocean_and_inland_rejection(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        # Peak crimson-plum sunset reflection ocean on top + red sunset beach on bottom.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:380, :] = (50, 54, 78)  # muted low-sat plum sunset ocean (R-B=28, S~92, V=78)
        frame[380:, :] = (48, 62, 142)  # saturated red sunset sand (S~169, R-B=94)
        # Cool dark fish breaking red sky glare in plum sunset ocean.
        cv_mod.cv2.ellipse(frame, (720, 220), (30, 14), 0, 0, 360, (54, 48, 46), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean)

        self.assertEqual(int(ocean[220, 720]), 255)
        self.assertEqual(int(ocean[560, 720]), 0)  # red sand excluded
        self.assertEqual(len(fishes), 1)
        self.assertAlmostEqual(fishes[0].cx, 720.0, delta=15.0)

        # Inland beige tiled plaza must never trigger sunset ocean segmentation.
        plaza = np.full((720, 1280, 3), (85, 115, 135), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(plaza))), 0)


class TestCoastalOnlineAdaptation(unittest.TestCase):
    def test_adaptive_tracker_reticle_closed_loop_and_bounds(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        self.assertEqual(tracker.branch_scale("primary"), 1.0)
        self.assertEqual(tracker.branch_scale("night_rim"), 1.0)

        # Confirmed on_target_miss tightens ONLY the offending branch, leaving others untouched.
        miss_res = cv_mod.AimResult(
            "cancelled",
            None,
            (500, 300),
            cancel_reason="on_target_miss",
            target_source="night_rim",
        )
        note = tracker.record_aim_outcome(miss_res, now=10.0)
        self.assertIsNotNone(note)
        self.assertGreater(tracker.branch_scale("night_rim"), 1.05)
        self.assertEqual(tracker.branch_scale("primary"), 1.0)
        self.assertEqual(tracker.branch_scale("dusk_chroma"), 1.0)

        # Out-of-range / timeout cancellations must NOT penalize detector thresholds.
        before_scale = tracker.branch_scale("night_rim")
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (500, 300), cancel_reason="out_of_range", target_source="night_rim"),
            now=12.0,
        )
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (500, 300), cancel_reason="timeout", target_source="night_rim"),
            now=14.0,
        )
        self.assertEqual(tracker.branch_scale("night_rim"), before_scale)

        # Repeated false positives stay strictly capped at MAX_SCALE (1.35).
        for i in range(10):
            tracker.record_aim_outcome(miss_res, now=20.0 + i)
        self.assertAlmostEqual(tracker.branch_scale("night_rim"), tracker.MAX_SCALE, places=4)

        # Confirmed hit_cast relaxes prior branch penalty gently.
        hit_res = cv_mod.AimResult("hit_cast", None, (500, 300), target_source="night_rim")
        tracker.record_aim_outcome(hit_res, now=35.0)
        self.assertLess(tracker.branch_scale("night_rim"), tracker.MAX_SCALE)

        # Prolonged zero-fish patrol over open ocean relaxes global_scale down to MIN_SCALE,
        # while gold respects its stricter GOLD_MIN_SCALE floor.
        t2 = cv_mod.CoastalAdaptiveTracker()
        self.assertIsNone(t2.record_patrol_tick(0.0, ocean_ratio=0.35, had_candidates=False))
        # Turning inland (ocean_ratio < 0.06) resets dry-spell timer and never relaxes.
        self.assertIsNone(t2.record_patrol_tick(25.0, ocean_ratio=0.02, had_candidates=False))
        self.assertEqual(t2.global_scale, 1.0)
        # Sustained ocean patrol without candidates steps global_scale down smoothly.
        for ts in (48.0, 63.0, 78.0, 93.0, 108.0):
            t2.record_patrol_tick(ts, ocean_ratio=0.35, had_candidates=False)
        self.assertAlmostEqual(t2.global_scale, t2.MIN_SCALE, places=4)
        self.assertAlmostEqual(t2.branch_scale("primary"), t2.MIN_SCALE, places=4)
        self.assertAlmostEqual(t2.branch_scale("gold"), t2.GOLD_MIN_SCALE, places=4)

        # A confirmed hit_cast under loosened global_scale retains the working loosened probe.
        t2.record_aim_outcome(cv_mod.AimResult("hit_cast", None, (400, 300), target_source="primary"), now=115.0)
        self.assertAlmostEqual(t2.global_scale, t2.MIN_SCALE, places=4)

        # A false positive immediately reels loosened global_scale back toward 1.0.
        t2.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (400, 300), cancel_reason="on_target_miss", target_source="primary"),
            now=120.0,
        )
        self.assertGreater(t2.global_scale, t2.MIN_SCALE)
        self.assertGreater(t2.branch_scale("primary"), t2.MIN_SCALE)

        # Mixed-branch rejections must not attribute earlier rejects to a different branch.
        t3 = cv_mod.CoastalAdaptiveTracker()
        cand_day = _fish(400, 300, dist=180, source="day_neutral")
        cand_rim = _fish(420, 310, dist=180, source="night_rim")
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_day, now=1.0))
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_day, now=2.0))
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_rim, now=3.0))
        self.assertEqual(t3.branch_scale("night_rim"), 1.0)
        self.assertEqual(t3.branch_scale("day_neutral"), 1.0)
        # 3 consecutive rejections from the same branch gently tighten only that branch.
        self.assertIsNone(t3.record_verify_result(verified=False, candidate=cand_rim, now=4.0))
        v_note = t3.record_verify_result(verified=False, candidate=cand_rim, now=5.0)
        self.assertIsNotNone(v_note)
        self.assertGreater(t3.branch_scale("night_rim"), 1.0)
        self.assertEqual(t3.branch_scale("primary"), 1.0)
        self.assertEqual(t3.branch_scale("day_neutral"), 1.0)

    def test_aim_and_cast_reticle_reports_cancel_reason_and_rejected_sources(self) -> None:
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)

        # 1. Strict mode: reticle covers candidate yet stays dashed -> on_target_miss.
        fake_fish = _fish(400, 300, dist=180, source="night_rim")
        ret_miss = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 405, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 400, 305, 0.9, 0.4, 8, 50),
            CastReticle("red", 900, 300, 0.2, 0.6, 0, 500),
        ])
        coastal_miss = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_miss, None))
        with (
            patch("navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[fake_fish]),
        ):
            res_miss = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal_miss,
                fvision,
                mode="strict",
                initial_target=fake_fish,
                ocean_side="left",
            )
        self.assertEqual(res_miss.status, "cancelled")
        self.assertEqual(res_miss.cancel_reason, "on_target_miss")
        self.assertEqual(res_miss.target_source, "night_rim")

        # 2. Strict mode: reticle clamped at max radius without moving -> out_of_range.
        far_fish = _fish(120, 160, dist=540, source="primary")
        ret_clamp = iter([
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("miss", 450, 320, 0.9, 0.4, 8, 50),
            CastReticle("red", 900, 320, 0.2, 0.6, 0, 500),
        ])
        coastal_clamp = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_clamp, None))
        with (
            patch("navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
        ):
            res_clamp = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal_clamp,
                fvision,
                mode="strict",
                initial_target=far_fish,
                ocean_side="left",
            )
        self.assertEqual(res_clamp.status, "cancelled")
        self.assertEqual(res_clamp.cancel_reason, "out_of_range")

        # 3. Stationary mode: candidate fails on_target_miss, then sweep hits real fish.
        bad_cand = _fish(400, 300, dist=180, source="day_neutral")
        ret_stat = iter([
            CastReticle("miss", 400, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 412, 300, 0.9, 0.4, 8, 50),
            CastReticle("miss", 400, 312, 0.9, 0.4, 8, 50),
            CastReticle("hit", 320, 300, 0.95, 0.95, 0, 120),
        ])
        coastal_stat = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_stat, None))
        with (
            patch("navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res_stat = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal_stat,
                fvision,
                mode="stationary",
                initial_target=bad_cand,
                fish_detector=lambda _f: [bad_cand],
            )
        self.assertEqual(res_stat.status, "hit_cast")
        self.assertEqual(res_stat.rejected_sources, ("day_neutral",))

    def test_ema_ocean_tracks_midnight_and_twilight_gaps_without_land_drift(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Seed EMA on calm static dark-night ocean, then darken below static B-G/V floors.
        tracker = cv_mod.CoastalAdaptiveTracker()
        for bgr_water in ((62, 44, 10), (54, 38, 8), (46, 31, 6)):
            f = np.zeros((720, 1280, 3), dtype=np.uint8)
            f[:, :380] = (34, 38, 52)  # dark wet sand
            f[:, 380:] = bgr_water
            oc = cv_mod.segment_open_ocean(f, tracker=tracker)
            self.assertEqual(int(oc[360, 900]), 255)
        self.assertTrue(tracker.ocean_ready)

        # Smoothly darken through dark-night static gaps (B-G < 14 and V < 30) down to V=26
        # with a realistic glowing blue surf ribbon present on every frame.
        for bgr_dark in ((40, 27, 5), (36, 25, 5), (32, 22, 4), (29, 20, 4), (26, 18, 4)):
            midnight = np.zeros((720, 1280, 3), dtype=np.uint8)
            midnight[:, :360] = (24, 28, 34)  # dark wet sand (dimmed with night lighting)
            midnight[:, 360:520] = (22, 26, 32)  # surf zone base
            midnight[:, 520:] = bgr_dark
            cv_mod.cv2.rectangle(midnight, (425, 120), (455, 600), (210, 140, 24), -1)

            static_only = cv_mod.segment_open_ocean(midnight)
            self.assertEqual(int(static_only[360, 900]), 0)

            ema_ocean = cv_mod.segment_open_ocean(midnight, tracker=tracker)
            self.assertEqual(tracker.last_ocean_mode, "ema_tracked")
            self.assertEqual(int(ema_ocean[360, 900]), 255)  # ocean smoothly rescued
            self.assertEqual(int(ema_ocean[360, 200]), 0)  # wet sand rejected
            self.assertEqual(int(ema_ocean[360, 440]), 0)  # glowing blue surf rejected

        # Hard anti-land guardrails: abrupt jump to plaza / red sand / grass must return 0.
        for land_bgr in ((85, 115, 135), (48, 62, 142), (58, 108, 48)):
            land = np.full((720, 1280, 3), land_bgr, dtype=np.uint8)
            self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(land, tracker=tracker))), 0)

        # 2. Bright transitional twilight gap (V=138 > bright_dusk 128, R/B=0.52 > muted 0.42).
        t_twilight = cv_mod.CoastalAdaptiveTracker()
        for _ in range(3):
            f_bd = np.zeros((720, 1280, 3), dtype=np.uint8)
            f_bd[:, :360] = (68, 62, 138)  # red sunset sand
            f_bd[:, 360:] = (122, 100, 62)  # bright_dusk static ocean (V=122)
            self.assertEqual(int(cv_mod.segment_open_ocean(f_bd, tracker=t_twilight)[360, 900]), 255)

        gap = np.zeros((720, 1280, 3), dtype=np.uint8)
        gap[:, :360] = (72, 66, 145)  # red sunset sand
        gap[:, 360:430] = (176, 148, 168)  # bright pink surf foam
        gap[:, 430:] = (138, 114, 72)  # transitional twilight gap
        # Cool steel-blue fish silhouette inside the transitional twilight water.
        cv_mod.cv2.ellipse(gap, (920, 320), (36, 16), 0, 0, 360, (144, 110, 46), -1)

        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(gap))), 0)
        gap_ocean = cv_mod.segment_open_ocean(gap, tracker=t_twilight)
        self.assertEqual(int(gap_ocean[360, 900]), 255)
        self.assertEqual(int(gap_ocean[360, 200]), 0)
        self.assertEqual(int(gap_ocean[360, 395]), 0)
        gap_fishes = cv_mod.detect_fish_shadows(gap, ocean_mask=gap_ocean, tracker=t_twilight)
        self.assertEqual(len(gap_fishes), 1)
        self.assertEqual(gap_fishes[0].source, "dusk_chroma")
        self.assertAlmostEqual(gap_fishes[0].cx, 920.0, delta=15.0)

    def test_closed_loop_sensitivity_recovers_faint_fish_and_decays_on_lighting_shift(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # Daytime ocean with a slightly faint neutral-hue fish (dv/V = 0.169: below default 0.19,
        # above loosened 0.80x = 0.152) plus a shore-attached shadow that stays rejected.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :340] = (150, 172, 186)  # bright sand
        frame[:, 340:] = (160, 130, 16)  # bright ocean (V=160, G=130)
        cv_mod.cv2.ellipse(frame, (880, 340), (38, 16), 0, 0, 360, (133, 106, 13), -1)
        # Shore-attached dark pier/boulder shadow touching the sand boundary at x=340.
        cv_mod.cv2.rectangle(frame, (340, 220), (430, 280), (90, 70, 8), -1)

        ocean = cv_mod.segment_open_ocean(frame)
        self.assertEqual(len(cv_mod.detect_fish_shadows(frame, ocean_mask=ocean)), 0)

        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.global_scale = 0.80
        found = cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, tracker=tracker)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].source, "day_neutral")
        self.assertAlmostEqual(found[0].cx, 880.0, delta=15.0)

        # Tighten day_neutral via simulated on_target_miss -> borderline patch suppressed again.
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (880, 340), cancel_reason="on_target_miss", target_source="day_neutral"),
            now=10.0,
        )
        tracker.record_aim_outcome(
            cv_mod.AimResult("cancelled", None, (880, 340), cancel_reason="on_target_miss", target_source="day_neutral"),
            now=12.0,
        )
        self.assertGreater(tracker.branch_scale("day_neutral"), 1.0)
        self.assertEqual(len(cv_mod.detect_fish_shadows(frame, ocean_mask=ocean, tracker=tracker)), 0)

        # Significant lighting shift (day V=160 -> night V=66) decays stale branch penalty halfway to 1.0.
        day_f = np.full((720, 1280, 3), (160, 130, 16), dtype=np.uint8)
        cv_mod.segment_open_ocean(day_f, tracker=tracker)
        penalized_bias = tracker.branch_bias["day_neutral"]
        self.assertGreater(penalized_bias, 1.10)

        night_f = np.full((720, 1280, 3), (66, 46, 12), dtype=np.uint8)
        for _ in range(4):
            cv_mod.segment_open_ocean(night_f, tracker=tracker)
        self.assertLess(tracker.branch_bias["day_neutral"], penalized_bias)
        self.assertGreaterEqual(tracker.branch_bias["day_neutral"], 1.0)


class TestFishingPerformanceAndReliability(unittest.TestCase):
    def test_detect_bite_fast_path_matches_all_scales(self) -> None:
        if not hasattr(fv_mod.cv2, "matchTemplate"):
            self.skipTest("requires real OpenCV runtime")
        vision = fv_mod.FishingVision()
        if not vision.bite_ready:
            self.skipTest("requires bite_icon.png resource")

        # Calm ocean + warm beach without bite icon -> None.
        bg = np.zeros((720, 1280, 3), dtype=np.uint8)
        bg[:, :420] = (90, 130, 185)  # warm sand
        bg[:, 420:] = (140, 110, 20)  # deep water
        self.assertIsNone(vision.detect_bite(bg))

        # Composite real bite_icon.png at every configured scale -> exact hit.
        bite_raw = fv_mod.cv2.imdecode(
            np.fromfile(str(fv_mod.RESOURCE / "image" / "fishing" / "bite_icon.png"), dtype=np.uint8),
            fv_mod.cv2.IMREAD_UNCHANGED,
        )
        bh, bw = bite_raw.shape[:2]
        for scale in fv_mod.BITE_SCALES:
            frame = bg.copy()
            sw = max(8, int(round(bw * scale)))
            sh = max(8, int(round(bh * scale)))
            interp = fv_mod.cv2.INTER_AREA if scale < 1.0 else fv_mod.cv2.INTER_CUBIC
            icon = fv_mod.cv2.resize(bite_raw, (sw, sh), interpolation=interp)
            alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
            roi = frame[280 : 280 + sh, 640 : 640 + sw].astype(np.float32)
            frame[280 : 280 + sh, 640 : 640 + sw] = np.clip(
                icon[:, :, :3] * alpha + roi * (1.0 - alpha), 0, 255
            ).astype(np.uint8)
            hit = vision.detect_bite(frame)
            self.assertIsNotNone(hit, f"missed bite_icon at scale={scale}")
            self.assertLessEqual(abs(hit.box[0] - 640), 3)
            self.assertLessEqual(abs(hit.box[1] - 280), 3)

    def test_stationary_aim_detects_fish_instead_of_blind_sweep(self) -> None:
        detected_fish = _fish(780, 300, dist=180, source="primary")
        detector_calls = 0

        def _fake_detector(_frame):
            nonlocal detector_calls
            detector_calls += 1
            return [detected_fish]

        ret_seq = iter([
            CastReticle("miss", 620, 300, 0.9, 0.4, 8, 50),
            CastReticle("hit", 775, 300, 0.95, 0.95, 0, 120),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)
        moves: list[tuple[int, int]] = []

        with (
            patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="stationary",
                initial_target=None,
                fish_detector=_fake_detector,
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertGreaterEqual(detector_calls, 1)
        # Fish is to the RIGHT of reticle (780 > 620), so first move must steer right (dx > 0),
        # not blindly sweep left (dx < 0).
        self.assertGreaterEqual(len(moves), 1)
        self.assertGreater(moves[0][0], 0)

    def test_retract_cast_and_wait_polls_until_tool_visible(self) -> None:
        clicks: list[int] = []
        vis_seq = iter([False, False, True])
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
        )
        adapter = SimpleNamespace(click_mouse=lambda btn, seconds=0.08: clicks.append(btn))
        vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: next(vis_seq, True))

        ok = fv_mod.retract_cast_and_wait(rt, adapter, vision, timeout_s=2.4, retries=2)
        self.assertTrue(ok)
        self.assertEqual(clicks, [0])

    def test_unfocused_release_mouse_posts_background_left_up(self) -> None:
        from navigation.controller import ForegroundInput, _WM_LBUTTONUP

        posted: list[tuple[int, int, int, int]] = []
        forced: list[int] = []
        fi = object.__new__(ForegroundInput)
        fi.buttons = {0}
        fi.hwnd = 12345
        fi._bg_left_lparam = (360 << 16) | 640
        fi.foreground = lambda: False
        fi.force_mouse_up = lambda btn: forced.append(btn)
        fi.user32 = SimpleNamespace(
            IsWindow=lambda _h: True,
            PostMessageW=lambda h, m, w, l: posted.append((h, m, w, l)) or 1,
        )

        fi.release_mouse(0)
        self.assertEqual(forced, [0])
        self.assertEqual(posted, [(12345, _WM_LBUTTONUP, 0, (360 << 16) | 640)])
        self.assertNotIn(0, fi.buttons)

    def test_dark_night_ocean_horizon_haze_expands_without_daytime_reef_bleed(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Deep-night ocean with nearshore R/B=0.21 (~102k px > 20k strict gate)
        #    and outer hazy deep ocean R/B=0.27 (~360k px) must not slice off the outer ocean.
        night = np.zeros((720, 1280, 3), dtype=np.uint8)
        night[420:, :] = (56, 86, 48)  # dark night shoreline grass
        night[340:420, :] = (72, 46, 15)  # nearshore deep ocean: R/B=0.208, V=72, B-G=26
        night[:340, :] = (82, 54, 22)  # outer hazy deep ocean: R/B=0.268, V=82, B-G=28
        oc_night = cv_mod.segment_open_ocean(night)
        self.assertEqual(int(oc_night[180, 640]), 255)
        self.assertEqual(int(oc_night[380, 640]), 255)
        self.assertEqual(int(oc_night[560, 640]), 0)
        self.assertGreater(int(np.count_nonzero(oc_night)), 350000)

        # 2. Partial dark-night haze split (> 50% nearshore < 0.24, ~35% offshore 0.27)
        #    cannot reach 2x muted area, yet must still recover the dark deep-navy outer water.
        partial_night = np.zeros((720, 1280, 3), dtype=np.uint8)
        partial_night[:, :580] = (56, 86, 48)  # dark night shoreline grass
        partial_night[:, 580:980] = (80, 54, 15)  # nearshore deep ocean: R/B=0.188 (~288k px)
        partial_night[:, 980:] = (79, 50, 21)  # outer hazy deep ocean: R/B=0.266 (~216k px)
        oc_partial = cv_mod.segment_open_ocean(partial_night)
        self.assertEqual(int(oc_partial[360, 1140]), 255)
        self.assertGreater(int(np.count_nonzero(oc_partial)), 450000)

        # 3. Bright daytime ocean (V=168, R/B=0.14) must still reject bright turquoise
        #    shallow reef (V=174, R/B=0.28) so surf-edge rocks are never swallowed.
        day = np.zeros((720, 1280, 3), dtype=np.uint8)
        day[460:, :] = (110, 155, 185)  # sunlit beach
        day[240:460, :] = (174, 156, 49)  # bright turquoise shallow reef: V=174, R/B=0.282, B-G=18
        day[:240, :] = (168, 138, 24)  # deep sunlit ocean: V=168, R/B=0.143, B-G=30
        oc_day = cv_mod.segment_open_ocean(day)
        self.assertEqual(int(oc_day[120, 640]), 255)
        self.assertEqual(int(oc_day[360, 640]), 0)

        # 4. Bright glowing surf/reef crevice (+35 V above dark ocean median) must not trigger
        #    the dark-shadow primary branch even if darker than its bright turquoise surround.
        surf_pocket = np.zeros((720, 1280, 3), dtype=np.uint8)
        surf_pocket[:, :420] = (62, 68, 92)  # wet sand
        surf_pocket[:, 420:760] = (145, 122, 16)  # bright shallow turquoise band
        surf_pocket[:, 760:] = (76, 48, 12)  # dark night ocean (ocean_v_med ~ 76)
        cv_mod.cv2.ellipse(surf_pocket, (590, 320), (26, 16), 0, 0, 360, (118, 84, 14), -1)
        oc_sp = np.zeros((720, 1280), dtype=np.uint8)
        oc_sp[:, 420:] = 255
        self.assertEqual(len(cv_mod.detect_fish_shadows(surf_pocket, ocean_mask=oc_sp)), 0)

        # 5. Isolated floating starlight specks and bright fish rim highlights must not get
        #    punched out of the ocean mask by glow_surf while real large surf bands stay excluded;
        #    neutral-hue dark fish shadows in dark-navy night ocean must also be detected.
        night_star = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_star[:, :420] = (62, 68, 92)  # wet sand
        night_star[:, 420:] = (84, 54, 14)  # deep navy night ocean (V=84, G=54)
        # Real glowing blue surf ribbon near shore (large continuous band -> must be excluded).
        cv_mod.cv2.rectangle(night_star, (440, 120), (470, 620), (190, 115, 22), -1)
        # Small floating starlight speck in open ocean (must NOT punch a hole).
        cv_mod.cv2.circle(night_star, (820, 310), 4, (220, 175, 110), -1)
        # Neutral-hue dark night fish (V=60, G=38 -> 29% darker, same H ~ 104).
        cv_mod.cv2.ellipse(night_star, (960, 360), (34, 16), 0, 0, 360, (60, 38, 10), -1)
        oc_ns = cv_mod.segment_open_ocean(night_star)
        self.assertEqual(int(oc_ns[360, 455]), 0)  # real glowing surf ribbon excluded
        self.assertEqual(int(oc_ns[310, 820]), 255)  # floating starlight speck stays ocean
        ns_fishes = cv_mod.detect_fish_shadows(night_star, ocean_mask=oc_ns)
        self.assertTrue(any(abs(f.cx - 960) <= 20 and abs(f.cy - 360) <= 20 for f in ns_fishes))

    def test_strict_cancel_off_water_waits_for_flight_and_retracts_cleanly(self) -> None:
        fake_clock = [100.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        clicks: list[float] = []
        adapter = SimpleNamespace(
            release=lambda: None,
            check=lambda: None,
            click_mouse=lambda btn, seconds=0.08: clicks.append(fake_clock[0]),
        )
        # Simulate accidental empty cast: tool stays hidden during 1.05s flight + 1st poll after
        # retract click, then returns visible after retract animation finishes.
        vis_checks = {"n": 0}

        def _is_tool_vis(_frame) -> bool:
            vis_checks["n"] += 1
            return bool(clicks) and vis_checks["n"] >= len(clicks) + 8

        fvision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=_is_tool_vis)
        far_fish = _fish(1020, 380, dist=400, source="night_rim")
        # Reticle stays clamped on water (never reaches "red" during cancel drag).
        coastal = SimpleNamespace(
            detect_cast_reticle=lambda _f, **kw: CastReticle("miss", 860, 380, 0.9, 0.4, 8, 50)
        )
        release_t = [0.0]

        def _set_hold(_adapter, down: bool, **_kw) -> bool:
            if not down:
                release_t[0] = fake_clock[0]
            return True

        with (
            patch("navigation.controller.relative_camera", return_value=True),
            patch("task_control.task_time.monotonic", side_effect=lambda: fake_clock[0]),
            patch.object(fv_mod, "set_left_hold", side_effect=_set_hold),
            patch.object(cv_mod, "segment_open_ocean", return_value=np.ones((720, 1280), dtype=np.uint8) * 255),
            patch.object(cv_mod, "detect_fish_shadows", return_value=[far_fish]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=far_fish,
                ocean_side="right",
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "out_of_range")
        # Must wait >= 1.0s after LMB release before clicking retract (never mid-air at 0.45s),
        # and only click once since polling waits for the retract animation to complete.
        self.assertEqual(len(clicks), 1)
        self.assertGreaterEqual(clicks[0] - release_t[0], 1.0)

    def test_moonlit_teal_inland_grass_rejected_without_breaking_daytime_turquoise_ocean(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Moonlit night beach sand (cool purple-mauve, B > G) next to textured teal-blue
        #    inland grass (H ~ 94, B-G ~ 14, high-frequency grass blade micro-texture):
        #    must return 0 ocean both cold-start and with an active night-ocean EMA tracker.
        rng = np.random.default_rng(7)
        night_grass = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_grass[:, :600] = (158, 125, 130)  # cool purple-mauve night sand
        blade_noise = rng.integers(-6, 7, size=(720, 680), dtype=np.int16)
        night_grass[:, 600:, 0] = np.clip(124 + blade_noise, 0, 255).astype(np.uint8)
        night_grass[:, 600:, 1] = np.clip(110 + blade_noise, 0, 255).astype(np.uint8)
        night_grass[:, 600:, 2] = 20  # H=94, B-G=14, R/B=0.16, textured blades
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(night_grass))), 0)

        tracker = cv_mod.CoastalAdaptiveTracker()
        night_ocean = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_ocean[:, :520] = (145, 115, 120)
        night_ocean[:, 520:] = (88, 58, 16)  # deep navy night ocean (H=104, B-G=30)
        for _ in range(4):
            self.assertGreater(int(np.count_nonzero(cv_mod.segment_open_ocean(night_ocean, tracker=tracker))), 300000)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(night_grass, tracker=tracker))), 0)

        # 2. Sunlit daytime turquoise ocean (same H ~ 94, B-G ~ 14, smooth water next to warm
        #    golden beach sand R > B + 15) must remain fully segmented.
        day_turq = np.zeros((720, 1280, 3), dtype=np.uint8)
        day_turq[:, :600] = (80, 135, 175)  # warm sunlit golden sand (R > B + 15)
        day_turq[:, 600:] = (138, 124, 24)  # smooth sunlit turquoise ocean (H=94, B-G=14)
        oc_dt = cv_mod.segment_open_ocean(day_turq)
        self.assertEqual(int(oc_dt[360, 960]), 255)
        self.assertGreater(int(np.count_nonzero(oc_dt)), 400000)

        # 3. Shallow underwater night seagrass (H ~ 96, B-G ~ 18, textured blades, next to cool
        #    night sand, yet water absorbs red so R ~ 1 and S ~ 252) must stay segmented as ocean.
        night_seagrass = np.zeros((720, 1280, 3), dtype=np.uint8)
        night_seagrass[:, :600] = (145, 118, 124)  # cool purple-mauve night sand
        sg_noise = rng.integers(-6, 7, size=(720, 680), dtype=np.int16)
        night_seagrass[:, 600:, 0] = np.clip(108 + sg_noise, 0, 255).astype(np.uint8)
        night_seagrass[:, 600:, 1] = np.clip(90 + sg_noise, 0, 255).astype(np.uint8)
        night_seagrass[:, 600:, 2] = 1  # underwater red absorption -> S ~ 253, R/B ~ 0.01
        oc_sg = cv_mod.segment_open_ocean(night_seagrass)
        self.assertEqual(int(oc_sg[360, 960]), 255)
        self.assertGreater(int(np.count_nonzero(oc_sg)), 400000)

    def test_gold_branch_excludes_player_overhead_nameplate_and_night_rim_rejects_fireflies(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # Deep-night ocean covering the upper-right/center where the player wades in shallow water.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (80, 52, 14)  # calm dark night ocean (V=80, S=210, H=104)
        oc = np.full((720, 1280), 255, dtype=np.uint8)

        # 1. Yellow floating overhead nameplate directly above player_xy=(640, 420) at (640, 298)
        #    must NOT trigger a false gold fish, while a real gold fish at (920, 220) MUST trigger.
        cv_mod.cv2.rectangle(frame, (628, 290), (652, 306), (170, 236, 220), -1)
        cv_mod.cv2.ellipse(frame, (920, 220), (26, 14), 0, 0, 360, (165, 224, 204), 3)

        # 2. Tiny isolated glowing firefly speck (< 45 px) at (320, 340) must NOT trigger night_rim.
        cv_mod.cv2.circle(frame, (320, 340), 3, (112, 82, 24), -1)

        # 3. Real crisp night_rim fish silhouette at (420, 240) must still be detected.
        cv_mod.cv2.ellipse(frame, (420, 240), (28, 12), 0, 0, 360, (108, 76, 22), 4)

        fishes = cv_mod.detect_fish_shadows(frame, ocean_mask=oc)
        self.assertFalse(
            any(abs(f.cx - 640) <= 45 and abs(f.cy - 298) <= 30 for f in fishes),
            f"player nameplate falsely detected as fish: {fishes}",
        )
        self.assertTrue(
            any(f.is_gold and abs(f.cx - 920) <= 25 and abs(f.cy - 220) <= 25 for f in fishes),
            f"real gold fish missed: {fishes}",
        )
        self.assertFalse(
            any(abs(f.cx - 320) <= 20 and abs(f.cy - 340) <= 20 for f in fishes),
            f"tiny firefly speck falsely detected as night_rim fish: {fishes}",
        )
        self.assertTrue(
            any(f.source == "night_rim" and abs(f.cx - 420) <= 25 and abs(f.cy - 240) <= 25 for f in fishes),
            f"real night_rim fish missed: {fishes}",
        )

    def test_aim_reticle_solid_hit_immediate_no_self_chase_and_night_ring_classification(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Active glowing cast reticle on dark night water must be excluded when exclude_xy
        #    is provided so aim_and_cast_reticle never chases its own ring into empty water.
        night = np.full((720, 1280, 3), (78, 50, 14), dtype=np.uint8)
        oc = np.full((720, 1280), 255, dtype=np.uint8)
        cv_mod.cv2.ellipse(night, (500, 348), (58, 36), 0, 0, 360, (195, 175, 130), 3)
        cv_mod.cv2.circle(night, (500, 340), 10, (230, 220, 195), -1)
        cv_mod.cv2.ellipse(night, (500, 348), (64, 40), 0, 0, 360, (112, 80, 24), 4)
        self.assertEqual(cv_mod.detect_fish_shadows(night, ocean_mask=oc, exclude_xy=(500.0, 348.0)), [])

        # 2. A dashed ring over a faint translucent circular glow halo (~125) on dark night water
        #    must stay "miss" (never false "hit"), while a bright solid ring classifies as "hit".
        cv_vis = cv_mod.CoastalVision()
        solid_img = np.full((240, 240, 3), (78, 50, 14), dtype=np.uint8)
        cv_mod.cv2.ellipse(solid_img, (120, 120), (58, 36), 0, 0, 360, (220, 210, 185), 3)
        cv_mod.cv2.circle(solid_img, (120, 112), 8, (220, 215, 200), -1)
        solid_ret = cv_vis._classify_bobber_ring(
            cv_mod.cv2.cvtColor(solid_img, cv_mod.cv2.COLOR_BGR2HSV), 0, 0, 0.85, 1.0, 120, 112
        )
        self.assertIsNotNone(solid_ret)
        self.assertEqual(solid_ret.state, "hit")

        dashed_img = np.full((240, 240, 3), (78, 50, 14), dtype=np.uint8)
        # Faint translucent base halo connecting dashes (ring_map ~ 125 < 145) + bright dashes.
        cv_mod.cv2.ellipse(dashed_img, (120, 120), (58, 36), 0, 0, 360, (160, 142, 95), 3)
        for k in range(10):
            a0 = int(k * 36)
            cv_mod.cv2.ellipse(dashed_img, (120, 120), (58, 36), 0, a0, a0 + 16, (220, 210, 185), 3)
        cv_mod.cv2.circle(dashed_img, (120, 112), 8, (220, 215, 200), -1)
        dashed_ret = cv_vis._classify_bobber_ring(
            cv_mod.cv2.cvtColor(dashed_img, cv_mod.cv2.COLOR_BGR2HSV), 0, 0, 0.85, 1.0, 120, 112
        )
        self.assertIsNotNone(dashed_ret)
        self.assertEqual(dashed_ret.state, "miss")

        # 3. When a solid ring appears during aim, aim_and_cast_reticle must release immediately
        #    without calling detect_fish_shadows or moving away into empty water.
        fake_clock = [10.0]

        def _sleep(sec: float) -> None:
            fake_clock[0] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=_sleep,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=False)
        moves: list[tuple[int, int]] = []
        fish_calls = {"n": 0}
        ret_seq = iter([
            CastReticle("miss", 620, 340, 0.9, 0.45, 20, 120),
            CastReticle("hit", 540, 340, 0.95, 0.96, 0, 195),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **kw: next(ret_seq, None))

        def _count_fish(_f, **_kw):
            fish_calls["n"] += 1
            return [_fish(480, 340, dist=180)]

        with (
            patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
            patch("task_control.task_time.monotonic", side_effect=lambda: fake_clock[0]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(cv_mod, "segment_open_ocean", return_value=oc),
            patch.object(cv_mod, "detect_fish_shadows", side_effect=_count_fish),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=_fish(480, 340, dist=180),
                ocean_side="left",
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (540, 340))
        self.assertEqual(res.ring_diag, (0.96, 0, 195))
        self.assertIsNotNone(res.aim_frame)
        self.assertEqual(len(moves), 1)
        self.assertEqual(fish_calls["n"], 1)  # Did NOT re-scan fish once solid hit arrived.

    def test_coastal_sample_jpeg_metadata_roundtrip_and_ground_truth_events(self) -> None:
        if not hasattr(cv_mod.cv2, "imencode"):
            self.skipTest("requires real OpenCV runtime")
        import coastal_samples as cs_mod

        img = np.full((120, 160, 3), (90, 60, 20), dtype=np.uint8)
        ok, buf = cv_mod.cv2.imencode(".jpg", img, [int(cv_mod.cv2.IMWRITE_JPEG_QUALITY), 85])
        self.assertTrue(ok)
        raw_jpg = buf.tobytes()
        self.assertIsNone(cs_mod.read_sample_metadata(raw_jpg))

        meta = {
            "event": "reticle_hit",
            "lighting": "night_bright",
            "target_xy": [265.0, 325.0],
            "box": [240, 305, 52, 40],
            "source": "night_rim",
            "is_gold": False,
            "ring": {"cov": 0.92, "tr": 4, "ib": 195},
        }
        tagged = cs_mod.embed_sample_metadata(raw_jpg, meta)
        self.assertTrue(tagged.startswith(b"\xff\xd8") and tagged.endswith(b"\xff\xd9"))
        self.assertEqual(cs_mod.read_sample_metadata(tagged), meta)

        decoded = cv_mod.cv2.imdecode(np.frombuffer(tagged, dtype=np.uint8), cv_mod.cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, img.shape)

        for ev in ("reticle_hit", "reticle_miss", "reticle_timeout"):
            self.assertIn(ev, cs_mod._VALID_EVENTS)

        # Decode miHoYo bit-30 auto-default graphics preset flag and test shore biome palette summary.
        self.assertEqual(cs_mod._decode_preset_flag(0x40000002), (2, True))
        self.assertEqual(cs_mod._decode_preset_flag(1), (1, False))

        # Lush green coast (禾夏草滩-like) vs warm terracotta/sand coast (塔法/沙滩-like) vs snow.
        green_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        green_shore[:, :320] = (170, 145, 20)   # deep ocean left
        green_shore[:, 320:] = (75, 165, 90)    # lush green meadow right
        p_green = cs_mod._scene_shore_palette(green_shore)
        self.assertIsNotNone(p_green)
        self.assertGreater(p_green["green_r"], 0.85)
        self.assertLess(p_green["warm_r"], 0.1)

        warm_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        warm_shore[:, :320] = (170, 145, 20)    # deep ocean left
        warm_shore[:, 320:] = (70, 125, 185)    # warm ochre/terracotta sand right
        p_warm = cs_mod._scene_shore_palette(warm_shore)
        self.assertIsNotNone(p_warm)
        self.assertGreater(p_warm["warm_r"], 0.85)
        self.assertLess(p_warm["green_r"], 0.1)

        snow_shore = np.zeros((360, 640, 3), dtype=np.uint8)
        snow_shore[:, :320] = (170, 145, 20)    # deep ocean left
        snow_shore[:, 320:] = (232, 226, 220)   # bright snow right
        p_snow = cs_mod._scene_shore_palette(snow_shore)
        self.assertIsNotNone(p_snow)
        self.assertGreater(p_snow["snow_r"], 0.85)

    def test_night_reef_step_and_indigo_wave_lace_rejected_while_slate_sunset_fish_detected(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        # 1. Night ocean with a 1D bright-shallow-to-dark-deep reef step and an indigo-shifted
        #    surface wave crest: neither may trigger primary or night_rim, while a real 2D
        #    dark fish silhouette and a real cyan-shifted night_rim fish MUST trigger.
        night = np.zeros((720, 1280, 3), dtype=np.uint8)
        night[:, :450] = (128, 108, 12)  # brighter shallow night shelf (left)
        night[:, 450:] = (84, 58, 12)    # deeper darker night ocean (right)
        oc_n = np.full((720, 1280), 255, dtype=np.uint8)
        # Indigo-shifted surface wave lace (H > bg_H) at (900, 180) must be rejected by night_rim.
        cv_mod.cv2.ellipse(night, (900, 180), (26, 12), 0, 0, 360, (112, 68, 22), 4)
        # Real cyan-shifted night_rim fish (H <= bg_H) at (760, 360) must be detected.
        cv_mod.cv2.ellipse(night, (760, 360), (26, 12), 0, 0, 360, (112, 82, 22), 4)
        # Real 2D dark primary fish at (260, 320) in shallow night water must be detected.
        cv_mod.cv2.ellipse(night, (260, 320), (24, 14), 0, 0, 360, (96, 56, 8), -1)

        dets_n = cv_mod.detect_fish_shadows(night, ocean_mask=oc_n)
        self.assertFalse(
            any(420 <= f.cx <= 500 for f in dets_n),
            f"1D reef drop-off step falsely detected as fish: {dets_n}",
        )
        self.assertFalse(
            any(abs(f.cx - 900) <= 40 and abs(f.cy - 180) <= 35 for f in dets_n),
            f"indigo surface wave lace falsely detected as night_rim fish: {dets_n}",
        )
        self.assertTrue(
            any(f.source == "night_rim" and abs(f.cx - 760) <= 30 and abs(f.cy - 360) <= 30 for f in dets_n),
            f"real cyan night_rim fish missed: {dets_n}",
        )
        self.assertTrue(
            any(abs(f.cx - 260) <= 30 and abs(f.cy - 320) <= 30 for f in dets_n),
            f"real 2D dark night fish missed: {dets_n}",
        )

        # 2. Dark moonlit beach sand (H ~ 114, S ~ 28, V ~ 77, B - G ~ 6) must NOT pass dusk_ocean.
        dark_sand = np.full((720, 1280, 3), (77, 71, 63), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(cv_mod.segment_open_ocean(dark_sand))), 0)

        # 3. Slate-sunset ocean (R/B ~ 0.80, B - G ~ 9) MUST segment as ocean and detect a dark fish.
        slate = np.full((720, 1280, 3), (96, 87, 77), dtype=np.uint8)
        cv_mod.cv2.ellipse(slate, (640, 260), (22, 13), 0, 0, 360, (56, 49, 44), -1)
        oc_s = cv_mod.segment_open_ocean(slate)
        self.assertGreater(int(np.count_nonzero(oc_s)), 500000)
        dets_s = cv_mod.detect_fish_shadows(slate, ocean_mask=oc_s)
        self.assertTrue(
            any(f.source == "dusk_chroma" and abs(f.cx - 640) <= 30 and abs(f.cy - 260) <= 30 for f in dets_s),
            f"dark fish in slate-sunset ocean missed: {dets_s}",
        )


class TestBazaarCompetitionAvoidance(unittest.TestCase):
    def _make_bazaar_scene(self) -> np.ndarray:
        """Build a synthetic 1280x720 Galactic Bazaar royal-blue canal + right-side bridge scene."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[75:410, :] = (145, 95, 4)     # royal-blue artificial canal (H~100, S~248, R=4)
        frame[410:, :] = (165, 160, 175)    # stone plaza + curb below canal
        frame[:75, :] = (120, 130, 140)     # top plaza / HUD band
        # Periwinkle-indigo bridge deck on the right (H~116, S~155, V~205, R~80).
        frame[90:520, 960:1240] = (205, 110, 80)
        return frame

    def test_detect_bazaar_other_player_cast_vision_invariants(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        import bazaar_fishing_vision as bv_mod

        base = self._make_bazaar_scene()
        # 1. Clean canal with floating white nickname glyphs + dark UI toast must NOT trigger.
        clean = base.copy()
        # Three small disconnected white glyph boxes (simulating "总常哭" overhead nickname).
        for gx in (760, 780, 800):
            cv_mod.cv2.rectangle(clean, (gx, 210), (gx + 14, 226), (240, 240, 240), 1)
        # Dark pill toast banner with bright white text over canal water.
        cv_mod.cv2.rectangle(clean, (510, 165), (750, 205), (42, 42, 42), -1)
        cv_mod.cv2.line(clean, (535, 185), (725, 185), (242, 242, 242), 2)
        self.assertIsNone(bv_mod.detect_bazaar_other_player_cast(clean, active_side="left"))

        # 2. Another player's curved pure-white fishing line on the active side triggers "line".
        with_line = base.copy()
        pts = np.array([[360, 175], [415, 225], [480, 255], [525, 248]], dtype=np.int32)
        cv_mod.cv2.polylines(with_line, [pts], False, (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        hit_line = bv_mod.detect_bazaar_other_player_cast(with_line, active_side="left")
        self.assertIsNotNone(hit_line)
        self.assertEqual(hit_line.kind, "line")

        # 3. Cast strictly on the opposite side of the bridge is ignored when active_side="left".
        opp_side = base.copy()
        opp_side[90:520, 740:980] = (205, 110, 80)  # place bridge in mid-right, canal on both sides
        opp_side[90:410, 980:1260] = (145, 95, 4)
        cv_mod.cv2.line(opp_side, (1040, 170), (1180, 270), (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        self.assertIsNone(bv_mod.detect_bazaar_other_player_cast(opp_side, active_side="left"))
        self.assertIsNotNone(bv_mod.detect_bazaar_other_player_cast(opp_side, active_side="right"))

        # 4. Coral-red floating bobber triggers "bobber" even when line checking is disabled.
        with_bob = base.copy()
        cv_mod.cv2.circle(with_bob, (470, 235), 7, (70, 90, 235), -1)
        hit_bob = bv_mod.detect_bazaar_other_player_cast(
            with_bob, active_side="left", allow_line_check=False
        )
        self.assertIsNotNone(hit_bob)
        self.assertEqual(hit_bob.kind, "bobber")

        # 5. Our own aiming reticle + aim corridor is cleanly masked out (zero self-trigger),
        #    while another player's line outside our reticle still triggers immediately.
        own_aim = base.copy()
        rx, ry = 520, 245
        cv_mod.cv2.ellipse(own_aim, (rx, ry), (64, 42), 0, 0, 360, (245, 245, 245), 3)
        cv_mod.cv2.line(own_aim, (640, 385), (rx, ry), (245, 245, 245), 2)
        aim_cache = bv_mod.build_bazaar_other_cast_cache(own_aim, active_side="left", aiming=True)
        self.assertIsNotNone(aim_cache)
        self.assertIsNone(
            bv_mod.detect_bazaar_other_player_cast(
                own_aim,
                active_side="left",
                exclude_reticle_xy=(float(rx), float(ry)),
                cache=aim_cache,
            )
        )
        # With allow_line_check=False (transient ret is None), own white reticle never self-triggers.
        self.assertIsNone(
            bv_mod.detect_bazaar_other_player_cast(
                own_aim,
                active_side="left",
                allow_line_check=False,
                cache=aim_cache,
            )
        )
        # Adding another player's cast line on the left triggers immediately during aiming.
        both_aim = own_aim.copy()
        cv_mod.cv2.line(both_aim, (260, 160), (380, 260), (248, 248, 248), 2, cv_mod.cv2.LINE_AA)
        hit_during_aim = bv_mod.detect_bazaar_other_player_cast(
            both_aim,
            active_side="left",
            exclude_reticle_xy=(float(rx), float(ry)),
            cache=aim_cache,
        )
        self.assertIsNotNone(hit_during_aim)
        self.assertEqual(hit_during_aim.kind, "line")

    def test_aim_and_cast_reticle_abort_check_cancels_without_opportunistic_hit(self) -> None:
        target = _fish(480, 260, dist=200, source="primary")
        # Even though the reticle starts on "hit" AND crosses another "hit" while dragging down,
        # abort_check must cancel strictly onto "red" dry land without ever casting.
        ret_seq = iter([
            CastReticle("hit", 480, 260, 0.95, 0.96, 0, 200),
            CastReticle("hit", 480, 340, 0.95, 0.94, 0, 190),
            CastReticle("red", 480, 440, 0.20, 0.65, 0, 500),
        ])
        coastal = SimpleNamespace(detect_cast_reticle=lambda _f, **kw: next(ret_seq, None))
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        fvision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
        moves: list[tuple[int, int]] = []
        holds: list[bool] = []

        with (
            patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", side_effect=lambda _a, h, **_kw: (holds.append(h), True)[1]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=target,
                ocean_side="left",
                cancel_direction="down",
                abort_check=lambda _frame, _ret: "other_player_cast",
            )

        self.assertEqual(res.status, "cancelled")
        self.assertEqual(res.cancel_reason, "other_player_cast")
        self.assertEqual(moves, [(0, 240), (0, 240)])
        self.assertEqual(holds, [True, False])

    def test_bazaar_spot_abandons_before_and_during_aim_on_other_player_cast(self) -> None:
        from action import bazaar_bridge_fishing as bf_mod
        from bazaar_fishing_vision import BazaarOtherCastHit

        action = bf_mod.BazaarBridgeFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: frame,
            sleep=lambda _s: None,
            find_text=lambda *a, **kw: None,
            press_key=lambda *a, **kw: None,
            log=lambda msg, **kw: logs.append(msg),
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None)
        coastal = SimpleNamespace()
        fvision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
        detector = SimpleNamespace(detect=lambda _f: None)
        food_vision = SimpleNamespace(ready=False)
        submitted: list[str] = []
        sampler = SimpleNamespace(
            maybe_capture_lighting_shift=lambda _f: None,
            submit=lambda _f, ev: submitted.append(ev),
        )

        # Case 1: Pre-aim detection immediately abandons spot without aiming.
        aim_called = {"n": 0}
        with (
            patch.object(
                bf_mod,
                "detect_bazaar_other_player_cast",
                return_value=BazaarOtherCastHit("line", 460.0, 220.0, 120.0),
            ),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                side_effect=lambda *a, **kw: aim_called.__setitem__("n", aim_called["n"] + 1),
            ),
        ):
            status, c_add, cast_add, eat_add = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_vision,
                sampler,
                side="left",
                spot_label="南岸西角",
                max_catches=0,
                catches=0,
                casts=0,
                bite_timeout=18.0,
                reel_timeout=45.0,
                auto_eat=True,
                record_harvest=True,
                avoid_competition=True,
                harvest_counts=Counter(),
            )
        self.assertEqual((status, c_add, cast_add, eat_add), ("avoided", 0, 0, 0))
        self.assertEqual(aim_called["n"], 0)
        self.assertEqual(submitted, [])

        # Case 2: Mid-aim abort returns "avoided" immediately without retrying or submitting cast_escape.
        fish = _fish(600, 280, dist=170, source="primary")
        with (
            patch.object(bf_mod, "detect_bazaar_other_player_cast", return_value=None),
            patch.object(bf_mod, "detect_bazaar_canal_fish", return_value=[fish]),
            patch.object(
                bf_mod,
                "aim_and_cast_reticle",
                return_value=cv_mod.AimResult("cancelled", frame, (600, 280), cancel_reason="other_player_cast"),
            ) as mock_aim,
        ):
            status2, c2, cast2, eat2 = action._fish_current_spot(
                rt,
                adapter,
                coastal,
                fvision,
                detector,
                food_vision,
                sampler,
                side="left",
                spot_label="南岸西角",
                max_catches=0,
                catches=0,
                casts=0,
                bite_timeout=18.0,
                reel_timeout=45.0,
                auto_eat=True,
                record_harvest=True,
                avoid_competition=True,
                harvest_counts=Counter(),
            )
        self.assertEqual((status2, c2, cast2, eat2), ("avoided", 0, 0, 0))
        self.assertEqual(mock_aim.call_count, 1)
        self.assertIsNotNone(mock_aim.call_args.kwargs.get("abort_check"))
        self.assertEqual(submitted, [])


class TestCoastalEndRecoveryAndNavigation(unittest.TestCase):
    def test_analyze_coastline_front_and_inland_ocean_ratios(self) -> None:
        if not hasattr(cv_mod.cv2, "connectedComponentsWithStats"):
            self.skipTest("requires real OpenCV runtime")
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Clean straight left-side ocean (x < 500): low front_ocean_ratio and zero inland_ocean_ratio.
        straight_left = np.zeros((720, 1280), dtype=np.uint8)
        straight_left[90:650, :500] = 255
        st_clean = cv_mod.analyze_coastline(dummy, "left", ocean_mask=straight_left)
        self.assertTrue(st_clean.has_ahead_coast)
        self.assertIsNotNone(st_clean.steer_err_x)
        self.assertLess(abs(st_clean.steer_err_x), 15.0)
        self.assertLess(st_clean.front_ocean_ratio, 0.15)
        self.assertEqual(st_clean.inland_ocean_ratio, 0.0)

        # 2. Shallow-shoal cape / transparent end AirWall: deep ocean fills top-center ahead.
        cape = np.zeros((720, 1280), dtype=np.uint8)
        cape[90:290, :] = 255
        cape[290:650, :480] = 255
        st_cape = cv_mod.analyze_coastline(dummy, "left", ocean_mask=cape)
        self.assertGreater(st_cape.front_ocean_ratio, 0.75)

        # 3. Mid-turnaround view rotated only ~70-100 deg: ocean still covers both halves -> high inland_ocean_ratio.
        mid_turn = np.zeros((720, 1280), dtype=np.uint8)
        mid_turn[100:520, 150:1130] = 255
        st_mid = cv_mod.analyze_coastline(dummy, "right", ocean_mask=mid_turn)
        self.assertGreater(st_mid.inland_ocean_ratio, 0.30)

    def test_turn_around_rejects_premature_airwall_lock_and_holds_to_verify(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        yaw_moves: list[int] = []
        key_events: list[tuple[str, object]] = []

        class _TurnAdapter:
            bindings = {"backward": "S", "left": "A", "right": "D", "forward": "W"}

            def release(self):
                key_events.append(("release", None))

            def check(self):
                pass

            def _down(self, b):
                key_events.append(("down", b))

            def _up(self, b):
                key_events.append(("up", b))

            def wait(self, s, restore=False):
                key_events.append(("wait", round(s, 2)))

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
        )

        # Sequence of CoastlineState returned starting at step=4:
        # - step 4: looks aligned by steer_err_x alone, but inland_ocean_ratio=0.35 (still facing ocean/AirWall!) -> REJECT
        # - step 5: front_ocean_ratio=0.65 (still staring into open ocean ahead!) -> REJECT
        # - step 6: clean reverse coastline + hold-to-verify frame -> ACCEPT WITHOUT EXTRA BLIND STEP!
        states = iter([
            cv_mod.CoastlineState("right", 0.45, 780.0, 780.0, 0.0, 12, 10, True, front_ocean_ratio=0.30, inland_ocean_ratio=0.35),
            cv_mod.CoastlineState("right", 0.50, 780.0, 780.0, 0.0, 12, 10, True, front_ocean_ratio=0.65, inland_ocean_ratio=0.05),
            cv_mod.CoastlineState("right", 0.35, 790.0, 780.0, 7.2, 12, 10, True, front_ocean_ratio=0.18, inland_ocean_ratio=0.02),
            cv_mod.CoastlineState("right", 0.35, 795.0, 785.0, 12.0, 12, 10, True, front_ocean_ratio=0.20, inland_ocean_ratio=0.03),
        ])

        with (
            patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            patch.object(cf_mod, "analyze_coastline", side_effect=lambda *a, **kw: next(states)),
        ):
            new_side = action._turn_around(
                rt,
                _TurnAdapter(),
                "left",
                desired_offset_px=140.0,
                recovery_level=0,
            )

        self.assertEqual(new_side, "right")
        # Exactly 6 steps of -175 (stopped immediately on step 6 after hold-to-verify, zero overshoot!)
        self.assertEqual(yaw_moves, [-175] * 6)
        # Level 0 backs straight ("S") then briefly sidesteps inland ("D" when old ocean was left).
        self.assertIn(("down", "S"), key_events)
        self.assertIn(("down", "D"), key_events)

    def test_turn_around_rewinds_to_best_heading_and_escalates_recovery(self) -> None:
        action = cf_mod.CoastalFishingAction()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        yaw_moves: list[int] = []
        held_keys: list[str] = []

        class _TurnAdapter:
            bindings = {"backward": "S", "left": "A", "right": "D", "forward": "W"}

            def release(self):
                pass

            def check(self):
                pass

            def _down(self, b):
                held_keys.append(b)

            def _up(self, b):
                pass

            def wait(self, s, restore=False):
                pass

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=lambda _s: None,
            log=lambda *a, **kw: None,
        )

        # Case 1: Strict lock never triggers (e.g. inland_ocean_ratio stays 0.22), best heading occurs at step 9.
        # Full sweep is 18 steps, so it must rewind exactly 18 - 9 = 9 steps in the opposite direction!
        step_counter = {"n": 0}

        def _fake_analyze(*_a, **_kw):
            step_counter["n"] += 1
            step = step_counter["n"] + 3  # checked starting at step 4
            err = 12.0 if step == 9 else 240.0
            return cv_mod.CoastlineState("left", 0.35, 500.0, 500.0, err, 10, 8, True, front_ocean_ratio=0.35, inland_ocean_ratio=0.22)

        with (
            patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            patch.object(cf_mod, "analyze_coastline", side_effect=_fake_analyze),
        ):
            new_side = action._turn_around(rt, _TurnAdapter(), "right", desired_offset_px=140.0, recovery_level=0)

        self.assertEqual(new_side, "left")
        self.assertEqual(yaw_moves, [175] * 18 + [-175] * 9)

        # Case 2: Escalation level 2 walks forward ("W") inland out of a persistent pocket before reversing.
        held_keys.clear()
        yaw_moves.clear()
        ok_state = cv_mod.CoastlineState("right", 0.35, 780.0, 780.0, 0.0, 12, 10, True, front_ocean_ratio=0.15, inland_ocean_ratio=0.02)
        with (
            patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: (yaw_moves.append(dx) if dy == 0 else None, True)[1]),
            patch.object(cf_mod, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
            patch.object(cf_mod, "analyze_coastline", return_value=ok_state),
        ):
            action._turn_around(rt, _TurnAdapter(), "left", desired_offset_px=140.0, recovery_level=2)

        self.assertIn("W", held_keys)
        self.assertIn("D", held_keys)
        # Rotated inland (+175 x 7) before locking on reverse coast (-175 x 1)
        self.assertEqual(yaw_moves[:7], [175] * 7)

    def test_strict_solid_releases_without_lead_nudge_and_graded_cancel_cooldown(self) -> None:
        import navigation.controller as nav_ctrl
        import task_control as tc_mod

        self.assertEqual(cf_mod._cancel_fish_cooldown_s("no_reticle"), 0.35)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("on_target_miss"), 1.5)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("out_of_range"), 2.4)
        self.assertEqual(cf_mod._cancel_fish_cooldown_s("timeout"), 2.4)

        # In strict coastal mode, even if a fast swimming fish built up velocity (>= 32 px/s)
        # across earlier frames, the first solid ring ("hit") must release immediately with NO
        # extra lead_nudge camera move.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        oc = np.full((720, 1280), 255, dtype=np.uint8)
        moves: list[tuple[int, int]] = []
        t_val = {"now": 10.0}

        def _sleep(sec: float):
            t_val["now"] += sec

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture=lambda: frame,
            sleep=_sleep,
            log=lambda *a, **kw: None,
            find_text=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(check=lambda: None, release=lambda: None, buttons=set())
        fvision = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)

        ret_seq = iter([
            cv_mod.CastReticle("miss", 400, 340, 0.90, 0.50, 16, 40),
            cv_mod.CastReticle("miss", 440, 340, 0.90, 0.52, 16, 40),
            cv_mod.CastReticle("miss", 500, 340, 0.90, 0.54, 16, 40),
            cv_mod.CastReticle("hit", 560, 340, 0.95, 0.96, 0, 190),
        ])
        fish_seq = iter([
            [_fish(520, 340, dist=180)],
            [_fish(560, 340, dist=180)],
            [_fish(600, 340, dist=180)],
        ])
        coastal = SimpleNamespace(
            reticle_ready=True,
            detect_cast_reticle=lambda _f, hint_xy=None: next(ret_seq),
        )
        with (
            patch.object(cv_mod, "segment_open_ocean", return_value=oc),
            patch.object(cv_mod, "detect_fish_shadows", side_effect=lambda *a, **kw: next(fish_seq)),
            patch.object(nav_ctrl, "relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch.object(tc_mod.task_time, "monotonic", side_effect=lambda: t_val["now"]),
        ):
            res = cv_mod.aim_and_cast_reticle(
                rt,
                adapter,
                coastal,
                fvision,
                mode="strict",
                initial_target=_fish(480, 340, dist=180),
                ocean_side="left",
            )
        self.assertEqual(res.status, "hit_cast")
        self.assertEqual(res.drop_xy, (560, 340))
        # Exactly 3 tracking moves during the 3 "miss" frames, and ZERO extra lead_nudge on "hit".
        self.assertEqual(len(moves), 3)


class TestCoastalFishSightingMemory(unittest.TestCase):
    def test_gold_rim_marks_dusk_and_night_bodies_at_body_center(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")

        def dusk(arc_deg: int) -> np.ndarray:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[:, :360] = (68, 62, 138)
            frame[:, 360:430] = (145, 118, 138)
            frame[:, 430:560] = (62, 92, 48)
            frame[:, 560:] = (64, 52, 46)
            cv_mod.cv2.ellipse(frame, (920, 300), (36, 16), 0, 0, 360, (74, 56, 36), -1)
            if arc_deg:
                cv_mod.cv2.ellipse(frame, (920, 300), (42, 22), 0, 200, 200 + arc_deg, (150, 215, 200), 2)
            return frame

        def night(arc_deg: int) -> np.ndarray:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[:, :] = (80, 52, 14)
            cv_mod.cv2.ellipse(frame, (820, 300), (28, 12), 0, 0, 360, (108, 76, 22), 4)
            if arc_deg:
                cv_mod.cv2.ellipse(frame, (820, 300), (34, 18), 0, 200, 200 + arc_deg, (165, 224, 204), 2)
            return frame

        for label, build, body_xy, body_source in (
            ("dusk", dusk, (920.0, 300.0), "dusk_chroma"),
            ("night", night, (820.0, 300.0), "night_rim"),
        ):
            # No rim: an ordinary fish stays ordinary.
            plain = build(0)
            fishes = cv_mod.detect_fish_shadows(plain, ocean_mask=cv_mod.segment_open_ocean(plain))
            self.assertEqual(len(fishes), 1, f"{label}: {fishes}")
            self.assertFalse(fishes[0].is_gold, f"{label}: {fishes}")

            # Faint rim (too small to stand alone) and partial rim (off to one side of the body):
            # both must upgrade the detected body to gold and keep the aim point on the body.
            for arc in (20, 60):
                rimmed = build(arc)
                fishes = cv_mod.detect_fish_shadows(rimmed, ocean_mask=cv_mod.segment_open_ocean(rimmed))
                self.assertEqual(len(fishes), 1, f"{label} arc={arc}: {fishes}")
                self.assertTrue(fishes[0].is_gold, f"{label} arc={arc}: {fishes}")
                self.assertEqual(fishes[0].source, body_source)
                self.assertAlmostEqual(fishes[0].cx, body_xy[0], delta=10.0)
                self.assertAlmostEqual(fishes[0].cy, body_xy[1], delta=10.0)

    def test_ready_fish_shadows_does_not_let_far_shadow_hide_near_one(self) -> None:
        far_ahead = _fish(700, 150, dist=470)
        near = _fish(520, 330, dist=420)
        self.assertEqual(cv_mod.ready_fish_shadows([far_ahead, near], "all"), [near])
        self.assertEqual(cv_mod.ready_fish_shadows([far_ahead], "all"), [])
        # A far shadow within 400 px is castable even near the top of the screen.
        close_top = _fish(660, 160, dist=300)
        self.assertEqual(cv_mod.ready_fish_shadows([close_top], "all"), [close_top])
        # gold_priority deliberately walks up to a far gold shadow instead of settling for a near ordinary one.
        far_gold = _fish(700, 150, dist=470, is_gold=True)
        self.assertEqual(cv_mod.ready_fish_shadows([far_gold, near], "gold_priority"), [])
        self.assertEqual(cv_mod.ready_fish_shadows([far_gold, near], "all"), [near])

    def test_sighting_tracker_confirms_only_same_place_and_tolerates_one_gap(self) -> None:
        tracker = cv_mod.FishSightingTracker()
        fish = _fish(500, 300, dist=180)
        moved = _fish(520, 306, dist=170)
        other = _fish(900, 250, dist=310)
        other_moved = _fish(890, 262, dist=300)

        # Same fish drifting a little between two frames -> confirmed on the second.
        self.assertEqual(tracker.observe([fish], 10.0), (fish, 1))
        self.assertEqual(tracker.observe([moved], 10.2), (moved, 2))
        self.assertEqual(tracker.unconfirmed_frames, 0)

        # Glints hopping between unrelated places never reach a second sighting, and the
        # run of unconfirmed frames is reported so the patrol can keep walking through them.
        tracker.clear_sightings()
        hops = [
            _fish(300, 200, dist=400),
            _fish(900, 480, dist=270),
            _fish(420, 520, dist=240),
            _fish(760, 180, dist=270),
        ]
        for i, glint in enumerate(hops):
            self.assertEqual(tracker.observe([glint], 20.0 + 0.2 * i), (glint, 1))
            self.assertEqual(tracker.unconfirmed_frames, i + 1)

        # A fish already seen in place wins over a newly appeared shadow ranked ahead of it.
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([fish], 30.0), (fish, 1))
        self.assertEqual(tracker.observe([other, moved], 30.2), (moved, 2))

        # Two real fish whose detections flicker alternately still confirm (each is followed
        # separately and survives one empty frame of its own).
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([fish], 35.0), (fish, 1))
        self.assertEqual(tracker.observe([other], 35.2), (other, 1))
        self.assertEqual(tracker.observe([moved], 35.4), (moved, 2))
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([fish], 36.0), (fish, 1))
        self.assertEqual(tracker.observe([other], 36.2), (other, 1))
        self.assertEqual(tracker.observe([other_moved], 36.4), (other_moved, 2))

        # One empty frame (surf over the fish) keeps the count; two in a row drop it.
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([fish], 40.0), (fish, 1))
        self.assertIsNone(tracker.observe([], 40.2))
        self.assertEqual(tracker.observe([moved], 40.4), (moved, 2))
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([fish], 50.0), (fish, 1))
        self.assertIsNone(tracker.observe([], 50.2))
        self.assertIsNone(tracker.observe([], 50.4))
        self.assertEqual(tracker.unconfirmed_frames, 0)
        self.assertEqual(tracker.observe([moved], 50.6), (moved, 1))

        # Steering yaw or a pitch nudge between frames moves the scene, so the match radius
        # loosens with it instead of losing the fish being confirmed.
        far_fish = _fish(240, 300, dist=418)
        swung = _fish(240, 440, dist=400)
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([far_fish], 60.0), (far_fish, 1))
        self.assertEqual(tracker.observe([swung], 60.1), (swung, 1))
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([far_fish], 61.0), (far_fish, 1))
        tracker.note_yaw(-90)
        self.assertEqual(tracker.observe([swung], 61.1), (swung, 2))
        tracker.clear_sightings()
        self.assertEqual(tracker.observe([far_fish], 62.0), (far_fish, 1))
        tracker.note_pitch(120)
        self.assertEqual(tracker.observe([swung], 62.1), (swung, 2))

    def test_sighting_tracker_ignores_only_the_rejected_spot(self) -> None:
        tracker = cv_mod.FishSightingTracker()
        false_spot = _fish(500, 300, dist=180)
        real_fish = _fish(820, 260, dist=240)

        tracker.reject(500, 300, now=100.0, walk_time=20.0, ttl_s=6.0, radius=120.0)
        # Right after the cancel: only the rejected spot is ignored, the other fish stays castable.
        self.assertEqual(
            tracker.filter_rejected([false_spot, real_fish], now=100.1, walk_time=20.0),
            [real_fish],
        )
        # While walking, the rejected spot scrolls down-screen (~45 px/s) and stays ignored there.
        scrolled = _fish(505, 300 + 45 * 3, dist=190)
        self.assertEqual(
            tracker.filter_rejected([scrolled, real_fish], now=103.5, walk_time=23.0),
            [real_fish],
        )
        # A new shadow well ahead of the scrolled-away spot is not suppressed.
        fresh_ahead = _fish(500, 160, dist=295)
        self.assertEqual(
            tracker.filter_rejected([fresh_ahead], now=103.5, walk_time=23.0),
            [fresh_ahead],
        )
        # The memory expires.
        self.assertEqual(
            tracker.filter_rejected([scrolled], now=106.5, walk_time=23.0),
            [scrolled],
        )

        # A large net steering yaw makes the remembered position unreliable: the tracker stops
        # guessing where the spot went and pauses the whole sea for the rest of the spot's
        # ignore time, exactly as the patrol did before it had a position memory.
        tracker.reset()
        tracker.reject(300, 300, now=200.0, walk_time=30.0, ttl_s=2.4, radius=110.0)
        at_spot = _fish(300, 300, dist=360)
        tracker.note_yaw(40)
        tracker.note_yaw(-40)
        self.assertEqual(tracker.filter_rejected([at_spot, real_fish], now=200.5, walk_time=30.0), [real_fish])
        tracker.note_yaw(130)
        self.assertEqual(tracker.filter_rejected([at_spot, real_fish], now=200.6, walk_time=30.0), [])
        self.assertEqual(
            tracker.filter_rejected([at_spot, real_fish], now=202.5, walk_time=30.0),
            [at_spot, real_fish],
        )

        # Turning around invalidates every remembered screen position.
        tracker.reject(500, 300, now=300.0, walk_time=40.0, ttl_s=6.0)
        tracker.reset()
        self.assertEqual(tracker.filter_rejected([false_spot], now=300.1, walk_time=40.0), [false_spot])

        # Zero TTL records nothing.
        tracker.reject(500, 300, now=400.0, walk_time=50.0, ttl_s=0.0)
        self.assertEqual(tracker.filter_rejected([false_spot], now=400.1, walk_time=50.0), [false_spot])

    def test_failed_aim_spot_gets_one_retry_then_a_longer_ignore(self) -> None:
        tracker = cv_mod.FishSightingTracker()
        spot = _fish(330, 300, dist=332)
        pause_s = cf_mod._cancel_fish_cooldown_s("on_target_miss")

        # First failed aim: the spot is ignored only as long as the whole sea used to be paused,
        # so a real fish that the reticle merely failed to lock is retried just as before.
        self.assertFalse(
            tracker.reject(330, 300, now=10.0, walk_time=5.0, ttl_s=pause_s, radius=110.0, repeat_ttl_s=6.0)
        )
        self.assertEqual(tracker.filter_rejected([spot], now=10.0 + pause_s - 0.1, walk_time=5.0), [])
        scrolled = _fish(330, 300 + 45 * 1.2, dist=310)
        self.assertEqual(
            tracker.filter_rejected([scrolled], now=10.0 + pause_s + 0.1, walk_time=6.2),
            [scrolled],
        )

        # Second failed aim at the same (walk-scrolled) spot: now it is ignored for longer.
        self.assertTrue(
            tracker.reject(
                scrolled.cx, scrolled.cy, now=14.0, walk_time=6.4, ttl_s=pause_s, radius=110.0, repeat_ttl_s=6.0
            )
        )
        later = _fish(330, scrolled.cy + 45 * 3, dist=260)
        self.assertEqual(tracker.filter_rejected([later], now=18.5, walk_time=9.4), [])
        self.assertEqual(tracker.filter_rejected([later], now=20.1, walk_time=9.4), [later])

        # A failed aim somewhere else is a first failure again, and non-miss cancels
        # (out of range / timeout) never escalate.
        self.assertFalse(
            tracker.reject(900, 250, now=21.0, walk_time=9.4, ttl_s=pause_s, radius=110.0, repeat_ttl_s=6.0)
        )
        tracker.reset()
        tracker.reject(330, 300, now=30.0, walk_time=10.0, ttl_s=2.4, radius=110.0)
        self.assertFalse(tracker.reject(330, 300, now=33.0, walk_time=10.0, ttl_s=2.4, radius=110.0))
        self.assertEqual(tracker.filter_rejected([spot], now=35.5, walk_time=10.0), [spot])

    def test_verify_fish_multi_angle_requires_shadow_to_persist_in_place(self) -> None:
        action = cf_mod.CoastalFishingAction()
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            sleep=lambda _s: None,
            capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8),
        )
        adapter = SimpleNamespace(check=lambda: None)
        patrol = _fish(500, 300, dist=185)
        settled = _fish(512, 304, dist=175)
        after_yaw = _fish(470, 322, dist=195)
        elsewhere = _fish(980, 250, dist=380)
        moves: list[tuple[int, int]] = []

        def verify(frames: list[list[FishShadow]], **kw):
            moves.clear()
            with (
                patch.object(cf_mod, "relative_camera", side_effect=lambda _c, dx, dy: (moves.append((dx, dy)), True)[1]),
                patch.object(cf_mod, "detect_fish_shadows", side_effect=frames),
            ):
                return action._verify_fish_multi_angle(rt, adapter, "left", **kw)

        # The same shadow seen before and after the yaw, slightly shifted -> confirmed.
        fish, yaw = verify([[settled], [after_yaw]], expect_xy=(patrol.cx, patrol.cy))
        self.assertIs(fish, after_yaw)
        self.assertEqual(yaw, -65)

        # The patrol shadow is gone on the settled frame; an unrelated shadow elsewhere must not
        # stand in for it (no camera move at all).
        fish, yaw = verify([[elsewhere]], expect_xy=(patrol.cx, patrol.cy))
        self.assertIsNone(fish)
        self.assertEqual(moves, [])

        # After the yaw only an unrelated shadow far away is visible (also on the retry frame):
        # rejected and the original yaw restored.
        fish, yaw = verify([[settled], [elsewhere], [elsewhere]], expect_xy=(patrol.cx, patrol.cy))
        self.assertIsNone(fish)
        self.assertEqual(yaw, 0)
        self.assertEqual(moves, [(-65, 0), (65, 0)])

        # With several settled shadows, the one that persists is picked, not just the first ranked.
        fish, yaw = verify([[elsewhere, settled], [after_yaw]])
        self.assertIs(fish, after_yaw)

        # The after-yaw place check depends on camera sensitivity: two place rejections in a row
        # switch it off for the session, falling back to the previous any-shadow confirmation.
        sightings = cv_mod.FishSightingTracker()
        rt.log = lambda *a, **kw: None
        far_swing = _fish(250, 560, dist=415)
        kw = {"expect_xy": (patrol.cx, patrol.cy), "sightings": sightings}
        fish, _ = verify([[settled], [far_swing], [far_swing]], **kw)
        self.assertIsNone(fish)
        self.assertTrue(sightings.yaw_gate_enabled)
        # A shadow found in place in between resets the count.
        fish, _ = verify([[settled], [after_yaw]], **kw)
        self.assertIs(fish, after_yaw)
        fish, _ = verify([[settled], [far_swing], [far_swing]], **kw)
        self.assertIsNone(fish)
        self.assertTrue(sightings.yaw_gate_enabled)
        fish, _ = verify([[settled], [far_swing], [far_swing]], **kw)
        self.assertIsNone(fish)
        self.assertFalse(sightings.yaw_gate_enabled)
        fish, yaw = verify([[settled], [far_swing]], **kw)
        self.assertIs(fish, far_swing)
        self.assertEqual(yaw, -65)
        # The settled-frame check uses no yaw and stays on; a reset (turnaround) keeps the switch.
        sightings.reset()
        fish, _ = verify([[elsewhere]], **kw)
        self.assertIsNone(fish)
        self.assertFalse(sightings.yaw_gate_enabled)
        # An empty after-yaw frame is not a place rejection.
        fresh = cv_mod.FishSightingTracker()
        for _ in range(3):
            fish, _ = verify([[settled], [], []], expect_xy=(patrol.cx, patrol.cy), sightings=fresh)
            self.assertIsNone(fish)
        self.assertTrue(fresh.yaw_gate_enabled)

    def test_patrol_casts_at_other_fish_right_after_a_confirmed_false_spot(self) -> None:
        # A false spot sits nearest to the player (ranked first on every frame) next to a real
        # fish. After the reticle proves the false spot is not a fish, the patrol must go for
        # the real fish straight away instead of pausing all detection and re-aiming at the
        # false spot again.
        false_spot = _fish(500, 300, dist=185)
        real_fish = _fish(820, 260, dist=240)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        scans = iter([[false_spot], [false_spot]])
        aims: list[tuple[FishShadow, float]] = []

        class _Runtime:
            stopped = False
            controller = object()

            def __init__(self, _context) -> None:
                pass

            def log(self, *_a, **_kw) -> None:
                pass

            def capture(self):
                return frame

            def sleep(self, seconds: float) -> None:
                clock["t"] += seconds

            def find_text(self, *_a, **_kw):
                return None

            def press_key(self, *_a, **_kw) -> None:
                pass

            def _foreground_input(self):
                return SimpleNamespace(
                    bindings={"forward": "W"},
                    check=lambda: None,
                    _up=lambda _b: None,
                    _down=lambda _b: None,
                    release=lambda: None,
                )

        def fake_detect(_frame, **_kw):
            clock["t"] += 0.5
            return next(scans, [false_spot, real_fish])

        def fake_aim(_rt, _adapter, _coastal, _fvision, **kw):
            target = kw["initial_target"]
            aims.append((target, clock["t"]))
            if target is false_spot:
                return cv_mod.AimResult(
                    "cancelled", frame, (500, 300), cancel_reason="on_target_miss", target_source="primary"
                )
            return cv_mod.AimResult("hit_cast", frame, (int(target.cx), int(target.cy)), target_source="primary")

        def fake_verify(_self, _rt, _adapter, _side, **kw):
            ex, ey = kw["expect_xy"]
            return (min((false_spot, real_fish), key=lambda f: abs(f.cx - ex) + abs(f.cy - ey)), 0)

        coast = cv_mod.CoastlineState("left", 0.4, 500.0, 500.0, 0.0, 10, 10, True)
        action = cf_mod.CoastalFishingAction()
        argv = SimpleNamespace(custom_action_param='{"max_catches": 1}')
        with (
            patch.object(cf_mod, "Runtime", _Runtime),
            patch.object(cf_mod, "FishingVision", lambda: SimpleNamespace(bite_ready=True, tool_tab_ready=False)),
            patch.object(cf_mod, "CoastalVision", lambda: SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "FoodVision", lambda: SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                lambda: SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda _f: None),
            ),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", lambda *a, **kw: True),
            patch.object(cf_mod, "relative_camera", lambda *a, **kw: True),
            patch.object(cf_mod, "segment_open_ocean", lambda *a, **kw: np.full((720, 1280), 255, dtype=np.uint8)),
            patch.object(cf_mod, "detect_ocean_side", lambda *a, **kw: "left"),
            patch.object(cf_mod, "detect_fish_shadows", fake_detect),
            patch.object(cf_mod, "analyze_coastline", lambda *a, **kw: coast),
            patch.object(cf_mod, "aim_and_cast_reticle", fake_aim),
            patch.object(cf_mod, "extract_shore_features", lambda *a, **kw: cv_mod.ShoreFeatures((), None)),
            patch.object(cf_mod, "coastal_walk_motion", lambda *a, **kw: (9.0, 1.0)),
            patch.object(cf_mod.task_time, "monotonic", lambda: clock["t"]),
            patch.object(cf_mod.CoastalFishingAction, "_ensure_stamina", lambda _s, _rt, _ad, _fv, fr, **kw: (True, 0, fr)),
            patch.object(cf_mod.CoastalFishingAction, "_verify_fish_multi_angle", fake_verify),
            patch.object(cf_mod.CoastalFishingAction, "_finish_cast_and_reel", lambda _s, *a, **kw: ("caught", 0)),
            patch("telemetry.record_task_metrics", lambda **kw: None),
        ):
            # Call the undecorated action body (the registration wrapper needs a live task session).
            result = cf_mod.CoastalFishingAction.run.__wrapped__(action, SimpleNamespace(), argv)

        self.assertTrue(result)
        self.assertEqual([target for target, _ in aims], [false_spot, real_fish])
        # The real fish is cast at well inside the old 1.5 s blanket pause plus re-confirmation.
        self.assertLess(aims[1][1] - aims[0][1], 2.0)


class TestCoastalPatrolStallDetection(unittest.TestCase):
    @staticmethod
    def _shore(texture: float, *, seed: int = 3) -> np.ndarray:
        """Tall top-down strip: deep ocean on the left, sand with grain of the given contrast."""
        rng = np.random.default_rng(seed)
        h, w = 1000, 1280
        img = np.empty((h, w, 3), dtype=np.float32)
        img[:] = (150, 200, 225)
        if texture > 0:
            low = cv_mod.cv2.resize(
                cv_mod.cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 3),
                (w, h),
            )
            low /= max(1e-6, float(low.std()))
            img += (texture * 7.0 * low + texture * 4.0 * rng.normal(0, 1, (h, w)).astype(np.float32))[:, :, None]
        img[:, :500] = (170, 130, 20)
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_walk_motion_is_judged_relative_to_shore_texture(self) -> None:
        if not hasattr(cv_mod.cv2, "cvtColor"):
            self.skipTest("requires real OpenCV runtime")
        for texture in (0.3, 1.0, 2.0):
            strip = self._shore(texture)
            prev = strip[200:920]
            walked = strip[182:902]  # shore scrolled 18 px down-screen (one 0.4 s patrol tick)
            motion, rel = cv_mod.coastal_walk_motion(prev, walked, ocean_side="left")
            self.assertIsNotNone(rel, f"texture={texture}")
            self.assertGreater(rel, 0.8, f"texture={texture}: walking looked static ({motion:.2f}, {rel:.2f})")
            still_motion, still_rel = cv_mod.coastal_walk_motion(prev, prev.copy(), ocean_side="left")
            self.assertLess(still_motion, 1.8)
            self.assertLess(still_rel, cv_mod.WALK_MOTION_STALL_RATIO, f"texture={texture}")
            # Static HUD pixels drawn on both frames do not make walking look like a stall.
            hud_prev, hud_walked = prev.copy(), walked.copy()
            for img in (hud_prev, hud_walked):
                img[520:720, 960:1280] = (40, 40, 40)  # bottom-right Z/Tab HUD corner
            _, hud_rel = cv_mod.coastal_walk_motion(hud_prev, hud_walked, ocean_side="left")
            self.assertGreater(hud_rel, 0.8)

        # The bug case: on smooth sand the absolute change while walking stays under the old
        # 1.8 stall threshold, but relative to the sand's own texture it is clearly movement.
        smooth = self._shore(0.3)
        motion, rel = cv_mod.coastal_walk_motion(smooth[200:920], smooth[182:902], ocean_side="left")
        self.assertLess(motion, 1.8)
        self.assertGreater(rel, 0.8)

        # Perfectly uniform sand cannot show movement either way: no verdict instead of "stalled".
        flat = self._shore(0.0)
        motion, rel = cv_mod.coastal_walk_motion(flat[200:920], flat[182:902], ocean_side="left")
        self.assertIsNone(rel)

    def _run_patrol(self, motion_value: tuple[float, float | None], duration_s: float) -> list[float]:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = {"t": 0.0}
        turns: list[float] = []

        class _Runtime:
            controller = object()

            def __init__(self, _context) -> None:
                pass

            @property
            def stopped(self) -> bool:
                return clock["t"] >= duration_s

            def log(self, *_a, **_kw) -> None:
                pass

            def capture(self):
                clock["t"] += 0.05
                return frame

            def sleep(self, seconds: float) -> None:
                clock["t"] += seconds

            def find_text(self, *_a, **_kw):
                return None

            def press_key(self, *_a, **_kw) -> None:
                pass

            def _foreground_input(self):
                return SimpleNamespace(
                    bindings={"forward": "W"},
                    check=lambda: None,
                    _up=lambda _b: None,
                    _down=lambda _b: None,
                    release=lambda: None,
                )

        def fake_turn(_self, _rt, _adapter, side, **_kw):
            turns.append(clock["t"])
            return "right" if side == "left" else "left"

        coast = cv_mod.CoastlineState("left", 0.4, 500.0, 500.0, 0.0, 10, 10, True)
        with (
            patch.object(cf_mod, "Runtime", _Runtime),
            patch.object(cf_mod, "FishingVision", lambda: SimpleNamespace(bite_ready=True, tool_tab_ready=False)),
            patch.object(cf_mod, "CoastalVision", lambda: SimpleNamespace(reticle_ready=True)),
            patch.object(cf_mod, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None)),
            patch.object(cf_mod, "FoodVision", lambda: SimpleNamespace(ready=False)),
            patch.object(
                cf_mod,
                "CoastalSampleCollector",
                lambda: SimpleNamespace(submit=lambda *a, **kw: None, maybe_capture_lighting_shift=lambda _f: None),
            ),
            patch.object(cf_mod, "ensure_fishing_rod_equipped", lambda *a, **kw: True),
            patch.object(cf_mod, "relative_camera", lambda *a, **kw: True),
            patch.object(cf_mod, "segment_open_ocean", lambda *a, **kw: np.full((720, 1280), 255, dtype=np.uint8)),
            patch.object(cf_mod, "detect_ocean_side", lambda *a, **kw: "left"),
            patch.object(cf_mod, "detect_fish_shadows", lambda *a, **kw: []),
            patch.object(cf_mod, "analyze_coastline", lambda *a, **kw: coast),
            patch.object(cf_mod, "extract_shore_features", lambda *a, **kw: cv_mod.ShoreFeatures((), None)),
            patch.object(cf_mod, "coastal_walk_motion", lambda *a, **kw: motion_value),
            patch.object(cf_mod.task_time, "monotonic", lambda: clock["t"]),
            patch.object(cf_mod.CoastalFishingAction, "_ensure_stamina", lambda _s, _rt, _ad, _fv, fr, **kw: (True, 0, fr)),
            patch.object(cf_mod.CoastalFishingAction, "_turn_around", fake_turn),
            patch("telemetry.record_task_metrics", lambda **kw: None),
        ):
            cf_mod.CoastalFishingAction.run.__wrapped__(
                cf_mod.CoastalFishingAction(), SimpleNamespace(), SimpleNamespace(custom_action_param="{}")
            )
        return turns

    def test_patrol_keeps_walking_on_smooth_sand_and_still_turns_at_a_real_stall(self) -> None:
        # Smooth sand while walking: small absolute change, but clearly moving relative to texture.
        self.assertEqual(self._run_patrol((1.1, 1.05), 30.0), [])
        # Uniform sand: no verdict, so no turnaround either.
        self.assertEqual(self._run_patrol((0.0, None), 30.0), [])
        # Textured shore that stopped moving (blocked at a pier or rock wall): still turns around.
        turns = self._run_patrol((0.2, 0.05), 12.0)
        self.assertGreaterEqual(len(turns), 1)
        self.assertLess(turns[0], 6.0)


if __name__ == "__main__":
    unittest.main()
