"""Top-down coastal patrol auto-fishing state machine for 《星布谷地》(Petit Planet).

Workflow:
1. Camera pitch lock (`最俯视视角`): Push camera pitch down to full top-down view and
   detect which side of the screen holds the deep ocean (`"left"` or `"right"`).
2. Coastline visual-servoing patrol (`沿海岸分界线巡逻`): Walk forward along the beach /
   shallow coral shoal while pure-pursuit camera yaw keeps the deep-water drop-off
   boundary aligned at a steady offset from screen center.
3. Fish spotting & closed-loop aiming (`鱼影发现与抛竿点闭环瞄准`):
   - Continuously scan open deep ocean for dark fish silhouettes and fish schools.
   - When a castable fish enters the mid-screen zone, stop walking and hold Left Mouse
     Button to reveal the 2D cast reticle (camera locks while aiming).
   - Steer the reticle onto the fish with self-calibrating proportional mouse deltas
     until the reticle transitions from dashed (`miss`) to solid glowing ring (`hit`),
     then release immediately to cast.
   - If the fish is out of cast range, drag the reticle onto land (`red`) to cancel
     cleanly (or retract immediately if cast), then continue patrolling.
4. Fishing takeover (`自动咬钩与红线防断线收线`): Hand off to shared `FishingVision` +
   `run_reel_loop` (using top-down water-band bounds), auto-dismiss new-catch dialogue,
   record OCR harvest counts, restore top-down pitch, and resume patrolling.
5. Stall turnaround & stamina guard (`卡阻自动掉头往返 + 零饥饿自动吃食物`):
   - Measure static-shore scrolling motion while walking; clear minor beach rocks with a
     short inland sidestep, and execute a clean 180-degree coastline turnaround (flipping
     `ocean_side`) when blocked by piers, cliffs, or beach ends for infinite patrol.
   - Reuse `FoodVision` zero-hunger auto-eat (`[Z]`) and stop safely on bag full or
     exhausted food.
"""
from __future__ import annotations

from collections import Counter
import math

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from coastal_samples import CoastalSampleCollector
from coastal_vision import (
    COAST_RED_LINE_ROI,
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    FishSightingTracker,
    PLAYER_SCREEN_CENTER,
    ShoreFeatures,
    aim_and_cast_reticle,
    analyze_coastline,
    WALK_MOTION_STALL_RATIO,
    coastal_walk_motion,
    detect_fish_shadows,
    detect_ocean_side,
    extract_shore_features,
    match_shore_progress,
    normalize_fish_target_quality,
    ready_fish_shadows,
    segment_open_ocean,
    select_fish_shadows,
)
from daily.exploration import DialogueDetector
from daily.runtime import Runtime
from fishing_vision import (
    BAG_FULL_KEYWORDS,
    BiteHit,
    CATCH_TOAST_ROI,
    CENTER_TOAST_ROI,
    DIALOGUE_TEXT_ROI,
    FishingVision,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    REJECT_CAST_KEYWORDS,
    ensure_fishing_rod_equipped,
    extract_catch_name,
    format_harvest_summary,
    retract_cast_and_wait,
    run_reel_loop,
)
from food_vision import FoodVision, VK_Z
from navigation.controller import ForegroundInput, relative_camera
from registration import agent_action
from task_control import task_time


def _cancel_fish_cooldown_s(cancel_reason: str | None) -> float:
    """Return post-cancel patrol cooldown: fast rescan on transient reticle loss, walk past static misses."""
    if cancel_reason == "no_reticle":
        return 0.35
    if cancel_reason == "on_target_miss":
        return 1.5
    return 2.4


# A spot whose aim failed twice (reticle on it, never solid) is ignored this long.
_REPEAT_MISS_SPOT_TTL_S = 6.0


def _near_any(fish: FishShadow, anchors: list[tuple[float, float]], gate_fn) -> bool:
    return any(math.hypot(fish.cx - ax, fish.cy - ay) <= gate_fn(ax, ay) for ax, ay in anchors)


@agent_action("maapetit.coastal_fishing")
class CoastalFishingAction(CustomAction):
    """Autonomous top-down coastal patrol fishing loop for 《星布谷地》."""

    # Task name used in shared stop/eat log messages (overridden by subclasses).
    _task_label = "海岸巡逻钓鱼"

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    def _record_catch_ocr(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
    ) -> str | None:
        if dialogue_frame is not None:
            d_hits = runtime.ocr(roi=DIALOGUE_TEXT_ROI, frame=dialogue_frame)
            name = extract_catch_name((h.text for h in d_hits), dialogue_only=True)
            if name:
                counts[name] += 1
                return name
        toast_frame = runtime.capture()
        t_hits = runtime.ocr(roi=CATCH_TOAST_ROI, frame=toast_frame)
        name = extract_catch_name(h.text for h in t_hits)
        if name:
            counts[name] += 1
            return name
        return None

    def _ensure_stamina(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        food_vision: FoodVision,
        frame,
        *,
        auto_eat: bool,
    ) -> tuple[bool, int, object]:
        """Ensure character is not at 0 hunger before continuing.

        Returns `(can_continue, eats_added, latest_frame)`.
        """
        if not food_vision.ready:
            return (True, 0, frame)
        food_st = food_vision.inspect(frame)
        if not (food_st.hud_visible and food_st.hunger_zero):
            return (True, 0, frame)

        adapter.release()
        if not auto_eat:
            runtime.log(f"检测到饥饿值为 0 且未开启自动吃食物，{self._task_label}安全停止。")
            return (False, 0, frame)
        if not food_st.food_configured:
            runtime.log(f"检测到饥饿值为 0，但快捷栏未配置食物，{self._task_label}安全停止。")
            return (False, 0, frame)

        latest = frame
        for attempt in range(1, MAX_EAT_ATTEMPTS + 1):
            if runtime.stopped:
                return (False, 0, latest)
            runtime.press_key(VK_Z, post_delay=1.45)
            latest = runtime.capture()
            if not self._is_zero_hunger(food_vision, latest):
                runtime.log("检测到饥饿值为 0，已自动按 Z 补充食物。", detail=True)
                return (True, 1, latest)
            if attempt >= MAX_EAT_ATTEMPTS:
                runtime.log(f"连续 2 次按 Z 后饥饿值仍为 0（餐食已耗尽或处于冷却），{self._task_label}安全停止。")
        return (False, 0, latest)

    def _try_fallback_eat(
        self,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
    ) -> tuple[bool, bool, int]:
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}，{self._task_label}安全停止。")
            return (False, False, exhausted_recoveries)
        st_now = food_vision.inspect(ref_frame) if food_vision.ready else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log(f"检测到角色没有力气且快捷栏未配置食物，{self._task_label}安全停止。")
            return (False, False, exhausted_recoveries)
        next_recoveries = exhausted_recoveries + 1
        runtime.press_key(VK_Z, post_delay=1.45)
        after_eat = runtime.capture()
        ate_ok = not self._is_zero_hunger(food_vision, after_eat)
        return (True, ate_ok, next_recoveries)

    def _pitch_to_top_down(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        steps: int = 7,
        dy_step: int = 200,
    ) -> None:
        """Push third-person camera pitch smoothly down to the maximum top-down angle."""
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            relative_camera(runtime.controller, 0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.12)

    def _verify_fish_multi_angle(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        target_quality: str = "all",
        tracker: CoastalAdaptiveTracker | None = None,
        expect_xy: tuple[float, float] | None = None,
        sightings: FishSightingTracker | None = None,
    ) -> tuple[FishShadow | None, int]:
        """Confirm a fish shadow from a shifted camera angle before committing to cast.

        Briefly yaws slightly toward the ocean (which shifts specular reflections and wave
        shadows differently from a real submerged fish silhouette), checks that a real
        fish shadow persists in open deep ocean, and returns `(verified_fish, yaw_applied)`.

        The shadow must persist at a consistent place: near `expect_xy` (the patrol sighting)
        on the settled frame, then roughly near one of those settled shadows after the yaw.
        Unrelated glints that merely appear somewhere in view on each frame no longer confirm
        each other. The after-yaw place check depends on camera sensitivity, so `sightings`
        switches it off for the session once it rejects twice in a row.
        """
        adapter.check()
        # 1. Confirm after walking momentum settles.
        runtime.sleep(0.15)
        frame1 = runtime.capture()
        raw_f1 = (
            detect_fish_shadows(frame1, tracker=tracker)
            if tracker is not None
            else detect_fish_shadows(frame1)
        )
        f1 = select_fish_shadows(
            [
                f
                for f in raw_f1
                if 125.0 <= f.cy <= 560.0 and f.dist_to_player <= 520.0
            ],
            target_quality=target_quality,
        )
        if expect_xy is not None:
            # Same camera ~0.15 s later: the fish has barely moved.
            f1 = [f for f in f1 if math.hypot(f.cx - expect_xy[0], f.cy - expect_xy[1]) <= 140.0]
        if not f1:
            return (None, 0)
        f1_xy = [(f.cx, f.cy) for f in f1]

        def _yaw_gate(ax: float, ay: float) -> float:
            # The yaw rotates the scene around the player, so points farther out shift more.
            # 0.6 rad allows ~4.5x the nominal camera sensitivity (65 counts ~ 7.5 deg).
            return 120.0 + 0.60 * math.hypot(ax - PLAYER_SCREEN_CENTER[0], ay - PLAYER_SCREEN_CENTER[1])

        place_gate = sightings is None or sightings.yaw_gate_enabled
        place_mismatch = False

        # 2. Shift viewing angle slightly toward the ocean side to confirm from a second angle.
        # Allow one brief re-capture (0.10s) if breaking surf momentarily hides the fish on frame2.
        yaw_dx = -65 if ocean_side == "left" else 65
        relative_camera(runtime.controller, yaw_dx, 0)
        for attempt in range(2):
            runtime.sleep(0.12 if attempt == 0 else 0.10)
            if runtime.stopped:
                return (None, yaw_dx)
            frame2 = runtime.capture()
            raw_f2 = (
                detect_fish_shadows(frame2, tracker=tracker)
                if tracker is not None
                else detect_fish_shadows(frame2)
            )
            f2_all = select_fish_shadows(
                [
                    f
                    for f in raw_f2
                    if 115.0 <= f.cy <= 575.0 and f.dist_to_player <= 535.0
                ],
                target_quality=target_quality,
            )
            f2_placed = [f for f in f2_all if _near_any(f, f1_xy, _yaw_gate)]
            f2 = f2_placed if place_gate else f2_all
            if f2:
                if sightings is not None and f2_placed:
                    sightings.note_yaw_place(True)
                # Prefer the shadow that stayed in place even when the place check is off.
                return ((f2_placed or f2)[0], yaw_dx)
            if f2_all:
                place_mismatch = True

        if sightings is not None and place_gate and place_mismatch:
            if sightings.note_yaw_place(False):
                runtime.log(
                    "换视角后鱼影位置连续两次对不上（可能与镜头灵敏度有关），本次巡逻改为不比对位置的二次确认。",
                    detail=True,
                )
        # No fish confirmed at second angle -> restore original coastline yaw and keep patrolling.
        relative_camera(runtime.controller, -yaw_dx, 0)
        runtime.sleep(0.08)
        return (None, 0)

    def _finish_cast_and_reel(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        *,
        bite_timeout: float,
        reel_timeout: float,
        auto_eat: bool,
        record_harvest: bool,
        harvest_counts: Counter[str],
        cast_idx: int,
        drop_xy: tuple[int, int] | None = None,
        tracker: CoastalAdaptiveTracker | None = None,
    ) -> tuple[str, int]:
        """Confirm cast, wait for golden hook bite, reel in, and dismiss catch dialogue.

        Returns `(outcome, eats_added)` where outcome is `"caught" | "miss" | "stop" | "stopped"`.
        """
        eats_added = 0
        # 1. Confirm cast entered fishing state (bottom-right Tab disappears).
        cast_confirm_deadline = task_time.monotonic() + 2.2
        cast_confirmed = not vision.tool_tab_ready
        exhausted_toast = False
        check_frame = runtime.capture()
        while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
            runtime.sleep(0.12)
            check_frame = runtime.capture()
            if vision.tool_tab_ready and not vision.is_tool_visible(check_frame):
                if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                    exhausted_toast = True
                else:
                    cast_confirmed = True
                break

        if runtime.stopped:
            return ("stopped", eats_added)

        if not exhausted_toast and not cast_confirmed:
            check_frame = runtime.capture()
            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                exhausted_toast = True

        if exhausted_toast:
            cont, ate_ok, _ = self._try_fallback_eat(
                runtime,
                food_vision,
                check_frame,
                auto_eat=auto_eat,
                exhausted_recoveries=0,
                reason="检测到角色没有力气无法抛竿",
            )
            if not cont:
                return ("stop", eats_added)
            if ate_ok:
                eats_added += 1
            return ("miss", eats_added)

        if not cast_confirmed:
            if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                runtime.log("本次抛竿提示距离水面过远，恢复巡逻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 次抛竿未确认入水，恢复巡逻。", detail=True)
            runtime.sleep(0.45)
            return ("miss", eats_added)

        # 2. Wait for golden hook bite icon (with early retract if target fish clearly swam away).
        bite_deadline = task_time.monotonic() + bite_timeout
        bite_start = task_time.monotonic()
        bite_hit: BiteHit | None = None
        early_dialogue = False
        cast_cancelled = False
        cancelled_by_stamina = False
        escaped_retract = False
        tab_return_streak = 0
        no_nearby_fish_streak = 0
        last_escape_check_at = bite_start
        frame = check_frame

        while task_time.monotonic() < bite_deadline and not runtime.stopped:
            frame = runtime.capture()
            now_b = task_time.monotonic()
            hit = vision.detect_bite(frame)
            if hit is not None:
                bite_hit = hit
                break
            if detector.detect(frame) is not None:
                early_dialogue = True
                break
            if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                if vision.is_tool_visible(frame):
                    tab_return_streak += 1
                    if tab_return_streak >= 3:
                        cast_cancelled = True
                        if (
                            self._is_zero_hunger(food_vision, frame)
                            or runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None
                        ):
                            cancelled_by_stamina = True
                        break
                else:
                    tab_return_streak = 0

            # Real bites on hooked fish arrive in ~4.5-7.5s. If >= 7.5s pass and no fish shadow
            # remains anywhere near the bobber drop point for 3 checks, the fish swam away -> retract early.
            if drop_xy is not None and (now_b - bite_start) >= 7.5 and (now_b - last_escape_check_at) >= 0.45:
                last_escape_check_at = now_b
                dx0, dy0 = drop_xy
                ocean_b = (
                    segment_open_ocean(frame, tracker=tracker)
                    if tracker is not None
                    else segment_open_ocean(frame)
                )
                detected_b = (
                    detect_fish_shadows(frame, ocean_mask=ocean_b, tracker=tracker)
                    if tracker is not None
                    else detect_fish_shadows(frame, ocean_mask=ocean_b)
                )
                nearby = [
                    f
                    for f in detected_b
                    if ((f.cx - dx0) ** 2 + (f.cy - dy0) ** 2) ** 0.5 <= 185.0
                ]
                if not nearby:
                    no_nearby_fish_streak += 1
                    if no_nearby_fish_streak >= 3:
                        escaped_retract = True
                        break
                else:
                    no_nearby_fish_streak = 0
            runtime.sleep(0.06)

        if runtime.stopped:
            return ("stopped", eats_added)

        if cast_cancelled:
            if cancelled_by_stamina:
                cont, ate_ok, _ = self._try_fallback_eat(
                    runtime,
                    food_vision,
                    frame,
                    auto_eat=auto_eat,
                    exhausted_recoveries=0,
                    reason="检测到角色没有力气导致抛竿中断",
                )
                if not cont:
                    return ("stop", eats_added)
                if ate_ok:
                    eats_added += 1
            return ("miss", eats_added)

        if bite_hit is None and not early_dialogue:
            if escaped_retract:
                runtime.log(f"第 {cast_idx} 竿落点附近鱼影已游走，提前收竿重寻。", detail=True)
            else:
                runtime.log(f"第 {cast_idx} 竿等待 {bite_timeout:.0f}s 未咬钩，收竿继续巡逻。", detail=True)
            retract_cast_and_wait(runtime, adapter, vision)
            return ("escaped" if escaped_retract else "miss", eats_added)

        # 3. Reel in with top-down red-line bounds.
        reel_outcome = "new_catch" if early_dialogue else "timeout"
        red_pauses = 0
        dialogue_catch_frame = frame if early_dialogue else None
        if bite_hit is not None:
            runtime.log(
                f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），自动收线。",
                detail=True,
            )
            reel_result = run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                reel_timeout=reel_timeout,
                allow_background=False,
                red_line_bounds=COAST_RED_LINE_ROI,
            )
            reel_outcome = reel_result.outcome
            red_pauses = reel_result.red_events
            if reel_result.dialogue_frame is not None:
                dialogue_catch_frame = reel_result.dialogue_frame

        if runtime.stopped or reel_outcome == "stopped":
            return ("stopped", eats_added)

        # 4. Dismiss new-catch dialogue & record harvest name.
        if reel_outcome == "new_catch":
            caught_name = (
                self._record_catch_ocr(runtime, harvest_counts, dialogue_frame=dialogue_catch_frame)
                if record_harvest
                else None
            )
            name_tag = f"「{caught_name}」" if caught_name else ""
            runtime.log(f"第 {cast_idx} 竿触发新图鉴/渔获气泡{name_tag}（红线控线 {red_pauses} 次）。", detail=True)
            for _ in range(8):
                if runtime.stopped:
                    return ("stopped", eats_added)
                runtime.press_key("skip", post_delay=0.45)
                after = runtime.capture()
                if vision.tool_tab_ready and vision.is_tool_visible(after):
                    break
                if detector.detect(after) is None:
                    runtime.sleep(0.35)
                    if detector.detect(runtime.capture()) is None:
                        break
            if record_harvest and caught_name is None:
                self._record_catch_ocr(runtime, harvest_counts)
            return ("caught", eats_added)

        if reel_outcome == "caught":
            caught_name = None
            if record_harvest:
                runtime.sleep(0.25)
                caught_name = self._record_catch_ocr(runtime, harvest_counts)
            name_tag = f"（{caught_name}）" if caught_name else ""
            runtime.log(f"第 {cast_idx} 竿成功收竿{name_tag}（红线控线 {red_pauses} 次）。", detail=True)
            return ("caught", eats_added)

        runtime.log(f"第 {cast_idx} 竿收线未完成（{reel_outcome}），恢复巡逻。", detail=True)
        return ("miss", eats_added)

    @staticmethod
    def _hold_keys_timed(
        adapter: ForegroundInput,
        key_names: tuple[str, ...],
        duration_s: float,
    ) -> None:
        """Hold one or more movement bindings simultaneously for `duration_s`, always releasing cleanly."""
        bindings = [b for name in key_names if (b := adapter.bindings.get(name)) is not None]
        if not bindings:
            return
        pressed = []
        try:
            for b in bindings:
                adapter._down(b)
                pressed.append(b)
            adapter.wait(duration_s, restore=False)
        finally:
            for b in reversed(pressed):
                adapter._up(b)

    def _turn_around(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        old_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker | None = None,
        recovery_level: int = 0,
    ) -> str:
        """Back away from pier/end-of-beach obstacles and rotate ~180 deg onto the opposite coastline.

        Uses three planet-agnostic geometric safeguards:
        1. Escalating inland clearance (`recovery_level` 0 -> 1 -> 2+) to pull cleanly out of
           45-deg diagonal boulder wedges, 90-deg wooden pier L-corners, and concave rock coves.
        2. Sensitivity-invariant reverse-coastline lock requiring both low front-center ocean
           and dry inland half (`inland_ocean_ratio < 0.14`) plus hold-to-verify confirmation,
           preventing premature 65-110 deg stops caused by open ocean visible through transparent
           AirWalls or past pier decks.
        3. Best-heading rewind fallback if a full sweep finishes without strict lock so the
           camera never spins 360 deg back into the same dead end.
        """
        adapter.release()
        new_side = "right" if old_ocean_side == "left" else "left"
        inland_key = "right" if old_ocean_side == "left" else "left"
        # Turn toward the old ocean side (left when old ocean was on left, right when on right):
        # sweeps across open water until the opposite dry-inland / ocean-side orientation aligns.
        turn_sign = -1 if old_ocean_side == "left" else 1
        step_dx = 175

        if recovery_level <= 0:
            # Straight back along the open arrival path, then a brief inland sidestep to clear
            # pier pilings or diagonal rock edges without pushing into narrow-beach cliffs.
            self._hold_keys_timed(adapter, ("backward",), 0.85)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, (inland_key,), 0.35)
            min_steps = 4
        elif recovery_level == 1:
            # Re-stalled shortly after a turnaround (concave boulder cove / L-pier ramp):
            # pull diagonally backward + inland, then step further inland onto open sand.
            self._hold_keys_timed(adapter, ("backward", inland_key), 1.15)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, (inland_key,), 0.65)
            min_steps = 4
        else:
            # Persistent corner lock / player furniture pocket: back away diagonally, turn ~80 deg
            # inland, walk out onto open beach/grass, then rotate back toward the reverse coast.
            self._hold_keys_timed(adapter, ("backward", inland_key), 1.05)
            for _ in range(4):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            if not runtime.stopped:
                self._hold_keys_timed(adapter, ("forward",), 1.25)
            for _ in range(3):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.075)
            min_steps = 1

        best_step: int | None = None
        best_score = float("inf")
        total_steps = 0
        locked = False
        max_steps = 18

        for step in range(1, max_steps + 1):
            if runtime.stopped:
                return new_side
            relative_camera(runtime.controller, turn_sign * step_dx, 0)
            total_steps = step
            runtime.sleep(0.085)
            if step >= min_steps:
                frame = runtime.capture()
                ocean = (
                    segment_open_ocean(frame, tracker=tracker)
                    if tracker is not None
                    else segment_open_ocean(frame)
                )
                coast = analyze_coastline(
                    frame,
                    new_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=ocean,
                )
                if coast.has_ahead_coast and coast.steer_err_x is not None:
                    score = (
                        abs(coast.steer_err_x)
                        + 320.0 * max(0.0, coast.inland_ocean_ratio - 0.10)
                        + 260.0 * max(0.0, coast.front_ocean_ratio - 0.50)
                    )
                    if score < best_score:
                        best_score = score
                        best_step = step
                    if (
                        abs(coast.steer_err_x) <= 165.0
                        and coast.front_ocean_ratio < 0.55
                        and coast.inland_ocean_ratio < 0.14
                    ):
                        # Hold-to-verify on a fresh frame without sending another blind turn step.
                        runtime.sleep(0.06)
                        if runtime.stopped:
                            return new_side
                        frame2 = runtime.capture()
                        ocean2 = (
                            segment_open_ocean(frame2, tracker=tracker)
                            if tracker is not None
                            else segment_open_ocean(frame2)
                        )
                        coast2 = analyze_coastline(
                            frame2,
                            new_side,
                            desired_offset_px=desired_offset_px,
                            ocean_mask=ocean2,
                        )
                        if (
                            coast2.has_ahead_coast
                            and coast2.steer_err_x is not None
                            and abs(coast2.steer_err_x) <= 185.0
                            and coast2.front_ocean_ratio < 0.58
                            and coast2.inland_ocean_ratio < 0.18
                        ):
                            locked = True
                            break

        if not locked and best_step is not None and best_step < total_steps:
            for _ in range(total_steps - best_step):
                if runtime.stopped:
                    return new_side
                relative_camera(runtime.controller, -turn_sign * step_dx, 0)
                runtime.sleep(0.06)

        self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
        side_cn = "右侧" if new_side == "right" else "左侧"
        if recovery_level > 0:
            runtime.log(f"检测到死角反复受阻，已升级脱困并掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        else:
            runtime.log(f"检测到海岸尽头或障碍，已掉头沿反方向继续巡逻（海面位于{side_cn}）。")
        return new_side

    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision()
        coastal_vision = CoastalVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector()
        food_vision = FoodVision()
        sampler = CoastalSampleCollector()
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        max_catches = max(0, min(500, int(params.get("max_catches", 0))))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        desired_offset_px = max(80.0, min(260.0, float(params.get("coast_offset_px", 140.0))))

        if not fishing_vision.bite_ready:
            runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动海岸巡逻钓鱼。")
            return False
        if not coastal_vision.reticle_ready:
            runtime.log("缺少抛竿落点模板 resource/image/fishing/cast_bobber_*.png，无法启动海岸巡逻钓鱼。")
            return False

        target_note = "无限巡逻" if max_catches == 0 else f"目标 {max_catches} 条"
        quality_note = (
            " + 仅钓金边高品质鱼"
            if target_quality == "gold_only"
            else (" + 优先金边高品质鱼" if target_quality == "gold_priority" else "")
        )
        eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
        runtime.log(f"开始海岸巡逻自动钓鱼（{target_note}，最俯视循海岸线 + 落点闭环瞄准{quality_note}{eat_note}）……")

        fwd_b = adapter.bindings.get("forward")

        casts = 0
        catches = 0
        gold_catches = 0
        eats = 0
        turnarounds = 0
        harvest_counts: Counter[str] = Counter()

        walking = False
        walk_time = 0.0
        last_loop_at = task_time.monotonic()
        stall_ticks = 0
        place_warned = False
        lost_coast_ticks = 0
        turn_in_place_ticks = 0
        last_turnaround_walk = -999.0
        quick_stall_streak = 0
        sightings = FishSightingTracker()
        skip_fish_until = 0.0
        last_cancel_at = -999.0
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        stall_grace_until = 0.0
        last_bag_check_at = 0.0
        last_pitch_keep_at = task_time.monotonic()
        last_fish_seen_at = last_pitch_keep_at
        last_no_fish_hint_at = last_pitch_keep_at
        last_err_x = 0.0
        retract_attempts = 0
        rejected_verify_count = 0

        try:
            # Auto-equip fishing rod via Tab tool wheel if holding another tool at startup.
            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False

            # Lock camera down to full top-down angle and detect initial ocean side.
            self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            init_frame = runtime.capture()
            init_ocean = segment_open_ocean(init_frame, tracker=adaptive_tracker)
            ocean_side = detect_ocean_side(init_frame, ocean_mask=init_ocean)
            matched_startup_frame = init_frame
            if ocean_side is None:
                # Player may be facing inland or straight down the beach; sweep 360deg before giving up.
                for _ in range(10):
                    if runtime.stopped:
                        return False
                    adapter.check()
                    relative_camera(runtime.controller, 320, 0)
                    runtime.sleep(0.14)
                    scan_frame = runtime.capture()
                    scan_ocean = segment_open_ocean(scan_frame, tracker=adaptive_tracker)
                    candidate_side = detect_ocean_side(scan_frame, ocean_mask=scan_ocean)
                    if candidate_side is not None:
                        ocean_side = candidate_side
                        matched_startup_frame = scan_frame
                        break
            if ocean_side is None:
                sampler.submit(init_frame, "ocean_not_found")
                runtime.log("未在视野中识别到海岸深水区：海岸巡逻仅适用于海边沙滩；淡水河塘请改用「定点自动钓鱼」，星空街市请使用「星空街市绕桥自动钓鱼」。")
                return False
            sampler.submit(matched_startup_frame, "startup_ocean")
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            runtime.log(f"已锁定最俯视视角，检测到海面位于画面{side_cn}，开始沿海岸线巡逻。", detail=True)
            last_loop_at = task_time.monotonic()
            last_fish_seen_at = last_loop_at
            last_no_fish_hint_at = last_loop_at
            stall_grace_until = last_loop_at + 2.0

            while not runtime.stopped:
                if max_catches > 0 and catches >= max_catches:
                    break

                adapter.check()
                frame = runtime.capture()
                now = task_time.monotonic()
                dt_loop = max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now
                if walking:
                    walk_time += dt_loop

                # 1. Periodic bag full / rod durability stop guard (scoped to toast ROI to avoid full-screen OCR stalls).
                if now - last_bag_check_at >= 3.0:
                    last_bag_check_at = now
                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        runtime.log("检测到背包已满或钓具状态提示，海岸巡逻钓鱼安全停止。")
                        break

                # 2. Dismiss lingering catch/dialogue bubble.
                if detector.detect(frame) is not None:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    continue

                # 3. Pre-patrol zero-hunger check.
                can_cont, eat_inc, frame = self._ensure_stamina(
                    runtime, adapter, food_vision, frame, auto_eat=auto_eat
                )
                eats += eat_inc
                if not can_cont:
                    break
                if eat_inc > 0:
                    walking = False
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    stall_ticks = 0
                    # Allow eating animation to finish and walking to accelerate before checking stall.
                    stall_grace_until = task_time.monotonic() + 3.2

                # 4. Guard against lingering cast line (Tab tool badge hidden while bobber is in water).
                if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame):
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(0.22)
                    rechk = runtime.capture()
                    if (
                        not runtime.stopped
                        and detector.detect(rechk) is None
                        and not fishing_vision.is_tool_visible(rechk)
                    ):
                        retract_attempts += 1
                        runtime.log("检测到鱼线仍处于抛出状态，先自动收竿再继续巡逻。", detail=True)
                        retracted = retract_cast_and_wait(
                            runtime, adapter, fishing_vision, timeout_s=2.6, retries=1
                        )
                        if retracted:
                            retract_attempts = 0
                        elif retract_attempts >= 2:
                            # If clicking still didn't restore the Tab badge (e.g. cast animation
                            # just landed or UI momentarily hid Tab), pause briefly then allow retry
                            # instead of deadlocking forever.
                            runtime.sleep(1.2)
                            retract_attempts = 0
                        prev_motion_frame = None
                        stall_ticks = 0
                        sightings.clear_sightings()
                        continue
                else:
                    retract_attempts = 0

                # 5. Non-blocking periodic downward pitch keep-down (never stops walking or loops on bright surf foam).
                if now - last_pitch_keep_at >= 6.0:
                    if relative_camera(runtime.controller, 0, 120):
                        sightings.note_pitch(120)
                    last_pitch_keep_at = now

                ocean = segment_open_ocean(frame, tracker=adaptive_tracker)
                if adaptive_tracker.last_ocean_mode == "ema_tracked" and adaptive_tracker.fallback_streak == 1:
                    runtime.log(
                        f"当前海面处于光照过渡带，已切换跨帧 EMA 连续追踪（V≈{adaptive_tracker.ema_v:.0f}）。",
                        detail=True,
                    )
                sampler.maybe_capture_lighting_shift(frame)

                # 6. Scan open ocean for castable fish shadows.
                raw_fishes = (
                    detect_fish_shadows(frame, ocean_mask=ocean, tracker=adaptive_tracker)
                    if now >= skip_fish_until
                    else []
                )
                fishes = select_fish_shadows(raw_fishes, target_quality=target_quality)
                castable = sightings.filter_rejected(
                    [
                        f
                        for f in fishes
                        if 130.0 <= f.cy <= 565.0 and f.dist_to_player <= 515.0
                    ],
                    now=now,
                    walk_time=walk_time,
                )
                # Shadows still far ahead near the top of the screen are walked up to first; a
                # shadow only counts as re-seen when it shows up again at the same place.
                sighting = sightings.observe(
                    ready_fish_shadows(castable, target_quality), now
                )
                if sighting is not None:
                    best_fish, fish_confirm_streak = sighting
                    if fish_confirm_streak == 1:
                        # Stop walking on the first close sighting so momentum & steering
                        # don't carry the player past the fish before frame 2 confirms it.
                        # Shadows that keep hopping around without holding their place
                        # (glint-like) stop the walk at most once per burst.
                        if (
                            walking
                            and sightings.unconfirmed_frames <= 2
                            and (best_fish.cy >= 230.0 or best_fish.dist_to_player <= 400.0)
                        ):
                            adapter._up(fwd_b)
                            walking = False
                            runtime.sleep(0.08)
                            continue
                    if fish_confirm_streak >= 2:
                        sightings.clear_sightings()
                        patrol_fish = best_fish
                        if walking:
                            adapter._up(fwd_b)
                            walking = False

                        verified_fish, verify_yaw = self._verify_fish_multi_angle(
                            runtime,
                            adapter,
                            ocean_side,
                            target_quality=target_quality,
                            tracker=adaptive_tracker,
                            expect_xy=(patrol_fish.cx, patrol_fish.cy),
                            sightings=sightings,
                        )
                        if runtime.stopped:
                            return False
                        verify_note = adaptive_tracker.record_verify_result(
                            verified=verified_fish is not None,
                            candidate=best_fish,
                            now=task_time.monotonic(),
                        )
                        if verify_note:
                            runtime.log(verify_note, detail=True)
                        if verified_fish is None:
                            rejected_verify_count += 1
                            runtime.log("换视角二次确认未见符合条件的鱼影（疑似水面反光或目标游走），继续沿海岸巡逻。", detail=True)
                            # First rejection: ignore just this spot for as long as the whole
                            # sea used to be paused, so other fish in view stay castable.
                            # Further rejections without a confirmed fish in between pause
                            # the whole sea as before, so the patrol keeps walking.
                            reject_at = task_time.monotonic()
                            if rejected_verify_count >= 2:
                                skip_fish_until = reject_at + 0.55
                            else:
                                sightings.reject(
                                    patrol_fish.cx,
                                    patrol_fish.cy,
                                    now=reject_at,
                                    walk_time=walk_time,
                                    ttl_s=0.55,
                                )
                            prev_motion_frame = None
                            continue
                        best_fish = verified_fish
                        last_fish_seen_at = task_time.monotonic()
                        last_no_fish_hint_at = last_fish_seen_at
                        rejected_verify_count = 0
                        pre_aim_frame = runtime.capture()
                        if best_fish.is_gold:
                            sampler.submit(pre_aim_frame, "gold_fish")

                        gold_tag = "金边高品质" if best_fish.is_gold else ""
                        runtime.log(
                            f"多视角确认{gold_tag}鱼影（位置 {int(best_fish.cx)},{int(best_fish.cy)}，面积 {best_fish.area_px}），开始闭环瞄准抛竿。",
                            detail=True,
                        )
                        aim_started_at = task_time.monotonic()
                        aim_res = aim_and_cast_reticle(
                            runtime,
                            adapter,
                            coastal_vision,
                            fishing_vision,
                            mode="strict",
                            initial_target=best_fish,
                            ocean_side=ocean_side,
                            target_quality=target_quality,
                            tracker=adaptive_tracker,
                        )
                        last_bag_check_at = 0.0
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_ticks = 0
                        lost_coast_ticks = 0

                        if aim_res.status == "stopped" or runtime.stopped:
                            return False
                        if aim_res.status != "stamina":
                            adapt_note = adaptive_tracker.record_aim_outcome(
                                aim_res,
                                candidate=best_fish,
                                now=task_time.monotonic(),
                            )
                            if adapt_note:
                                runtime.log(adapt_note, detail=True)
                            gt_meta = {
                                "target_xy": [round(float(best_fish.cx), 1), round(float(best_fish.cy), 1)],
                                "box": [int(v) for v in best_fish.box],
                                "area_px": int(best_fish.area_px),
                                "source": str(aim_res.target_source or best_fish.source),
                                "is_gold": bool(best_fish.is_gold),
                                "target_quality": target_quality,
                                "drop_xy": [int(aim_res.drop_xy[0]), int(aim_res.drop_xy[1])]
                                if aim_res.drop_xy is not None
                                else None,
                                "ocean_side": ocean_side,
                                "ocean_mode": adaptive_tracker.last_ocean_mode,
                                "ring": (
                                    {
                                        "cov": round(float(aim_res.ring_diag[0]), 3),
                                        "tr": int(aim_res.ring_diag[1]),
                                        "ib": int(aim_res.ring_diag[2]),
                                    }
                                    if aim_res.ring_diag is not None
                                    else None
                                ),
                            }
                            if aim_res.status == "hit_cast":
                                sampler.submit(pre_aim_frame, "reticle_hit", meta=gt_meta)
                            elif aim_res.status == "cancelled":
                                gt_meta["cancel_reason"] = aim_res.cancel_reason or "timeout"
                                if aim_res.cancel_reason == "on_target_miss":
                                    sampler.submit(pre_aim_frame, "reticle_miss", meta=gt_meta)
                                elif aim_res.cancel_reason in ("timeout", "no_reticle"):
                                    ret_frame = (
                                        aim_res.aim_frame
                                        if aim_res.aim_frame is not None
                                        else aim_res.frame
                                    )
                                    sampler.submit(ret_frame, "reticle_timeout", meta=gt_meta)
                        if aim_res.status == "stamina":
                            if verify_yaw:
                                relative_camera(runtime.controller, -verify_yaw, 0)
                            cont, ate_ok, _ = self._try_fallback_eat(
                                runtime,
                                food_vision,
                                aim_res.frame,
                                auto_eat=auto_eat,
                                exhausted_recoveries=0,
                                reason="抛竿时检测到角色没有力气",
                            )
                            if not cont:
                                break
                            if ate_ok:
                                eats += 1
                                stall_grace_until = task_time.monotonic() + 3.2
                            continue
                        if aim_res.status == "cancelled":
                            if verify_yaw:
                                relative_camera(runtime.controller, -verify_yaw, 0)
                                runtime.sleep(0.08)
                            # The cancelled target's own spot is ignored for as long as the
                            # whole sea used to be paused, so a real fish still gets its retry
                            # while other fish in view stay castable right away. A spot whose
                            # aim fails twice is ignored for longer. Re-aiming right after a
                            # cancel pauses the whole sea as before, so the patrol walks on
                            # instead of thrashing in place.
                            cancel_at = task_time.monotonic()
                            reason = aim_res.cancel_reason
                            pause_s = _cancel_fish_cooldown_s(reason)
                            if reason == "no_reticle":
                                # Aim mode may never have engaged, so the cancel drag may have
                                # turned the camera: remembered screen positions are unsafe.
                                sightings.reset()
                                skip_fish_until = cancel_at + pause_s
                            else:
                                if reason == "on_target_miss" and aim_res.drop_xy is not None:
                                    miss_xy = (float(aim_res.drop_xy[0]), float(aim_res.drop_xy[1]))
                                    on_aim_camera = True
                                elif aim_res.target_xy is not None:
                                    miss_xy = aim_res.target_xy
                                    on_aim_camera = True
                                else:
                                    miss_xy = (patrol_fish.cx, patrol_fish.cy)
                                    on_aim_camera = False
                                # Aim-camera positions still carry the re-check yaw just undone.
                                spot_radius = 110.0
                                if on_aim_camera and verify_yaw:
                                    spot_radius += 0.13 * math.hypot(
                                        miss_xy[0] - PLAYER_SCREEN_CENTER[0],
                                        miss_xy[1] - PLAYER_SCREEN_CENTER[1],
                                    )
                                sightings.reject(
                                    miss_xy[0],
                                    miss_xy[1],
                                    now=cancel_at,
                                    walk_time=walk_time,
                                    ttl_s=pause_s,
                                    radius=spot_radius,
                                    repeat_ttl_s=(
                                        _REPEAT_MISS_SPOT_TTL_S if reason == "on_target_miss" else None
                                    ),
                                )
                                if (aim_started_at - last_cancel_at) <= 4.0:
                                    skip_fish_until = cancel_at + pause_s
                                else:
                                    skip_fish_until = cancel_at + 0.35
                            last_cancel_at = cancel_at
                            continue

                        casts += 1
                        outcome, eat_inc = self._finish_cast_and_reel(
                            runtime,
                            adapter,
                            fishing_vision,
                            detector,
                            food_vision,
                            bite_timeout=bite_timeout,
                            reel_timeout=reel_timeout,
                            auto_eat=auto_eat,
                            record_harvest=record_harvest,
                            harvest_counts=harvest_counts,
                            cast_idx=casts,
                            drop_xy=aim_res.drop_xy,
                            tracker=adaptive_tracker,
                        )
                        eats += eat_inc
                        if outcome == "stopped" or runtime.stopped:
                            return False
                        if outcome == "stop":
                            break
                        if outcome == "caught":
                            catches += 1
                            if best_fish.is_gold:
                                gold_catches += 1
                        elif outcome == "escaped":
                            # Fish swam away: brief cooldown so if it is still nearby we can re-aim quickly.
                            skip_fish_until = task_time.monotonic() + 0.45
                        else:
                            skip_fish_until = task_time.monotonic() + 1.8

                        # Restore coastline yaw & top-down pitch after catch animation before resuming patrol.
                        runtime.sleep(0.45)
                        if verify_yaw:
                            relative_camera(runtime.controller, -verify_yaw, 0)
                            runtime.sleep(0.08)
                        self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)
                        # The catch animation and re-pitch moved the camera: old positions are stale.
                        sightings.reset()
                        stall_grace_until = task_time.monotonic() + 2.5
                        continue

                # 6. Coastline visual-servoing steering (pure pursuit along deep-water drop-off).
                coast = analyze_coastline(
                    frame,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=ocean,
                )
                patrol_adapt_note = adaptive_tracker.record_patrol_tick(
                    now,
                    ocean_ratio=coast.ocean_ratio,
                    had_candidates=bool(raw_fishes) or (now < skip_fish_until),
                )
                if patrol_adapt_note:
                    runtime.log(patrol_adapt_note, detail=True)

                # Periodic actionable diagnostic hint if patrolling for a long stretch without confirming fish.
                if (now - last_fish_seen_at) >= 45.0 and (now - last_no_fish_hint_at) >= 60.0:
                    last_no_fish_hint_at = now
                    quality_label = {
                        "all": "全部鱼影",
                        "gold_priority": "优先金边",
                        "gold_only": "仅钓金边",
                    }.get(target_quality, "全部鱼影")
                    reject_note = (
                        f"，近段二次确认过滤 {rejected_verify_count} 次"
                        if rejected_verify_count > 0
                        else ""
                    )
                    adapt_tag = adaptive_tracker.diagnostic_tag()
                    adapt_suffix = f"，{adapt_tag}" if adapt_tag else ""
                    runtime.log(
                        f"已沿海岸巡逻 {int(now - last_fish_seen_at)}s 暂未确认可抛竿鱼影"
                        f"（当前深海占比 {coast.ocean_ratio * 100:.0f}%，目标策略：{quality_label}{reject_note}{adapt_suffix}）；"
                        "如附近明显有鱼却走过，请确认已关闭 HDR/画面滤镜、将视角滚轮拉远，并确保位于海边沙滩。"
                    )

                def _do_turnaround(*, sample_frame=None) -> None:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal turn_in_place_ticks, place_warned, prev_motion_frame, stall_grace_until
                    nonlocal last_turnaround_walk, quick_stall_streak
                    if sample_frame is not None:
                        sampler.submit(sample_frame, "turnaround")
                    walking = False
                    if (walk_time - last_turnaround_walk) <= 9.0:
                        quick_stall_streak = min(3, quick_stall_streak + 1)
                    else:
                        quick_stall_streak = 0
                    last_turnaround_walk = walk_time
                    ocean_side = self._turn_around(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=adaptive_tracker,
                        recovery_level=quick_stall_streak,
                    )
                    turnarounds += 1
                    sightings.reset()
                    lost_coast_ticks = 0
                    stall_ticks = 0
                    turn_in_place_ticks = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    stall_grace_until = task_time.monotonic() + 1.8

                if coast.ocean_ratio < 0.03 or coast.steer_err_x is None:
                    lost_coast_ticks += 1
                    if lost_coast_ticks >= 8:
                        _do_turnaround()
                        continue
                    # Gently yaw back toward the expected ocean side to re-acquire shoreline.
                    search_dx = -130 if ocean_side == "left" else 130
                    if relative_camera(runtime.controller, search_dx, 0):
                        sightings.note_yaw(search_dx)
                    runtime.sleep(0.10)
                    continue
                lost_coast_ticks = 0

                err_x = coast.steer_err_x
                if coast.front_ocean_ratio >= 0.55:
                    # Deep ocean directly across the center-forward corridor (convex shallow shoal
                    # cape or approaching a transparent end AirWall): bias smoothly inland so the
                    # player rounds capes instead of walking head-first into the water collider.
                    inland_sign = 1.0 if ocean_side == "left" else -1.0
                    if err_x * inland_sign < 145.0:
                        err_x = inland_sign * max(abs(err_x), 165.0)

                if abs(err_x) > 215.0:
                    # Sharp bend (cape/bay/pier occlusion): turn in place before walking forward,
                    # with a hard tick cap so dead-end oscillations cannot bypass stall detection.
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    dx = int(max(-260, min(260, round(err_x * 0.40))))
                    if relative_camera(runtime.controller, dx, 0):
                        sightings.note_yaw(dx)
                    last_err_x = err_x
                    prev_motion_frame = None
                    turn_in_place_ticks += 1
                    if turn_in_place_ticks >= 10:
                        _do_turnaround(sample_frame=frame)
                        continue
                    runtime.sleep(0.10)
                    continue
                turn_in_place_ticks = 0

                if abs(err_x) > 38.0:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                    dx = int(max(-145, min(145, round(err_x * gain))))
                    if abs(dx) >= 12:
                        if relative_camera(runtime.controller, dx, 0):
                            sightings.note_yaw(dx)
                last_err_x = err_x

                # 7. Hold forward key to patrol along the shoreline.
                if not walking:
                    adapter._down(fwd_b)
                    walking = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0

                # 8. Dual-layer stall & loop-closure detection with post-action grace period:
                #    - Rolling rotation/slide-invariant ORB visual odometry (`place_history`, indexed
                #      by pure walking time): catches pier stalls, diagonal boulder wall sliding, AND
                #      left-right ping-pong oscillations (even across 15deg yaw + 300px lateral sway)
                #      while tracking normal walking (`+34..55 px/s`) with sub-pixel accuracy.
                #    - Short-term (0.40s x 5 = ~2.0s) strict dry-shore diff as fallback on smooth piers.
                trigger_turnaround = False
                if now < stall_grace_until:
                    prev_motion_frame = frame
                    prev_motion_at = now
                    place_history.clear()
                    last_place_sample_walk = walk_time
                    place_warned = False
                    stall_ticks = 0
                else:
                    if not place_history or walk_time - last_place_sample_walk >= 0.85:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                        stagnant_match: tuple[float, int, float, float] | None = None
                        for old_wt, old_feat in place_history:
                            dt_w = walk_time - old_wt
                            if dt_w < 2.4:
                                continue
                            matched, n_in, dy_px, dx_px, _ = match_shore_progress(old_feat, curr_feat)
                            if matched and (dy_px / dt_w) <= 20.0:
                                stagnant_match = (dt_w, n_in, dy_px, dx_px)
                                break
                        if stagnant_match is not None:
                            dt_w, n_in, dy_px, dx_px = stagnant_match
                            if place_warned:
                                runtime.log(
                                    f"视觉地标持续未前进（{dt_w:.1f}s 内纵向位移 {dy_px:+.0f}px，横向 {dx_px:+.0f}px，匹配 {n_in} 点），触发掉头。",
                                    detail=True,
                                )
                                trigger_turnaround = True
                            else:
                                place_warned = True
                        else:
                            place_warned = False
                        place_history.append((walk_time, curr_feat))
                        place_history = [item for item in place_history if walk_time - item[0] <= 7.5]
                        last_place_sample_walk = walk_time

                    if not trigger_turnaround:
                        if prev_motion_frame is None:
                            prev_motion_frame = frame
                            prev_motion_at = now
                        elif now - prev_motion_at >= 0.40:
                            motion, rel_motion = coastal_walk_motion(
                                prev_motion_frame,
                                frame,
                                ocean_side=ocean_side,
                                ocean_mask=ocean,
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            low_motion = motion < 1.8 or (not coast.has_ahead_coast and motion < 2.8)
                            if low_motion and rel_motion is not None and rel_motion < WALK_MOTION_STALL_RATIO:
                                stall_ticks += 1
                            elif low_motion and rel_motion is None:
                                # Shore too smooth to tell walking from standing still: a small
                                # change here is no evidence of a stall, so neither count nor clear.
                                pass
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                if trigger_turnaround:
                    _do_turnaround(sample_frame=frame)
                    continue

                runtime.sleep(0.08)
        finally:
            from telemetry import record_task_metrics

            record_task_metrics(
                casts=casts,
                catches=catches,
                gold_catches=gold_catches,
                eats=eats,
                turnarounds=turnarounds,
                target_quality=target_quality,
            )
            adapter.release()

        gold_note_end = f"（含金边 {gold_catches} 次）" if gold_catches > 0 else ""
        eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
        turn_note_end = f"，折返 {turnarounds} 次" if turnarounds > 0 else ""
        harvest_summary = format_harvest_summary(harvest_counts, catches)
        harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
        runtime.log(
            f"海岸巡逻自动钓鱼结束：共抛竿 {casts} 次，完成收竿 {catches} 次{gold_note_end}{turn_note_end}{eat_note_end}{harvest_note}。"
        )
        return True
