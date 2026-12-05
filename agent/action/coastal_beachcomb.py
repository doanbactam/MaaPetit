"""Top-down coastal patrol auto-beachcombing (`海岸巡逻自动赶海`) for 《星布谷地》(Petit Planet).

Crabs and shrimp hide in shallow rock pools / coral shoals along the coast, are not
reliably visible from afar, and flee when the player rushes in. The only robust signal
is the yellow teardrop catch prompt (`tongs_catch_icon.png`), which the game shows only
while the tidal-flat tongs are equipped and a target is inside catch range. So:

1. Camera pitch lock (`最俯视视角`) + ocean side detection, shared with coastal fishing.
2. Coastline visual-servoing patrol along the shallow shoal (same pure-pursuit steering,
   stall detection and 180-degree turnaround as coastal fishing). By default the player
   walks in short pulses (`慢步试探`) so the prompt has time to appear before momentum
   carries the player past a target or spooks it.
3. As soon as the yellow prompt appears: release forward immediately and left-click in
   the same tick (re-click while the prompt persists, up to a few times).
4. Wait for the catch animation, skip new-catalog bubbles, OCR the gain toast for the
   harvest summary, handle zero hunger / no-stamina toasts, then resume patrolling.
"""
from __future__ import annotations

from collections import Counter

from client_config import parse_custom_param
from coastal_vision import (
    CoastalAdaptiveTracker,
    ShoreFeatures,
    analyze_coastline,
    coastal_scene_motion,
    detect_ocean_side,
    extract_shore_features,
    match_shore_progress,
    segment_open_ocean,
)
from daily.exploration import DialogueDetector
from daily.runtime import Runtime
from fishing_vision import (
    BAG_FULL_KEYWORDS,
    CENTER_TOAST_ROI,
    FishingVision,
    NO_STAMINA_KEYWORDS,
    format_harvest_summary,
)
from food_vision import FoodVision
from navigation.controller import relative_camera
from registration import agent_action
from task_control import task_time
from tongs_vision import TongsVision

from .coastal_fishing import CoastalFishingAction


BEACHCOMB_STOP_KEYWORDS = BAG_FULL_KEYWORDS + ("赶海钳损坏", "钳子损坏")

# Pulse walking (`慢步试探`): walk this long, then pause this long while still scanning.
PULSE_WALK_S = 0.55
PULSE_PAUSE_S = 0.30

# Click again while the prompt persists after a click, at most this many clicks per target.
MAX_CLICKS_PER_TARGET = 3


def normalize_step_mode(value) -> str:
    text = str(value or "").strip().lower()
    return "continuous" if text == "continuous" else "pulse"


def pulse_should_pause(step_mode: str, walking_for_s: float) -> bool:
    """Whether pulse walking should release forward now to pause and look for the prompt."""
    return step_mode == "pulse" and walking_for_s >= PULSE_WALK_S


@agent_action("maapetit.coastal_beachcomb")
class CoastalBeachcombAction(CoastalFishingAction):
    """Autonomous top-down coastal patrol loop that catches crabs/shrimp with the tongs."""

    _task_label = "海岸巡逻赶海"

    def _catch_target(self, runtime: Runtime, adapter, tongs: TongsVision, first_hit) -> tuple[int, object]:
        """Click on the visible prompt until it disappears. Returns `(clicks, last_frame)`."""
        clicks = 0
        frame = None
        hit = first_hit
        while hit is not None and clicks < MAX_CLICKS_PER_TARGET and not runtime.stopped:
            adapter.check()
            if not adapter.click_mouse(0, seconds=0.05):
                break
            clicks += 1
            runtime.sleep(0.35)
            frame = runtime.capture()
            hit = tongs.detect(frame)
        return clicks, frame

    def run(self, context, argv):
        runtime = Runtime(context)
        tongs = TongsVision()
        fishing_vision = FishingVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector()
        food_vision = FoodVision()
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        max_catches = max(0, min(500, int(params.get("max_catches", 0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        step_mode = normalize_step_mode(params.get("step_mode", "pulse"))
        desired_offset_px = max(60.0, min(260.0, float(params.get("coast_offset_px", 120.0))))

        if not tongs.ready:
            runtime.log("缺少赶海提示模板 resource/image/exploration/tongs_catch_icon.png，无法启动海岸巡逻赶海。")
            return False

        target_note = "无限巡逻" if max_catches == 0 else f"目标 {max_catches} 只"
        step_note = "慢步试探" if step_mode == "pulse" else "连续行走"
        eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
        runtime.log(f"开始海岸巡逻自动赶海（{target_note}，最俯视循海岸线 + {step_note}{eat_note}）……")

        fwd_b = adapter.bindings.get("forward")

        catches = 0
        eats = 0
        turnarounds = 0
        harvest_counts: Counter[str] = Counter()

        walking = False
        walk_time = 0.0
        walk_started_at = 0.0
        pause_until = 0.0
        stall_ticks = 0
        place_warned = False
        lost_coast_ticks = 0
        turn_in_place_ticks = 0
        last_turnaround_walk = -999.0
        quick_stall_streak = 0
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        stall_grace_until = 0.0
        last_bag_check_at = 0.0
        last_pitch_keep_at = task_time.monotonic()
        last_catch_at = last_pitch_keep_at
        last_idle_hint_at = last_pitch_keep_at
        last_err_x = 0.0
        exhausted_recoveries = 0

        def _stop_walking() -> None:
            nonlocal walking
            if walking:
                adapter._up(fwd_b)
                walking = False

        try:
            start_frame = runtime.capture()
            if fishing_vision.rod_action_ready and fishing_vision.is_fishing_rod_equipped(start_frame):
                runtime.log("当前手持钓竿：请先按 Tab 切换为赶海钳后再启动海岸巡逻赶海。")
                return False

            self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            init_frame = runtime.capture()
            ocean_side = detect_ocean_side(
                init_frame, ocean_mask=segment_open_ocean(init_frame, tracker=adaptive_tracker)
            )
            if ocean_side is None:
                for _ in range(10):
                    if runtime.stopped:
                        return False
                    adapter.check()
                    relative_camera(runtime.controller, 320, 0)
                    runtime.sleep(0.14)
                    scan_frame = runtime.capture()
                    ocean_side = detect_ocean_side(
                        scan_frame, ocean_mask=segment_open_ocean(scan_frame, tracker=adaptive_tracker)
                    )
                    if ocean_side is not None:
                        break
            if ocean_side is None:
                runtime.log("未在视野中识别到海面：海岸巡逻赶海需在海边沙滩或礁石浅滩启动。")
                return False
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            runtime.log(f"已锁定最俯视视角，检测到海面位于画面{side_cn}，开始沿海岸浅滩巡逻找赶海点。", detail=True)
            last_loop_at = task_time.monotonic()
            last_catch_at = last_loop_at
            last_idle_hint_at = last_loop_at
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

                # 1. Catch prompt first: react in the same tick so fleeing targets stay in range.
                hit = tongs.detect(frame)
                if hit is not None:
                    _stop_walking()
                    clicks, after = self._catch_target(runtime, adapter, tongs, hit)
                    if runtime.stopped:
                        return False
                    if clicks == 0:
                        continue
                    runtime.sleep(0.9)
                    check_frame = runtime.capture()
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                        cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                            runtime,
                            food_vision,
                            check_frame,
                            auto_eat=auto_eat,
                            exhausted_recoveries=exhausted_recoveries,
                            reason="赶海时检测到角色没有力气",
                        )
                        if not cont:
                            break
                        if ate_ok:
                            eats += 1
                        stall_grace_until = task_time.monotonic() + 3.2
                        continue
                    exhausted_recoveries = 0
                    catches += 1
                    last_catch_at = task_time.monotonic()
                    name = None
                    dialogue_frame = check_frame if detector.detect(check_frame) is not None else None
                    if record_harvest:
                        name = self._record_catch_ocr(runtime, harvest_counts, dialogue_frame=dialogue_frame)
                    name_note = f"「{name}」" if name else ""
                    runtime.log(
                        f"第 {catches} 次赶海捕捉{name_note}（提示={hit.icon_score:.2f}，点击 {clicks} 次）。",
                        detail=True,
                    )
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    stall_ticks = 0
                    pause_until = 0.0
                    stall_grace_until = task_time.monotonic() + 2.5
                    continue

                # 2. Periodic bag full / tool durability stop guard.
                if now - last_bag_check_at >= 3.0:
                    last_bag_check_at = now
                    if runtime.find_text(BEACHCOMB_STOP_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        runtime.log("检测到背包已满或工具状态提示，海岸巡逻赶海安全停止。")
                        break

                # 3. Dismiss new-catalog / dialogue bubbles.
                if detector.detect(frame) is not None:
                    _stop_walking()
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    continue

                # 4. Zero-hunger guard.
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
                    stall_grace_until = task_time.monotonic() + 3.2

                # 5. Pulse walking pause: stand still briefly so prompts appear before passing targets.
                if now < pause_until:
                    runtime.sleep(0.06)
                    continue
                if walking and pulse_should_pause(step_mode, now - walk_started_at):
                    _stop_walking()
                    pause_until = now + PULSE_PAUSE_S
                    prev_motion_frame = None
                    continue

                if now - last_pitch_keep_at >= 6.0:
                    relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                if (now - last_catch_at) >= 90.0 and (now - last_idle_hint_at) >= 90.0:
                    last_idle_hint_at = now
                    runtime.log(
                        f"已沿海岸巡逻 {int(now - last_catch_at)}s 未出现赶海提示；"
                        "请确认手持赶海钳、位于有礁石或珊瑚浅滩的海边，并已关闭 HDR/画面滤镜。"
                    )

                # 6. Coastline visual-servoing steering (shared with coastal fishing).
                ocean = segment_open_ocean(frame, tracker=adaptive_tracker)
                coast = analyze_coastline(
                    frame,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=ocean,
                )

                def _do_turnaround() -> None:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal turn_in_place_ticks, place_warned, prev_motion_frame, stall_grace_until
                    nonlocal last_turnaround_walk, quick_stall_streak, pause_until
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
                    lost_coast_ticks = 0
                    stall_ticks = 0
                    turn_in_place_ticks = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    pause_until = 0.0
                    stall_grace_until = task_time.monotonic() + 1.8

                if coast.ocean_ratio < 0.03 or coast.steer_err_x is None:
                    lost_coast_ticks += 1
                    if lost_coast_ticks >= 8:
                        _do_turnaround()
                        continue
                    relative_camera(runtime.controller, -130 if ocean_side == "left" else 130, 0)
                    runtime.sleep(0.10)
                    continue
                lost_coast_ticks = 0

                err_x = coast.steer_err_x
                if coast.front_ocean_ratio >= 0.55:
                    inland_sign = 1.0 if ocean_side == "left" else -1.0
                    if err_x * inland_sign < 145.0:
                        err_x = inland_sign * max(abs(err_x), 165.0)

                if abs(err_x) > 215.0:
                    _stop_walking()
                    relative_camera(runtime.controller, int(max(-260, min(260, round(err_x * 0.40)))), 0)
                    last_err_x = err_x
                    prev_motion_frame = None
                    turn_in_place_ticks += 1
                    if turn_in_place_ticks >= 10:
                        _do_turnaround()
                        continue
                    runtime.sleep(0.10)
                    continue
                turn_in_place_ticks = 0

                if abs(err_x) > 38.0:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                    dx = int(max(-145, min(145, round(err_x * gain))))
                    if abs(dx) >= 12:
                        relative_camera(runtime.controller, dx, 0)
                last_err_x = err_x

                # 7. Walk forward along the shoal.
                if not walking:
                    adapter._down(fwd_b)
                    walking = True
                    walk_started_at = now
                    prev_motion_frame = frame
                    prev_motion_at = now
                    if step_mode == "pulse":
                        # Pulses restart acceleration every time: allow it before judging stalls.
                        stall_grace_until = max(stall_grace_until, now + 0.25)

                # 8. Stall detection (visual odometry + short-term scene motion), as coastal fishing.
                trigger_turnaround = False
                if now < stall_grace_until:
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0
                else:
                    if not place_history or walk_time - last_place_sample_walk >= 0.85:
                        curr_feat = extract_shore_features(frame, ocean_mask=ocean)
                        stagnant = False
                        for old_wt, old_feat in place_history:
                            dt_w = walk_time - old_wt
                            if dt_w < 2.4:
                                continue
                            matched, _n_in, dy_px, _dx_px, _ = match_shore_progress(old_feat, curr_feat)
                            if matched and (dy_px / dt_w) <= 20.0:
                                stagnant = True
                                break
                        if stagnant:
                            if place_warned:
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
                            motion = coastal_scene_motion(
                                prev_motion_frame,
                                frame,
                                ocean_side=ocean_side,
                                ocean_mask=ocean,
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            if motion < 1.8 or (not coast.has_ahead_coast and motion < 2.8):
                                stall_ticks += 1
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                if trigger_turnaround:
                    runtime.log("沿海岸前进受阻，自动掉头往返巡逻。", detail=True)
                    _do_turnaround()
                    continue

                runtime.sleep(0.06)
        finally:
            from telemetry import record_task_metrics

            record_task_metrics(catches=catches, eats=eats, turnarounds=turnarounds, step_mode=step_mode)
            adapter.release()

        eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
        turn_note_end = f"，折返 {turnarounds} 次" if turnarounds > 0 else ""
        harvest_summary = format_harvest_summary(harvest_counts, catches)
        harvest_note = f"；收获统计：{harvest_summary}" if harvest_summary else ""
        runtime.log(f"海岸巡逻自动赶海结束：共捕捉 {catches} 次{turn_note_end}{eat_note_end}{harvest_note}。")
        return True
