"""Offline tests for coastal patrol auto-beachcombing (`海岸巡逻自动赶海`)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()
from action import coastal_beachcomb as cb_mod  # noqa: E402
from action import coastal_fishing as cf_mod  # noqa: E402


class _FakeRuntime:
    def __init__(self, frames):
        self.frames = list(frames)
        self.logs: list[str] = []
        self.stopped = False

    def capture(self):
        return self.frames.pop(0) if self.frames else "empty"

    def sleep(self, _s):
        pass

    def log(self, text, detail=False):
        self.logs.append(text)


class _FakeAdapter:
    def __init__(self):
        self.clicks = 0

    def check(self):
        pass

    def click_mouse(self, button, seconds=0.05):
        self.clicks += 1
        return True


class _FakeTongs:
    """Reports a prompt for every frame named `prompt`."""

    def detect(self, frame):
        return SimpleNamespace(icon_score=0.95) if frame == "prompt" else None


class BeachcombHelpersTests(unittest.TestCase):
    def test_step_mode_defaults_to_pulse(self):
        self.assertEqual(cb_mod.normalize_step_mode(None), "pulse")
        self.assertEqual(cb_mod.normalize_step_mode("PULSE"), "pulse")
        self.assertEqual(cb_mod.normalize_step_mode("bogus"), "pulse")
        self.assertEqual(cb_mod.normalize_step_mode("continuous"), "continuous")

    def test_pulse_pause_only_in_pulse_mode(self):
        self.assertFalse(cb_mod.pulse_should_pause("pulse", cb_mod.PULSE_WALK_S - 0.01))
        self.assertTrue(cb_mod.pulse_should_pause("pulse", cb_mod.PULSE_WALK_S))
        self.assertFalse(cb_mod.pulse_should_pause("continuous", 99.0))

    def test_catch_clicks_until_prompt_disappears(self):
        action = cb_mod.CoastalBeachcombAction()
        runtime = _FakeRuntime(["prompt", "gone"])
        adapter = _FakeAdapter()
        clicks, last = action._catch_target(runtime, adapter, _FakeTongs(), SimpleNamespace(icon_score=0.9))
        self.assertEqual(clicks, 2)
        self.assertEqual(adapter.clicks, 2)
        self.assertEqual(last, "gone")

    def test_catch_click_count_is_capped(self):
        action = cb_mod.CoastalBeachcombAction()
        runtime = _FakeRuntime(["prompt"] * 10)
        adapter = _FakeAdapter()
        clicks, _ = action._catch_target(runtime, adapter, _FakeTongs(), SimpleNamespace(icon_score=0.9))
        self.assertEqual(clicks, cb_mod.MAX_CLICKS_PER_TARGET)

    def test_shared_stop_messages_use_task_label(self):
        runtime = _FakeRuntime([])
        food = SimpleNamespace(ready=True, inspect=lambda _f: SimpleNamespace(hud_visible=True, food_configured=False))
        cont, ate, _ = cb_mod.CoastalBeachcombAction()._try_fallback_eat(
            runtime, food, None, auto_eat=True, exhausted_recoveries=0, reason="test"
        )
        self.assertFalse(cont)
        self.assertFalse(ate)
        self.assertIn("海岸巡逻赶海", runtime.logs[-1])

        runtime = _FakeRuntime([])
        cf_mod.CoastalFishingAction()._try_fallback_eat(
            runtime, food, None, auto_eat=False, exhausted_recoveries=0, reason="test"
        )
        self.assertIn("海岸巡逻钓鱼", runtime.logs[-1])


if __name__ == "__main__":
    unittest.main()
