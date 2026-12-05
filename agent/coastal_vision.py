"""Registration-free OpenCV vision helpers for top-down coastal patrol fishing.

Provides four geometry- and optics-based detectors normalized to 1280x720:
1. `segment_open_ocean`: Segments deep fish-bearing ocean (strongly red-absorbed
   high-saturation cyan-blue water) while rejecting shallow green coral flats,
   dry/wet beach sand, rocks, and wooden piers.
2. `analyze_coastline`: Tracks the shoreline drop-off boundary on either side
   (`"left"` or `"right"`) and computes a pure-pursuit lookahead steering error
   so the character walks smoothly along curved coasts and shoals.
3. `detect_fish_shadows`: Finds dark single-fish silhouettes and fish schools
   inside the open ocean via local green-channel background subtraction.
4. `detect_cast_reticle`: Locates the held-LMB cast target indicator using
   high-pass bobber template matching + elliptical ring continuity to classify
   `"hit"` (solid glowing ring locked onto fish), `"miss"` (dashed ring on open
   water), or `"red"` (invalid hollow red ring on land).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from daily.runtime import RESOURCE


COAST_RED_LINE_ROI = (80, 100, 1120, 480)
PLAYER_SCREEN_CENTER = (640.0, 420.0)

_BOBBER_SCALES = (0.80, 0.88, 0.96, 1.0, 1.08, 1.16)
_BOBBER_MATCH_THRESHOLD = 0.56
_ELLIPSE_THETAS = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
_ELLIPSE_COS = np.cos(_ELLIPSE_THETAS)
_ELLIPSE_SIN = np.sin(_ELLIPSE_THETAS)
_RED_THETAS = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
_RED_COS = np.cos(_RED_THETAS)
_RED_SIN = np.sin(_RED_THETAS)

_MICRO_SWEEP_OFFSETS: tuple[tuple[int, int], ...] = (
    (36, 0),
    (0, -32),
    (-36, 0),
    (0, 32),
    (52, -26),
    (-52, 26),
)

# Relative water-scan sweep for stationary fishing when no fish shadow is pre-localized.
# In Petit Planet, ~3.5-4.5 relative mouse counts move the reticle ~1 px on 1280x720, so
# ~280 counts steps ~70 px (~1 reticle radius) without skipping over a fish.
_STATIONARY_SWEEP_DELTAS: tuple[tuple[int, int], ...] = (
    (-280, 0),
    (-280, 0),
    (0, -210),
    (280, 0),
    (280, 0),
    (280, 0),
    (280, 0),
    (0, 210),
    (-280, 0),
    (-280, 0),
    (0, 200),
    (-280, 0),
    (520, 0),
)


@dataclass(frozen=True)
class CoastlineState:
    ocean_side: str  # "left" | "right"
    ocean_ratio: float
    ahead_x: float | None
    side_x: float | None
    steer_err_x: float | None  # >0: steer right, <0: steer left
    ahead_rows: int
    side_rows: int
    has_ahead_coast: bool
    front_ocean_ratio: float = 0.0  # deep-ocean fraction directly ahead (top-center band)
    inland_ocean_ratio: float = 0.0  # deep-ocean fraction on the inland half opposite `ocean_side`


@dataclass(frozen=True)
class FishShadow:
    cx: float
    cy: float
    area_px: int
    peak_contrast: float
    box: tuple[int, int, int, int]
    dist_to_player: float
    is_gold: bool = False
    source: str = "primary"


ADAPTIVE_FISH_BRANCHES: tuple[str, ...] = (
    "primary",
    "day_neutral",
    "gold",
    "dusk_chroma",
    "night_rim",
)


FISH_TARGET_QUALITIES = ("all", "gold_priority", "gold_only")


def normalize_fish_target_quality(raw: object) -> str:
    """Normalize fish quality policy to `"all" | "gold_priority" | "gold_only"`."""
    val = str(raw or "all").strip().lower()
    return val if val in FISH_TARGET_QUALITIES else "all"


def select_fish_shadows(
    fishes: list[FishShadow],
    target_quality: str = "all",
) -> list[FishShadow]:
    """Filter and prioritize detected fish shadows according to `target_quality`.

    - `"all"`: keep original distance/size ranking.
    - `"gold_priority"`: place gold-rimmed high-quality fish shadows ahead of ordinary
      ones while preserving relative ordering within each tier.
    - `"gold_only"`: keep only gold-rimmed high-quality fish shadows.
    """
    policy = normalize_fish_target_quality(target_quality)
    if not fishes or policy == "all":
        return list(fishes)
    if policy == "gold_only":
        return [f for f in fishes if f.is_gold]
    gold = [f for f in fishes if f.is_gold]
    normal = [f for f in fishes if not f.is_gold]
    return gold + normal


def ready_fish_shadows(
    castable: list[FishShadow],
    target_quality: str = "all",
) -> list[FishShadow]:
    """Keep the castable shadows that are already close enough to stop and cast at.

    A shadow still far ahead near the top of the screen (`cy < 180` and more than 400 px
    away) is approached by walking first. It must not hide a nearer shadow ranked behind
    it, except under `"gold_priority"` where a far gold shadow is deliberately walked up to.
    """
    ready = [f for f in castable if f.cy >= 180.0 or f.dist_to_player <= 400.0]
    if (
        normalize_fish_target_quality(target_quality) == "gold_priority"
        and castable
        and castable[0].is_gold
        and castable[0] not in ready
    ):
        return []
    return ready


class FishSightingTracker:
    """Position memory for patrol fish sightings on the walking top-down camera.

    Two jobs that a bare frame counter cannot do:
    1. **Same-place confirmation**: a shadow only counts as re-seen when a later frame
       shows a shadow near where it was before, so wave glints and foam flicker popping
       up at unrelated places never add up to a confirmed fish. Every shadow in view is
       followed separately, so two real fish that flicker in and out alternately still
       confirm, each tolerating one empty frame (surf briefly covering it).
    2. **Rejected-spot memory**: a spot whose aim was cancelled is ignored on its own,
       drifting down-screen with the walk, instead of blanking fish detection over the
       whole sea. It is ignored no longer than the whole sea used to be, so a real fish
       still gets its retry; only a spot that fails again is ignored for longer. When a
       remembered position becomes too uncertain to trust, the tracker falls back to the
       old whole-sea pause for what is left of it.

    The walk scrolls shore scenery down-screen at roughly 34..55 px/s. Camera yaw rotates
    the scene around the player by an amount that depends on the game's camera sensitivity,
    so yaw only widens the matching radius; a spot that became too uncertain is forgotten.
    """

    WALK_SCROLL_PX_S = 45.0
    WALK_SCROLL_SPREAD_PX_S = 14.0
    YAW_SPREAD_PER_COUNT = 0.004  # px of uncertainty per mouse count, per px from the player
    MAX_REJECT_RADIUS = 260.0
    STRIKE_MEMORY_S = 15.0

    def __init__(self, player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER) -> None:
        self._player_xy = player_xy
        # Followed shadows: [x, y, seen_at, hits, misses, abs_camera_counts].
        self._tracks: list[list[float]] = []
        # Rejected spots: [x, y, base_radius, expires_at, walk_time_at, net_yaw_counts, blind_until].
        self._rejected: list[list[float]] = []
        # Recent failed aims, to recognise a spot failing twice: [x, y, walk_time_at, at].
        self._strikes: list[list[float]] = []
        # Whole-sea pause inherited from a rejected spot whose position could no longer be trusted.
        self._blind_until: float = 0.0
        # Frames in a row that showed shadows while none was re-seen in place (glint-like).
        self.unconfirmed_frames: int = 0
        # After-yaw place check of the re-check (see `note_yaw_place`); survives `reset()`.
        self.yaw_gate_enabled: bool = True
        self._yaw_place_rejects: int = 0

    def _player_dist(self, x: float, y: float) -> float:
        return float(np.hypot(x - self._player_xy[0], y - self._player_xy[1]))

    def note_yaw_place(self, held_place: bool) -> bool:
        """Record whether the re-check found the shadow in place after its yaw.

        How far a yaw moves the scene depends on the game's camera sensitivity. Two place
        rejections in a row switch the after-yaw place check off for the rest of the session
        rather than leave it rejecting real fish. Returns True when this call switched it off.
        """
        if not self.yaw_gate_enabled:
            return False
        if held_place:
            self._yaw_place_rejects = 0
            return False
        self._yaw_place_rejects += 1
        if self._yaw_place_rejects >= 2:
            self.yaw_gate_enabled = False
            return True
        return False

    def reset(self) -> None:
        """Forget every position (camera turned around or re-pitched: they are stale)."""
        self._tracks.clear()
        self._rejected.clear()
        self._strikes.clear()
        self._blind_until = 0.0
        self.unconfirmed_frames = 0

    def clear_sightings(self) -> None:
        self._tracks.clear()
        self.unconfirmed_frames = 0

    def note_yaw(self, dx: int) -> None:
        """Record a patrol steering yaw so remembered positions loosen accordingly."""
        for track in self._tracks:
            track[5] += abs(float(dx))
        for spot in self._rejected:
            spot[5] += float(dx)

    def note_pitch(self, dy: int) -> None:
        """Record a pitch nudge; it can shift shadows being confirmed if pitch was not clamped."""
        for track in self._tracks:
            track[5] += abs(float(dy))

    def reject(
        self,
        x: float,
        y: float,
        *,
        now: float,
        walk_time: float,
        ttl_s: float,
        radius: float = 95.0,
        repeat_ttl_s: float | None = None,
    ) -> bool:
        """Ignore shadows around `(x, y)` for `ttl_s` seconds; return True for a repeat failure.

        With `repeat_ttl_s`, the spot counts as a failed aim: if an earlier failed aim was at
        this same (walk-compensated) spot, it is ignored for `repeat_ttl_s` instead.
        """
        if ttl_s <= 0.0:
            return False
        repeated = False
        blind_until = now + ttl_s
        if repeat_ttl_s is not None:
            self._strikes = [k for k in self._strikes if now - k[3] <= self.STRIKE_MEMORY_S]
            for sx, sy, s_walk, _ in self._strikes:
                walked = max(0.0, walk_time - s_walk)
                reach = radius + 20.0 + self.WALK_SCROLL_SPREAD_PX_S * walked
                if float(np.hypot(x - sx, y - (sy + self.WALK_SCROLL_PX_S * walked))) <= reach:
                    repeated = True
                    break
            self._strikes.append([float(x), float(y), float(walk_time), now])
            if repeated:
                ttl_s = max(ttl_s, repeat_ttl_s)
        self._rejected.append(
            [float(x), float(y), float(radius), now + ttl_s, float(walk_time), 0.0, blind_until]
        )
        return repeated

    def filter_rejected(
        self,
        fishes: list[FishShadow],
        *,
        now: float,
        walk_time: float,
    ) -> list[FishShadow]:
        """Drop shadows lying on a still-remembered rejected spot."""
        zones: list[tuple[float, float, float]] = []
        kept_spots: list[list[float]] = []
        for spot in self._rejected:
            x, y, base_r, expires_at, walk_at, net_yaw, blind_until = spot
            if now >= expires_at:
                continue
            walked = max(0.0, walk_time - walk_at)
            radius = (
                base_r
                + self.WALK_SCROLL_SPREAD_PX_S * walked
                + self.YAW_SPREAD_PER_COUNT * self._player_dist(x, y) * abs(net_yaw)
            )
            if radius > self.MAX_REJECT_RADIUS:
                # Position no longer trustworthy: pause the whole sea for the rest of the
                # spot's basic ignore time, exactly as the patrol did before it had a memory.
                self._blind_until = max(self._blind_until, blind_until)
                continue
            kept_spots.append(spot)
            zones.append((x, y + self.WALK_SCROLL_PX_S * walked, radius))
        self._rejected = kept_spots
        if now < self._blind_until:
            return []
        if not zones:
            return list(fishes)
        return [
            f
            for f in fishes
            if all(float(np.hypot(f.cx - zx, f.cy - zy)) > zr for zx, zy, zr in zones)
        ]

    def observe(self, fishes: list[FishShadow], now: float) -> tuple[FishShadow, int] | None:
        """Feed this frame's ready shadows (ranked); return `(shadow, same-place sightings)`.

        Returns the best-ranked shadow already seen at least twice in place, else the
        best-ranked shadow with a count of 1, else `None` when the frame shows no shadow.
        """
        if not fishes:
            for track in self._tracks:
                track[4] += 1
            self._tracks = [t for t in self._tracks if t[4] < 2]
            if not self._tracks:
                self.unconfirmed_frames = 0
            return None

        matched: set[int] = set()
        next_tracks: list[list[float]] = []
        seen: list[tuple[FishShadow, int]] = []
        for fish in fishes:
            best_idx: int | None = None
            best_d = float("inf")
            for idx, track in enumerate(self._tracks):
                if idx in matched:
                    continue
                gate = max(95.0, min(175.0, 70.0 + 260.0 * max(0.0, now - track[2])))
                gate += self.YAW_SPREAD_PER_COUNT * self._player_dist(track[0], track[1]) * track[5]
                d = float(np.hypot(fish.cx - track[0], fish.cy - track[1]))
                if d <= gate and d < best_d:
                    best_idx, best_d = idx, d
            hits = 1
            if best_idx is not None:
                matched.add(best_idx)
                hits = int(self._tracks[best_idx][3]) + 1
            next_tracks.append([fish.cx, fish.cy, now, float(hits), 0.0, 0.0])
            seen.append((fish, hits))
        for idx, track in enumerate(self._tracks):
            if idx in matched:
                continue
            track[4] += 1
            if track[4] < 2:
                next_tracks.append(track)
        self._tracks = next_tracks

        for fish, hits in seen:
            if hits >= 2:
                self.unconfirmed_frames = 0
                return (fish, hits)
        self.unconfirmed_frames += 1
        return seen[0]


@dataclass(frozen=True)
class ShoreFeatures:
    """Rotation- and translation-invariant ORB features on static shore scenery."""

    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None


_SHORE_ORB = cv2.ORB_create(nfeatures=500)
_SHORE_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


@dataclass(frozen=True)
class CastReticle:
    state: str  # "hit" | "miss" | "red"
    cx: int
    cy: int
    score: float
    coverage: float
    transitions: int
    inner_bright: int


@dataclass(frozen=True)
class AimResult:
    status: str  # "hit_cast" | "fallback_cast" | "cancelled" | "stamina" | "stopped"
    frame: object
    drop_xy: tuple[int, int] | None = None
    cancel_reason: str | None = None  # "on_target_miss" | "out_of_range" | "no_reticle" | "other_player_cast" | "timeout"
    target_source: str | None = None
    rejected_sources: tuple[str, ...] = ()
    aim_frame: object = None
    ring_diag: tuple[float, int, int] | None = None
    target_xy: tuple[float, float] | None = None  # last tracked target on the aim camera


class CoastalAdaptiveTracker:
    """Session-scoped online adaptation complementing static coastal optical rules.

    Two strictly bounded closed-loop mechanisms:
    1. **Cross-frame EMA ocean appearance tracking**: Learns the calm interior color
       statistics (BGR, V, B-G, R-B and robust MAD spreads) from statically confirmed
       deep-ocean frames. Only activates as a transitional fallback when all static
       tiers collapse (`area < 20000`), while preserving hard physical rejections
       against glowing blue/pink surf foam, saturated red sand, green reefs/grass,
       and beige inland plazas, and staying bounded within an anchor drift envelope.
    2. **Reticle `hit / miss` closed-loop per-branch sensitivity**: Scales contrast
       thresholds per detection branch within tight safety bounds (`[0.78, 1.35]`,
       `[0.85, 1.35]` for `"gold"`) without ever loosening geometric, hue, surf, or
       shore-attachment guards:
       - Confirmed `on_target_miss` (reticle stayed dashed on candidate) tightens ONLY
         the offending branch and reels back any over-relaxed dry-spell probe.
       - Confirmed `hit_cast` (solid reticle on real fish) gently relaxes prior
         penalties and retains a working loosened probe under dim/low-contrast scenes.
       - Prolonged zero-candidate patrol over confirmed deep ocean gently lowers
         contrast thresholds step-by-step to recover faint fish shadows.
       - Significant lighting transitions automatically decay stale branch biases
         halfway back toward neutral `1.0`.
    """

    MIN_CONFIRM_FRAMES = 3
    MIN_SCALE = 0.78
    GOLD_MIN_SCALE = 0.85
    MAX_SCALE = 1.35

    def __init__(self) -> None:
        # Cross-frame ocean appearance EMA state.
        self.confirmed_frames: int = 0
        self.ema_b: float = 0.0
        self.ema_g: float = 0.0
        self.ema_r: float = 0.0
        self.ema_v: float = 0.0
        self.ema_s: float = 0.0
        self.ema_bg: float = 0.0
        self.ema_rb: float = 0.0
        self.ema_b_std: float = 10.0
        self.ema_g_std: float = 10.0
        self.ema_r_std: float = 10.0
        self.ema_v_std: float = 10.0
        self.ema_bg_std: float = 8.0
        self.ema_rb_std: float = 10.0
        self.anchor_v: float = 0.0
        self.anchor_bg: float = 0.0
        self.anchor_rb: float = 0.0
        self.fallback_streak: int = 0
        self.lost_frames: int = 0
        self.ema_rescues: int = 0
        self.last_ocean_mode: str = "init"

        # Closed-loop sensitivity state.
        self.global_scale: float = 1.0
        self.branch_bias: dict[str, float] = {b: 1.0 for b in ADAPTIVE_FISH_BRANCHES}
        self.hit_count: int = 0
        self.false_positive_count: int = 0
        self.verify_reject_streak: int = 0
        self._verify_reject_source: str | None = None
        self.last_activity_at: float | None = None
        self.last_relax_at: float | None = None
        self._last_calib_v: float | None = None
        self._last_calib_rb: float | None = None

    @property
    def ocean_ready(self) -> bool:
        return self.confirmed_frames >= self.MIN_CONFIRM_FRAMES

    @staticmethod
    def _robust_stats(arr: np.ndarray) -> tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return med, max(3.0, 1.4826 * mad)

    def _decay_biases_on_lighting_shift(self) -> None:
        if self._last_calib_v is None or self._last_calib_rb is None:
            self._last_calib_v = self.ema_v
            self._last_calib_rb = self.ema_rb
            return
        if abs(self.ema_v - self._last_calib_v) >= 18.0 or abs(self.ema_rb - self._last_calib_rb) >= 24.0:
            self.global_scale = round(1.0 + 0.5 * (self.global_scale - 1.0), 4)
            for name in list(self.branch_bias):
                self.branch_bias[name] = round(1.0 + 0.5 * (self.branch_bias[name] - 1.0), 4)
            self._last_calib_v = self.ema_v
            self._last_calib_rb = self.ema_rb

    def observe_static_ocean(
        self,
        b: np.ndarray,
        g: np.ndarray,
        r: np.ndarray,
        ss: np.ndarray,
        vv: np.ndarray,
        ocean_mask: np.ndarray,
    ) -> None:
        """Update ocean EMA and reset anchor from a statically confirmed ocean mask."""
        mask_s = ocean_mask[::8, ::8] > 0
        if int(np.count_nonzero(mask_s)) < 300:
            return
        bs = b[::8, ::8][mask_s]
        gs = g[::8, ::8][mask_s]
        rs = r[::8, ::8][mask_s]
        ss_s = ss[::8, ::8][mask_s].astype(np.float32)
        vs = vv[::8, ::8][mask_s].astype(np.float32)
        bgs = bs - gs
        rbs = rs - bs

        med_v, std_v = self._robust_stats(vs)
        if std_v > 32.0:
            return
        med_b, std_b = self._robust_stats(bs)
        med_g, std_g = self._robust_stats(gs)
        med_r, std_r = self._robust_stats(rs)
        med_s = float(np.median(ss_s))
        med_bg, std_bg = self._robust_stats(bgs)
        med_rb, std_rb = self._robust_stats(rbs)

        alpha = 1.0 if self.confirmed_frames == 0 else max(0.35, 1.0 / float(self.confirmed_frames + 1))
        self.ema_b = (1.0 - alpha) * self.ema_b + alpha * med_b
        self.ema_g = (1.0 - alpha) * self.ema_g + alpha * med_g
        self.ema_r = (1.0 - alpha) * self.ema_r + alpha * med_r
        self.ema_v = (1.0 - alpha) * self.ema_v + alpha * med_v
        self.ema_s = (1.0 - alpha) * self.ema_s + alpha * med_s
        self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * med_bg
        self.ema_rb = (1.0 - alpha) * self.ema_rb + alpha * med_rb

        self.ema_b_std = (1.0 - alpha) * self.ema_b_std + alpha * min(24.0, std_b)
        self.ema_g_std = (1.0 - alpha) * self.ema_g_std + alpha * min(24.0, std_g)
        self.ema_r_std = (1.0 - alpha) * self.ema_r_std + alpha * min(24.0, std_r)
        self.ema_v_std = (1.0 - alpha) * self.ema_v_std + alpha * min(24.0, std_v)
        self.ema_bg_std = (1.0 - alpha) * self.ema_bg_std + alpha * min(18.0, std_bg)
        self.ema_rb_std = (1.0 - alpha) * self.ema_rb_std + alpha * min(22.0, std_rb)

        self.anchor_v = med_v
        self.anchor_bg = med_bg
        self.anchor_rb = med_rb
        self.confirmed_frames += 1
        self.fallback_streak = 0
        self.lost_frames = 0
        self.last_ocean_mode = "static"
        self._decay_biases_on_lighting_shift()

    def observe_ema_ocean(
        self,
        med_b: float,
        med_g: float,
        med_r: float,
        med_v: float,
        med_s: float,
        med_bg: float,
        med_rb: float,
    ) -> None:
        """Gently blend ocean EMA on a validated transitional fallback frame."""
        alpha = 0.12
        self.ema_b = (1.0 - alpha) * self.ema_b + alpha * med_b
        self.ema_g = (1.0 - alpha) * self.ema_g + alpha * med_g
        self.ema_r = (1.0 - alpha) * self.ema_r + alpha * med_r
        self.ema_v = (1.0 - alpha) * self.ema_v + alpha * med_v
        self.ema_s = (1.0 - alpha) * self.ema_s + alpha * med_s
        self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * med_bg
        self.ema_rb = (1.0 - alpha) * self.ema_rb + alpha * med_rb
        self.fallback_streak += 1
        self.lost_frames = 0
        self.ema_rescues += 1
        self.last_ocean_mode = "ema_tracked"
        self._decay_biases_on_lighting_shift()

    def observe_ocean_lost(self) -> None:
        """Record a frame with no valid ocean; reset stale EMA if ocean disappears for long."""
        self.lost_frames += 1
        self.last_ocean_mode = "lost"
        if self.lost_frames >= 12:
            self.confirmed_frames = 0
            self.fallback_streak = 0

    def branch_scale(self, branch: str) -> float:
        """Return effective contrast threshold multiplier for `branch`."""
        raw = self.global_scale * self.branch_bias.get(branch, 1.0)
        lo = self.GOLD_MIN_SCALE if branch == "gold" else self.MIN_SCALE
        return float(max(lo, min(self.MAX_SCALE, raw)))

    def record_patrol_tick(
        self,
        now: float,
        *,
        ocean_ratio: float,
        had_candidates: bool,
    ) -> str | None:
        """Gently relax contrast thresholds after prolonged zero-fish patrol over open ocean."""
        if self.last_activity_at is None:
            self.last_activity_at = now
        if had_candidates or ocean_ratio < 0.06:
            self.last_activity_at = now
            self.last_relax_at = None
            return None
        elapsed = now - self.last_activity_at
        if elapsed < 22.0:
            return None
        if self.last_relax_at is not None and (now - self.last_relax_at) < 14.0:
            return None
        self.last_relax_at = now
        prev = self.global_scale
        changed = False
        if self.global_scale > self.MIN_SCALE + 1e-6:
            self.global_scale = max(self.MIN_SCALE, round(self.global_scale - 0.06, 4))
            changed = True
        for name, bias in list(self.branch_bias.items()):
            if bias > 1.0 + 1e-6:
                self.branch_bias[name] = max(1.0, round(bias - 0.03, 4))
                changed = True
        if changed:
            return (
                f"连续巡逻 {int(elapsed)}s 暂未发现鱼影（海面占比 {ocean_ratio * 100:.0f}%），"
                f"在线自适应微调识鱼灵敏度系数（{prev:.2f} -> {self.global_scale:.2f}）。"
            )
        return None

    def record_verify_result(
        self,
        *,
        verified: bool,
        candidate: FishShadow | None = None,
        now: float | None = None,
    ) -> str | None:
        """Slightly tighten a branch if multi-angle verification rejects 3 candidates in a row."""
        if verified:
            self.verify_reject_streak = 0
            self._verify_reject_source = None
            if now is not None:
                self.last_activity_at = now
            return None
        src = candidate.source if candidate is not None else "primary"
        if self._verify_reject_source == src:
            self.verify_reject_streak += 1
        else:
            self._verify_reject_source = src
            self.verify_reject_streak = 1
        if self.verify_reject_streak < 3:
            return None
        self.verify_reject_streak = 0
        self._verify_reject_source = None
        prev = self.branch_scale(src)
        cur_bias = self.branch_bias.get(src, 1.0)
        self.branch_bias[src] = min(1.30, round(cur_bias + 0.04, 4))
        after = self.branch_scale(src)
        if abs(after - prev) >= 0.01:
            return (
                f"连续 3 次换视角二次确认未命中（疑似水面反光），"
                f"温和收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
            )
        return None

    def record_aim_outcome(
        self,
        aim_res: AimResult,
        *,
        candidate: FishShadow | None = None,
        now: float | None = None,
    ) -> str | None:
        """Update per-branch sensitivity from ground-truth reticle `hit_cast` / `on_target_miss`."""
        notes: list[str] = []
        for r_src in aim_res.rejected_sources:
            self.false_positive_count += 1
            prev_r = self.branch_scale(r_src)
            self.branch_bias[r_src] = min(self.MAX_SCALE, round(self.branch_bias.get(r_src, 1.0) + 0.08, 4))
            after_r = self.branch_scale(r_src)
            if abs(after_r - prev_r) >= 0.01:
                notes.append(f"{r_src}({prev_r:.2f}->{after_r:.2f})")

        src = aim_res.target_source or (candidate.source if candidate is not None else "primary")
        if aim_res.status == "hit_cast":
            self.hit_count += 1
            self.verify_reject_streak = 0
            self._verify_reject_source = None
            if now is not None:
                self.last_activity_at = now
                self.last_relax_at = None
            cur_bias = self.branch_bias.get(src, 1.0)
            if cur_bias > 1.0:
                self.branch_bias[src] = max(1.0, round(cur_bias - 0.04, 4))
            if self.global_scale > 1.0:
                self.global_scale = max(1.0, round(self.global_scale - 0.04, 4))
            if notes:
                return f"定点瞄准过程中剔除误检分支并自动收紧：{', '.join(notes)}。"
            return None

        if aim_res.status == "cancelled" and aim_res.cancel_reason == "on_target_miss":
            self.false_positive_count += 1
            prev = self.branch_scale(src)
            cur_bias = self.branch_bias.get(src, 1.0)
            self.branch_bias[src] = min(self.MAX_SCALE, round(cur_bias + 0.09, 4))
            if self.global_scale < 1.0:
                self.global_scale = min(1.0, round(self.global_scale + 0.05, 4))
            after = self.branch_scale(src)
            if abs(after - prev) >= 0.01:
                return (
                    f"浮标覆盖目标但未亮实心环（确认非真鱼），"
                    f"在线收紧 {src} 分支阈值系数（{prev:.2f} -> {after:.2f}）。"
                )
        return None

    def diagnostic_tag(self) -> str:
        """Compact diagnostic suffix for patrol logs when online adaptation is active."""
        parts: list[str] = []
        if self.last_ocean_mode == "ema_tracked":
            parts.append(f"EMA海面追踪中(V≈{self.ema_v:.0f})")
        if abs(self.global_scale - 1.0) >= 0.01:
            parts.append(f"灵敏度系数 {self.global_scale:.2f}")
        if self.hit_count > 0 or self.false_positive_count > 0:
            parts.append(f"闭环命中/误检 {self.hit_count}/{self.false_positive_count}")
        return "，".join(parts)


def build_hud_mask(h: int, w: int) -> np.ndarray:
    """Mask static HUD corners in 1280x720 (Esc/top bar, quest tracker, Q/C/Enter, Z/Tab)."""
    hud = np.zeros((h, w), dtype=np.uint8)
    hud[:90, :] = 255
    # Left-top quest tracker (title + multi-line yellow objectives & counters + 'V 切换追踪' hint).
    hud[:272, :420] = 255
    hud[272:318, :190] = 255
    hud[615:, :215] = 255
    hud[520:, 960:] = 255
    return hud


def whiteness_highpass(bgr: np.ndarray, *, hsv: np.ndarray | None = None) -> np.ndarray:
    """Extract sharp white outlines invariant to cyan surf waves and deep-water gradients."""
    hsv_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    v = hsv_arr[:, :, 2].astype(np.float32)
    s = hsv_arr[:, :, 1].astype(np.float32)
    wmap = np.clip(v - 0.45 * s, 0.0, 255.0)
    h, w = wmap.shape[:2]
    # 0.5x downsampled Gaussian blur for sigma=5.0 matches full-res to <1 gray level at ~4x speed.
    small = cv2.resize(wmap, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap - bg, 0.0, 255.0).astype(np.uint8)


def _fast_morph_close(mask: np.ndarray, ksize: int) -> np.ndarray:
    """Run large elliptical MORPH_CLOSE at 0.5x resolution (~8x faster than full 720p)."""
    h, w = mask.shape[:2]
    if h < 120 or w < 120 or ksize < 15:
        return cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)),
        )
    hk = max(3, (ksize // 2) | 1)
    small = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    closed = cv2.morphologyEx(
        small,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
    )
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST)


def _segment_open_ocean_static(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    r_ratio: np.ndarray,
    fh: int,
    fw: int,
) -> np.ndarray:
    """Static multi-tier coastal ocean segmentation (strict / muted / dusk / bright-dusk / plum)."""
    def _extract_ocean(seed_mask: np.ndarray, s_min: int, r_cap: float) -> np.ndarray:
        bg = b - g
        seed_vs = vv[seed_mask]
        seed_bgs = bg[seed_mask]
        if seed_vs.size >= 3000:
            med_v = float(np.median(seed_vs))
            med_bg = float(np.median(seed_bgs))
            v_floor = max(32.0, min(95.0, med_v * 0.65))
            # Reject glowing bioluminescent/electric-blue breaking surf crests that are
            # simultaneously much brighter and far more blue-excessive than calm deep ocean.
            glow_surf = (
                (hh >= 95)
                & (hh <= 118)
                & (ss >= 140)
                & (vv >= med_v + 38.0)
                & (bg >= med_bg + 16.0)
            )
        else:
            v_floor = 48.0
            glow_surf = np.zeros((fh, fw), dtype=bool)

        if int(np.count_nonzero(glow_surf)) >= 400:
            # Strip tiny 2-6px floating fireflies/starlight dots and isolated bright-rim fish
            # highlights before dilating real glowing surf ribbons (large continuous bands).
            surf_clean = cv2.morphologyEx(
                glow_surf.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            n_sf, lbl_sf, st_sf, _ = cv2.connectedComponentsWithStats(surf_clean)
            surf_bands = np.zeros_like(surf_clean)
            for s_lbl in range(1, n_sf):
                if st_sf[s_lbl, cv2.CC_STAT_AREA] >= 250:
                    surf_bands[lbl_sf == s_lbl] = 255
            if np.any(surf_bands):
                surf_u8 = cv2.dilate(
                    surf_bands,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                )
                not_surf = surf_u8 == 0
            else:
                not_surf = np.ones((fh, fw), dtype=bool)
        else:
            not_surf = np.ones((fh, fw), dtype=bool)

        core = (
            (hh >= 92)
            & (hh <= 122)
            & (ss >= s_min)
            & (vv >= v_floor)
            & (r_ratio <= r_cap)
            & (bg >= 10.0)
            & not_surf
        ).astype(np.uint8) * 255

        core = cv2.morphologyEx(
            core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

        num, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        ocean = np.zeros_like(core)
        for lbl in range(1, num):
            if stats[lbl, cv2.CC_STAT_AREA] >= 8000:
                ocean[labels == lbl] = 255

        if not np.any(ocean):
            return ocean

        ocean = _fast_morph_close(ocean, 31)
        # Never let MORPH_CLOSE bridge back across glowing surf foam ribbons.
        ocean[~not_surf] = 0

        # Fill enclosed interior holes (fish shadows, reticles, small wave foam / moon spots),
        # but never swallow dark lacy pockets enclosed by glowing surf bands.
        inv = cv2.bitwise_not(ocean)
        num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv)
        for lbl in range(1, num_h):
            if st_h[lbl, cv2.CC_STAT_AREA] <= 28000:
                x, y, bw, bh, _ = st_h[lbl]
                if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                    if float(np.mean(~not_surf[lbl_h == lbl])) < 0.25:
                        ocean[lbl_h == lbl] = 255

        # Reject moonlit teal-blue inland grass (H ~ 94, B-G ~ 11..18, S ~ 198..223 reflecting
        # ambient moonlight red, textured grass blades) under cool night ambient lighting (no
        # sunlit warm sand or sunlit green grass in the surrounding scene), while keeping
        # daytime sunlit turquoise ocean (surrounded by warm golden sand/green grass), genuine
        # deep-blue night ocean (H >= 98, B-G >= 24), and shallow underwater night seagrass
        # (water absorbs red light so S >= 235, R/B <= 0.08).
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(ocean)
        suspicious: list[int] = []
        for c_lbl in range(1, num_c):
            if st_c[c_lbl, cv2.CC_STAT_AREA] < 8000:
                continue
            cm = lbl_c == c_lbl
            if (
                float(np.median(hh[cm])) < 98.0
                and float(np.median(bg[cm])) < 20.0
                and float(np.median(ss[cm])) < 230.0
            ):
                suspicious.append(c_lbl)
        if suspicious:
            hud_m = build_hud_mask(fh, fw)
            non_oc = (ocean == 0) & (hud_m == 0)
            non_oc_n = int(np.count_nonzero(non_oc))
            if non_oc_n >= 120000:
                day_land = non_oc & (
                    ((r > b + 15.0) & (vv >= 70.0)) | ((g > b + 15.0) & (vv >= 70.0))
                )
                if (float(np.count_nonzero(day_land)) / float(non_oc_n)) < 0.25:
                    lap_v = np.abs(cv2.Laplacian(vv, cv2.CV_32F, ksize=3))
                    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                    for c_lbl in suspicious:
                        cm_u8 = (lbl_c == c_lbl).astype(np.uint8) * 255
                        er = cv2.erode(cm_u8, er_k) > 0
                        if int(np.count_nonzero(er)) >= 500 and float(np.median(lap_v[er])) >= 2.5:
                            ocean[lbl_c == c_lbl] = 0
        return ocean

    # Clear/sunlit/night ocean has high blue purity (R/B <= 0.24, S >= 165). Under snow,
    # overcast mist, or deep-navy twilight, atmospheric haze lifts open-ocean R/B to
    # ~0.27..0.38; fall back to the adaptive muted-ocean pass whenever the strict pass fails
    # to produce a full open-ocean component (avoiding the case where a small 3k-7k px strip
    # satisfied strict_seed yet got discarded by the 8k component filter).
    strict_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 165)
        & (vv >= 32)
        & (r_ratio <= 0.24)
        & ((b - g) >= 14.0)
    )
    ocean = (
        _extract_ocean(strict_seed, 165, 0.24)
        if int(np.count_nonzero(strict_seed)) >= 3000
        else np.zeros((fh, fw), dtype=np.uint8)
    )
    strict_area = int(np.count_nonzero(ocean))
    # Bright sunlit ocean (median V > 125) has R/B <= 0.24 everywhere in deep water;
    # returning early avoids creeping into bright turquoise shallow reefs (R/B ~ 0.25..0.32).
    # In dark night/overcast ocean (median V <= 125), atmospheric horizon haze often lifts
    # outer deep ocean R/B from ~0.23 nearshore to ~0.26..0.32 offshore while nearshore strict
    # water still exceeds 20k px; allow the muted pass to recover the full deep ocean when it
    # expands the ocean area by >= 2x.
    strict_med_v = float(np.median(vv[strict_seed])) if strict_area >= 20000 else 0.0
    if strict_area >= 20000 and strict_med_v > 125.0:
        return ocean

    muted_seed = (
        (hh >= 93)
        & (hh <= 122)
        & (ss >= 140)
        & (vv >= 32)
        & (r_ratio <= 0.42)
        & ((b - g) >= 14.0)
    )
    muted_seed_count = int(np.count_nonzero(muted_seed))
    if muted_seed_count >= max(3000, int(strict_area * 1.6)):
        s_min = max(135, int(np.percentile(ss[muted_seed], 10)) - 10)
        r_cap = min(0.44, float(np.median(r_ratio[muted_seed])) + 0.09)
        muted_ocean = _extract_ocean(muted_seed, s_min, r_cap)
        if int(np.count_nonzero(muted_ocean)) >= max(20000, strict_area * 2):
            return muted_ocean
        if strict_area == 0:
            return muted_ocean

    # When a dark night/overcast ocean already covers >= 50% of visible water in strict_seed,
    # muted_ocean cannot reach 2x area even if 25-45% of the offshore deep-navy ocean is sliced
    # off by horizon haze (R/B ~ 0.24..0.34). Recover connected dark deep-navy water
    # (V <= strict_med_v + 10) without pulling in brighter nearshore surf/shallow shelves.
    if strict_area >= 20000 and strict_med_v <= 125.0:
        dark_haze_ext = (
            (ocean == 0)
            & (hh >= 100)
            & (hh <= 122)
            & (ss >= 165)
            & (vv >= 32)
            & (vv <= min(105.0, strict_med_v + 10.0))
            & (r_ratio <= 0.34)
            & ((b - g) >= 20.0)
        )
        if int(np.count_nonzero(dark_haze_ext)) >= 25000:
            merged_seed = strict_seed | dark_haze_ext
            r_cap_dh = min(0.36, max(0.30, float(np.median(r_ratio[merged_seed])) + 0.08))
            dh_ocean = _extract_ocean(merged_seed, 165, r_cap_dh)
            if int(np.count_nonzero(dh_ocean)) >= max(strict_area + 25000, int(strict_area * 1.25)):
                return dh_ocean

    # Sunset/dusk fallback: warm magenta/amber sky reflection lifts ocean R/B to 0.60..1.15
    # and drops saturation to 18..110 while deep water remains cool-slate relative to green
    # (B - G >= 4, H >= 95, V in [30, 108]), cleanly separated from red sunset sand (R >> B,
    # B < G), green shallow reef/grass (G >= B), and bright pink/white sunset surf foam.
    if strict_area < 20000:
        dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 108.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        dusk_foam = ((vv >= 106.0) & (ss <= 135) & ((b - g) >= 0.0)).astype(np.uint8) * 255
        # Remove tiny 2-4px floating firefly/petal specks before dilating real surf foam bands.
        dusk_foam = cv2.morphologyEx(
            dusk_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(dusk_foam)) >= 200:
            dusk_foam = cv2.dilate(
                dusk_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            dusk_core[dusk_foam > 0] = 0
        dusk_core = cv2.morphologyEx(
            dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dusk_core)
        dusk_ocean = np.zeros_like(dusk_core)
        for lbl in range(1, num_d):
            if st_d[lbl, cv2.CC_STAT_AREA] >= 12000:
                cm = lbl_d == lbl
                # True sunset/dusk water stays distinctly cooler than neutral night sand
                # (median B - G >= 7.5 vs ~6.0 on dark moonlit sand beaches).
                if float(np.median((b - g)[cm])) >= 7.5:
                    dusk_ocean[cm] = 255
        if int(np.count_nonzero(dusk_ocean)) >= max(20000, strict_area * 2):
            dusk_ocean = cv2.morphologyEx(
                dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            dusk_ocean[dusk_foam > 0] = 0
            inv_d = cv2.bitwise_not(dusk_ocean)
            nh_d, lh_d, sh_d, _ = cv2.connectedComponentsWithStats(inv_d)
            for lbl in range(1, nh_d):
                if sh_d[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_d[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(dusk_foam[lh_d == lbl] > 0)) < 0.25:
                            dusk_ocean[lh_d == lbl] = 255
            return dusk_ocean

        # Brighter cool-slate sunset ocean fallback (V up to 128, edge-touching large water body).
        bright_dusk_core = (
            (hh >= 95)
            & (ss >= 14)
            & (ss <= 155)
            & (vv >= 30.0)
            & (vv <= 128.0)
            & ((b - g) >= 4.0)
            & ((r - b) <= 18.0)
        ).astype(np.uint8) * 255
        bright_foam = ((vv >= 132.0) & (ss <= 125) & ((b - g) >= -4.0)).astype(np.uint8) * 255
        bright_foam = cv2.morphologyEx(
            bright_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(bright_foam)) >= 200:
            bright_foam = cv2.dilate(
                bright_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            bright_dusk_core[bright_foam > 0] = 0
        bright_dusk_core = cv2.morphologyEx(
            bright_dusk_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_bd, lbl_bd, st_bd, _ = cv2.connectedComponentsWithStats(bright_dusk_core)
        bright_dusk_ocean = np.zeros_like(bright_dusk_core)
        for lbl in range(1, num_bd):
            x, y, bw, bh, area = st_bd[lbl]
            if area >= 20000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                cm = lbl_bd == lbl
                if float(np.median((b - g)[cm])) >= 7.5:
                    bright_dusk_ocean[cm] = 255
        if int(np.count_nonzero(bright_dusk_ocean)) >= max(25000, strict_area * 2):
            bright_dusk_ocean = cv2.morphologyEx(
                bright_dusk_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            bright_dusk_ocean[bright_foam > 0] = 0
            return bright_dusk_ocean

        # Peak crimson/plum sunset reflection fallback: intense warm sky reflection turns
        # calm deep ocean into muted low-saturation plum/mauve (S in [18, 105], V in [40, 122],
        # |B - G| <= 10, R - B in [-5, 38], R - G in [8, 35], low spatial variance), staying
        # separated from saturated red sunset sand (S >= 120, R - B >= 50), green grass (G > R),
        # and beige inland plazas (G - B >= 15).
        plum_core = (
            (ss >= 18)
            & (ss <= 105)
            & (vv >= 40.0)
            & (vv <= 122.0)
            & ((g - b) <= 10.0)
            & ((b - g) >= -10.0)
            & ((r - b) >= -5.0)
            & ((r - b) <= 38.0)
            & ((r - g) >= 8.0)
            & ((r - g) <= 35.0)
        ).astype(np.uint8) * 255
        plum_foam = ((vv >= 125.0) & (ss <= 120)).astype(np.uint8) * 255
        plum_foam = cv2.morphologyEx(
            plum_foam, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        if int(np.count_nonzero(plum_foam)) >= 200:
            plum_foam = cv2.dilate(
                plum_foam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            plum_core[plum_foam > 0] = 0
        plum_core = cv2.morphologyEx(
            plum_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(plum_core)
        plum_ocean = np.zeros_like(plum_core)
        for lbl in range(1, num_p):
            x, y, bw, bh, area = st_p[lbl]
            if area >= 25000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
                sub_mask = lbl_p == lbl
                if float(np.std(vv[sub_mask])) <= 22.0:
                    plum_ocean[sub_mask] = 255
        if int(np.count_nonzero(plum_ocean)) >= max(30000, strict_area * 2):
            plum_ocean = cv2.morphologyEx(
                plum_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            plum_ocean[plum_foam > 0] = 0
            inv_p = cv2.bitwise_not(plum_ocean)
            nh_p, lh_p, sh_p, _ = cv2.connectedComponentsWithStats(inv_p)
            for lbl in range(1, nh_p):
                if sh_p[lbl, cv2.CC_STAT_AREA] <= 20000:
                    x, y, bw, bh, _ = sh_p[lbl]
                    if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                        if float(np.mean(plum_foam[lh_p == lbl] > 0)) < 0.25:
                            plum_ocean[lh_p == lbl] = 255
            return plum_ocean
    return ocean


def _extract_ema_tracked_ocean(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hh: np.ndarray,
    ss: np.ndarray,
    vv: np.ndarray,
    tracker: CoastalAdaptiveTracker,
    *,
    min_area: int = 22000,
) -> np.ndarray | None:
    """Continuity fallback using the session's confirmed ocean EMA during lighting transitions.

    Never overrides successful static tiers; enforces hard anti-surf/anti-sand/anti-grass/
    anti-plaza guardrails, edge-touching large-body calm uniformity, and a bounded anchor
    drift envelope so EMA tracking can bridge dusk/midnight gaps without drifting onto land.
    """
    if not tracker.ocean_ready:
        return None
    fh, fw = b.shape[:2]
    vf = vv.astype(np.float32)
    bg = b - g
    rb = r - b

    # Hard anti-surf & anti-land physical guardrails (never relaxed by EMA).
    glow_surf = (
        (hh >= 95)
        & (hh <= 118)
        & (ss >= 140)
        & (vf >= tracker.ema_v + 38.0)
        & (bg >= tracker.ema_bg + 16.0)
    )
    bright_foam = (vf >= max(tracker.ema_v + 34.0, 118.0)) & (ss <= 135)
    foam_u8 = (glow_surf | bright_foam).astype(np.uint8) * 255
    foam_u8 = cv2.morphologyEx(
        foam_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    if int(np.count_nonzero(foam_u8)) >= 200:
        foam_u8 = cv2.dilate(
            foam_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        not_foam = foam_u8 == 0
    else:
        not_foam = np.ones((fh, fw), dtype=bool)

    not_red_sand = ~((ss >= 115) & (rb >= 40.0))
    not_green_land = (g - b) < 12.0
    not_beige_plaza = ~(((g - b) >= 10.0) & ((r - g) >= 8.0))

    tol_b = max(22.0, min(36.0, 3.2 * tracker.ema_b_std))
    tol_g = max(22.0, min(36.0, 3.2 * tracker.ema_g_std))
    tol_r = max(22.0, min(36.0, 3.2 * tracker.ema_r_std))
    tol_bg = max(16.0, min(28.0, 2.8 * tracker.ema_bg_std))
    tol_rb = max(24.0, min(36.0, 3.0 * tracker.ema_rb_std))

    ema_core = (
        (np.abs(b - tracker.ema_b) <= tol_b)
        & (np.abs(g - tracker.ema_g) <= tol_g)
        & (np.abs(r - tracker.ema_r) <= tol_r)
        & (np.abs(bg - tracker.ema_bg) <= tol_bg)
        & (np.abs(rb - tracker.ema_rb) <= tol_rb)
        & (vf >= max(14.0, tracker.ema_v - 30.0))
        & (vf <= min(235.0, tracker.ema_v + 30.0))
        & not_foam
        & not_red_sand
        & not_green_land
        & not_beige_plaza
    ).astype(np.uint8) * 255

    ema_core = cv2.morphologyEx(
        ema_core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    num_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(ema_core)
    ema_ocean = np.zeros_like(ema_core)
    lap_vf: np.ndarray | None = None
    for lbl in range(1, num_e):
        x, y, bw, bh, area = st_e[lbl]
        if area >= 22000 and (x <= 4 or y <= 4 or x + bw >= fw - 4 or y + bh >= fh - 4):
            sub_mask = lbl_e == lbl
            if float(np.std(vf[sub_mask])) <= 24.0 and float(np.std(bg[sub_mask])) <= 18.0:
                # Reject high-frequency tufted night grass blades under tree/cliff shadows
                # (median |Laplacian(V)| ~ 4.0 vs smooth calm twilight/night water <= 2.0).
                if lap_vf is None:
                    lap_vf = np.abs(cv2.Laplacian(vf, cv2.CV_32F, ksize=3))
                if float(np.median(lap_vf[sub_mask])) <= 3.0:
                    ema_ocean[sub_mask] = 255

    if int(np.count_nonzero(ema_ocean)) < min_area:
        return None

    ema_ocean = cv2.morphologyEx(
        ema_ocean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    ema_ocean[~not_foam] = 0
    inv_e = cv2.bitwise_not(ema_ocean)
    nh_e, lh_e, sh_e, _ = cv2.connectedComponentsWithStats(inv_e)
    for lbl in range(1, nh_e):
        if sh_e[lbl, cv2.CC_STAT_AREA] <= 22000:
            x, y, bw, bh, _ = sh_e[lbl]
            if x > 0 and y > 0 and x + bw < fw and y + bh < fh:
                if float(np.mean(~not_foam[lh_e == lbl])) < 0.25:
                    ema_ocean[lh_e == lbl] = 255

    mask_s = ema_ocean[::8, ::8] > 0
    if int(np.count_nonzero(mask_s)) < 300:
        return None
    new_b = float(np.median(b[::8, ::8][mask_s]))
    new_g = float(np.median(g[::8, ::8][mask_s]))
    new_r = float(np.median(r[::8, ::8][mask_s]))
    new_v = float(np.median(vf[::8, ::8][mask_s]))
    new_s = float(np.median(ss[::8, ::8][mask_s]))
    new_bg = new_b - new_g
    new_rb = new_r - new_b

    # Enforce bounded drift envelope relative to the last static-confirmed ocean anchor.
    if (
        abs(new_v - tracker.anchor_v) > 45.0
        or abs(new_bg - tracker.anchor_bg) > 28.0
        or abs(new_rb - tracker.anchor_rb) > 45.0
    ):
        return None

    tracker.observe_ema_ocean(new_b, new_g, new_r, new_v, new_s, new_bg, new_rb)
    return ema_ocean


def segment_open_ocean(
    bgr: np.ndarray,
    *,
    tracker: CoastalAdaptiveTracker | None = None,
) -> np.ndarray:
    """Return binary uint8 mask (0/255) of deep fish-bearing ocean water across lighting modes.

    Uses lighting-adaptive red suppression (`R / B <= 0.24`), blue-over-green dominance
    (`B - G >= 10`), and an adaptive per-frame brightness floor (`0.65 * median_ocean_V`,
    clamped to `[32, 95]`) so deep ocean segments cleanly from bright noon and warm sunset
    through twilight and dark night, while excluding shallow green coral shoals, wet/dry
    beach sand, boulders, and piers. Interior holes (fish shadows, cast reticles, moonlight
    reflections) are filled without bridging onto sand.

    When `tracker` is provided, statically confirmed ocean updates its cross-frame EMA
    appearance model, which serves as a bounded transitional fallback only if all static
    tiers collapse (`area < 20000`).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    r_ratio = r / np.maximum(b, 1.0)
    fh, fw = bgr.shape[:2]

    ocean = _segment_open_ocean_static(b, g, r, hh, ss, vv, r_ratio, fh, fw)
    if tracker is None:
        return ocean

    static_area = int(np.count_nonzero(ocean))
    if static_area >= 20000:
        tracker.observe_static_ocean(b, g, r, ss, vv, ocean)
        return ocean

    ema_ocean = _extract_ema_tracked_ocean(
        b, g, r, hh, ss, vv, tracker, min_area=max(22000, static_area * 2)
    )
    if ema_ocean is not None:
        return ema_ocean

    tracker.observe_ocean_lost()
    return ocean


def detect_ocean_side(bgr: np.ndarray, ocean_mask: np.ndarray | None = None) -> str | None:
    """Infer whether deep ocean lies on the `"left"` or `"right"` half of the screen."""
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    band = ocean[110:600, :]
    mid = band.shape[1] // 2
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0))
    if max(left_ratio, right_ratio) < 0.04:
        return None
    if abs(left_ratio - right_ratio) < 0.02:
        return "left" if left_ratio >= right_ratio else "right"
    return "left" if left_ratio > right_ratio else "right"


def analyze_coastline(
    bgr: np.ndarray,
    ocean_side: str,
    *,
    desired_offset_px: float = 140.0,
    ocean_mask: np.ndarray | None = None,
) -> CoastlineState:
    """Measure the shoreline drop-off boundary and compute pure-pursuit steering error.

    When `ocean_side == "left"`, we trace the rightmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 - desired_offset_px`.
    When `ocean_side == "right"`, we trace the leftmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 + desired_offset_px`.
    In both orientations, `steer_err_x > 0` means yaw right (`dx > 0`) and
    `steer_err_x < 0` means yaw left (`dx < 0`).
    """
    ocean = segment_open_ocean(bgr) if ocean_mask is None else ocean_mask
    fh, fw = ocean.shape[:2]
    ocean_ratio = float(np.mean(ocean[110:600, :] > 0))
    front_band = ocean[110:260, 480:800]
    front_ocean_ratio = float(np.mean(front_band > 0)) if front_band.size else 0.0
    inland_band = ocean[140:560, 680:] if ocean_side == "left" else ocean[140:560, :600]
    inland_ocean_ratio = float(np.mean(inland_band > 0)) if inland_band.size else 0.0

    # Select connected ocean component(s) belonging to the active coast side.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ocean)
    side_ocean = np.zeros_like(ocean)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 8000:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if ocean_side == "left" and x0 < fw // 2:
            side_ocean[labels == lbl] = 255
        elif ocean_side == "right" and x1 > fw // 2:
            side_ocean[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    for y in range(140, 500, 10):
        row = side_ocean[y, :]
        xs = np.nonzero(row)[0]
        if xs.size < 25:
            continue
        edge_x = float(xs[-1]) if ocean_side == "left" else float(xs[0])
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    side_sign = 1.0 if ocean_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        blended_x = 0.72 * ahead_x + 0.28 * side_x
        steer_err_x = blended_x - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return CoastlineState(
        ocean_side=ocean_side,
        ocean_ratio=ocean_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        ahead_rows=len(ahead_xs),
        side_rows=len(side_xs),
        has_ahead_coast=len(ahead_xs) >= 4,
        front_ocean_ratio=front_ocean_ratio,
        inland_ocean_ratio=inland_ocean_ratio,
    )


def _masked_local_means(
    fields: tuple[np.ndarray, ...],
    weight: np.ndarray,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> tuple[np.ndarray, ...]:
    """Compute smooth masked local Gaussian means for multiple fields sharing one weight mask."""
    h, w = weight.shape[:2]
    sw = max(8, w // scale)
    sh = max(8, h // scale)
    s_small = sigma / float(scale)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.GaussianBlur(w_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
    den_up = cv2.resize(den, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = den_up > 0.05
    inv_den = np.where(valid, 1.0 / np.maximum(den_up, 1e-4), 0.0)
    results: list[np.ndarray] = []
    for field in fields:
        f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(f_small, (0, 0), sigmaX=s_small, sigmaY=s_small)
        num_up = cv2.resize(num, (w, h), interpolation=cv2.INTER_LINEAR)
        results.append(np.where(valid, num_up * inv_den, field))
    return tuple(results)


def _masked_local_mean(
    field: np.ndarray,
    weight: np.ndarray,
    *,
    sigma: float = 30.0,
    scale: int = 4,
) -> np.ndarray:
    """Compute a smooth masked local Gaussian mean via 1/scale downsampling (~10x faster)."""
    return _masked_local_means((field,), weight, sigma=sigma, scale=scale)[0]


def detect_fish_shadows(
    bgr: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
    max_y: int = 575,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    tracker: CoastalAdaptiveTracker | None = None,
    exclude_xy: tuple[float, float] | None = None,
) -> list[FishShadow]:
    """Detect dark navy-indigo fish silhouettes & schools across varying time-of-day lighting.

    Lighting-adaptive invariants that work from bright noon and warm sunset to dark night
    while rejecting shore/wave/coral shadows and moonlight reflections:
    1. Relative local green-channel contrast (`dG / bg_G >= 0.18`) and relative luminance drop
       (`V <= bg_V - 7`) rather than fixed brightness ceilings, paired with the fish shader's
       navy-indigo hue shift (`dH = H - bg_H >= +3.2`, stricter `>= +4.2` near the drop-off).
    2. Distance transform from ocean boundary (`>= 8 px`) and dry/wet sand (`>= 46 px`) plus
       a 24-point surrounding ocean enclosure check (`>= 50%`) capture nearshore fish schools
       in bright turquoise water while rejecting wet-sand troughs and coral-edge caustics.
    3. When `tracker` is provided, per-branch contrast thresholds are gently scaled within
       safety bounds (`[0.78, 1.35]`, `[0.85, 1.35]` for gold) based on online reticle
       `hit / miss` feedback without ever relaxing hue, surf, or shore-attachment guards.
    """
    h, w = bgr.shape[:2]
    if ocean_mask is not None:
        ocean = ocean_mask
    elif tracker is not None:
        ocean = segment_open_ocean(bgr, tracker=tracker)
    else:
        ocean = segment_open_ocean(bgr)
    s_pri = tracker.branch_scale("primary") if tracker is not None else 1.0
    s_day = tracker.branch_scale("day_neutral") if tracker is not None else 1.0
    s_gold = tracker.branch_scale("gold") if tracker is not None else 1.0
    s_dusk = tracker.branch_scale("dusk_chroma") if tracker is not None else 1.0
    s_rim = tracker.branch_scale("night_rim") if tracker is not None else 1.0
    hud = build_hud_mask(h, w)
    if exclude_xy is not None:
        # Mask the active cast reticle & its outer glow halo during aiming so the bright
        # aiming ring on dark night water is never self-detected as a moving fish shadow.
        cv2.ellipse(
            hud,
            (int(round(exclude_xy[0])), int(round(exclude_xy[1]))),
            (78, 54),
            0.0,
            0.0,
            360.0,
            255,
            -1,
        )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    hh = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vv = hsv[:, :, 2].astype(np.float32)

    # Only treat desaturated pixels outside the segmented ocean as shore sand;
    # otherwise emissive pale-gold fish outlines in deep water self-mask as sand.
    sand_like = ((ocean == 0) & (ss <= 85.0) & (vv <= 220.0)).astype(np.uint8) * 255
    sand_like = cv2.morphologyEx(
        sand_like, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    dist_from_shore = cv2.distanceTransform(ocean, cv2.DIST_L2, 5)
    dist_from_sand = cv2.distanceTransform(cv2.bitwise_not(sand_like), cv2.DIST_L2, 5)

    search = (dist_from_shore >= 8.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search[:105, :] = False
    if max_y < h:
        search[max_y:, :] = False

    # Adaptive local water baseline covering dark night through bright sunlit/moonlit/overcast water.
    r_ratio = r / np.maximum(b, 1.0)
    ocean_px = ocean > 0
    ocean_px_s = ocean[::4, ::4] > 0
    if np.any(ocean_px_s):
        ocean_r_med = float(np.median(r_ratio[::4, ::4][ocean_px_s]))
        ocean_v_med = float(np.median(vv[::4, ::4][ocean_px_s]))
    else:
        ocean_r_med = float(np.median(r_ratio[ocean_px])) if np.any(ocean_px) else 0.12
        ocean_v_med = float(np.median(vv[ocean_px])) if np.any(ocean_px) else 120.0
    w_r_cap = max(0.20, min(0.44, ocean_r_med + 0.08))
    w_f = (
        ocean_px
        & (vv >= 28.0)
        & (vv <= 220.0)
        & (r_ratio <= w_r_cap)
        & (hh >= 89.0)
        & (hh <= 118.0)
    ).astype(np.float32)
    if int(np.count_nonzero(w_f)) < 2000 and np.any(ocean_px):
        w_f = ocean_px.astype(np.float32)
    bg_g, bg_v, bg_h = _masked_local_means((g, vv, hh), w_f, sigma=30.0)

    g_drop = bg_g - g
    g_rel_drop = g_drop / np.maximum(bg_g, 1.0)
    v_drop = bg_v - vv
    h_shift = hh - bg_h
    dark_scale = float(np.clip(ocean_v_med / 110.0, 0.55, 1.0))
    min_bg_diff = np.maximum(10.0 * dark_scale, 0.17 * bg_v)

    fish_px = (
        search
        & (g_drop >= 8.5 * dark_scale * s_pri)
        & (g_rel_drop >= 0.17 * s_pri)
        & (v_drop >= 7.0 * dark_scale * s_pri)
        & (h_shift >= 2.2)
        & (hh >= 99.0)
        & (hh <= 130.0)
        & ((b - g) >= min_bg_diff)
        & (r >= 2.0)
        & (r_ratio <= 0.44)
    ).astype(np.uint8) * 255

    fish_px = cv2.morphologyEx(
        fish_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    grouped = cv2.dilate(
        fish_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    )
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)

    # Compute unclipped dark silhouettes across the entire ocean (without shore-distance
    # cropping) so shadows cast from curbs, lampposts, planters, piers, or boulders remain
    # visibly attached to the water boundary instead of getting severed into fake "fish".
    # Use a 16-unit drop threshold and query the candidate's own pixels (`sub_raw`) so gentle
    # reef drop-off brightness gradients near glowing surf don't falsely merge offshore fish.
    unclipped_dark = ocean_px & ((v_drop >= 16.0) | (g_drop >= 16.0))
    _, dark_labels, _, _ = cv2.connectedComponentsWithStats(unclipped_dark.astype(np.uint8))
    shore_edge_mask = dist_from_shore <= 3.0
    shore_touch_cache: dict[int, bool] = {}

    def _is_shore_attached_shadow(
        bx: int,
        by: int,
        bbw: int,
        bbh: int,
        raw_mask: np.ndarray | None = None,
    ) -> bool:
        patch = dark_labels[by : by + bbh, bx : bx + bbw]
        nonzero = patch[raw_mask & (patch > 0)] if raw_mask is not None else patch[patch > 0]
        if nonzero.size == 0:
            return False
        u_lbls, counts = np.unique(nonzero, return_counts=True)
        dom = int(u_lbls[int(np.argmax(counts))])
        cached = shore_touch_cache.get(dom)
        if cached is not None:
            return cached
        attached = int(np.count_nonzero((dark_labels == dom) & shore_edge_mask)) >= 12
        shore_touch_cache[dom] = attached
        return attached

    px0, py0 = player_xy
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False, dtype=np.float32)
    ring_cos = np.cos(ring_thetas)
    ring_sin = np.sin(ring_thetas)
    candidates: list[FishShadow] = []
    for lbl in range(1, num):
        x, y, bw, bh, _ = stats[lbl]
        if max(bw, bh) > 200:
            continue
        sub_lbl = labels[y : y + bh, x : x + bw] == lbl
        sub_raw = (fish_px[y : y + bh, x : x + bw] > 0) & sub_lbl
        raw_px = int(np.sum(sub_raw))
        if raw_px < 75 or raw_px > 4500:
            continue
        if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
            continue
        ys, xs = np.nonzero(sub_raw)
        cx = x + float(np.mean(xs))
        cy = y + float(np.mean(ys))
        peak_dg = float(np.percentile(g_drop[y + ys, x + xs], 90))
        peak_rel = float(np.percentile(g_rel_drop[y + ys, x + xs], 90))
        med_dh = float(np.median(h_shift[y + ys, x + xs]))
        if peak_dg < 11.0 * dark_scale * s_pri or peak_rel < 0.22 * s_pri or med_dh < 3.0:
            continue
        # A dark aquatic silhouette cannot sit inside a glowing surf/shallow pocket far
        # brighter than the open ocean itself.
        body_v_vals = vv[y + ys, x + xs]
        body_g_vals = g[y + ys, x + xs]
        body_v_med = float(np.median(body_v_vals))
        if body_v_med > ocean_v_med + 25.0:
            continue
        shore_d = float(dist_from_shore[int(round(cy)), int(round(cx))])
        if shore_d < 18.0 and med_dh < 4.2:
            continue
        pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
        rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
        rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
        oc_ring = ocean[rys, rxs] > 0
        if float(np.mean(oc_ring)) < 0.50:
            continue
        # True 2D dark-island check against the 360-deg surrounding ocean ring: rejects
        # 1D bright-shallow-to-dark-deep reef drop-off steps and diffuse dark wave troughs
        # where the seaward side of the ring is just as dark or bluer than the candidate.
        ring_v_p25 = float(np.percentile(vv[rys[oc_ring], rxs[oc_ring]], 25))
        ring_g_p25 = float(np.percentile(g[rys[oc_ring], rxs[oc_ring]], 25))
        ring_h_p75 = float(np.percentile(hh[rys[oc_ring], rxs[oc_ring]], 75))
        body_v_dark = float(np.percentile(body_v_vals, 15))
        body_g_dark = float(np.percentile(body_g_vals, 15))
        body_h_med = float(np.median(hh[y + ys, x + xs]))
        if (
            (ring_v_p25 - body_v_med) < 3.5 * s_pri
            or (ring_v_p25 - body_v_dark) < 7.5 * s_pri
            or (ring_g_p25 - body_g_dark) < 6.0 * s_pri
            or (body_h_med - ring_h_p75) < -0.5
        ):
            continue
        dist = float(np.hypot(cx - px0, cy - py0))
        candidates.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=raw_px,
                peak_contrast=peak_dg,
                box=(int(x), int(y), int(bw), int(bh)),
                dist_to_player=dist,
                source="primary",
            )
        )

    # Secondary branch A: neutral-hue / daytime dark aquatic silhouettes surrounded 360deg
    # by brighter open ocean. Under sunlit turquoise water, fish shadows drop strongly in
    # luminance and green channel while keeping nearly the same hue as surrounding water
    # (dH ~ -2..+2, B - G ~ 6..18), so the navy-indigo hue-shift branch alone misses them.
    # Requiring the 25th percentile of the 24-point surrounding ocean ring to remain clearly
    # brighter than the fish body separates real fish islands from wave troughs & shore edges.
    v_rel_drop = v_drop / np.maximum(bg_v, 1.0)
    search_day = (dist_from_shore >= 12.0) & (dist_from_sand >= 46.0) & (hud == 0)
    search_day[:105, :] = False
    if max_y < h:
        search_day[max_y:, :] = False
    day_px = (
        search_day
        & (v_drop >= 16.0 * dark_scale * s_day)
        & (v_rel_drop >= 0.15 * s_day)
        & (g_drop >= 10.0 * dark_scale * s_day)
        & (g_rel_drop >= 0.14 * s_day)
        & (hh >= 85.0)
        & (hh <= 130.0)
        & ((b - g) >= 2.0)
        & (r_ratio <= 0.48)
    ).astype(np.uint8) * 255
    day_px = cv2.morphologyEx(
        day_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    if int(np.count_nonzero(day_px)) >= 95:
        day_grouped = cv2.dilate(
            day_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        d_num, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(day_grouped)
        for lbl in range(1, d_num):
            x, y, bw, bh, _ = d_stats[lbl]
            if max(bw, bh) > 220:
                continue
            sub_lbl = d_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (day_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 95 or raw_px > 5000:
                continue
            if _is_shore_attached_shadow(int(x), int(y), int(bw), int(bh), sub_raw):
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            body_v = float(np.median(vv[y + ys, x + xs]))
            body_g = float(np.median(g[y + ys, x + xs]))
            pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            ring_v_p25 = float(np.percentile(vv[rys, rxs], 25))
            ring_g_p25 = float(np.percentile(g[rys, rxs], 25))
            dv25 = ring_v_p25 - body_v
            dg25 = ring_g_p25 - body_g
            min_dg25 = min(20.0 * dark_scale, max(8.0, 0.17 * ring_g_p25)) * s_day
            if (
                dv25 < 22.0 * dark_scale * s_day
                or dg25 < min_dg25
                or (dv25 / max(ring_v_p25, 1.0)) < 0.19 * s_day
                or (dg25 / max(ring_g_p25, 1.0)) < 0.17 * s_day
            ):
                continue
            if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                continue
            dist = float(np.hypot(cx - px0, cy - py0))
            candidates.append(
                FishShadow(
                    cx=cx,
                    cy=cy,
                    area_px=raw_px,
                    peak_contrast=dv25,
                    box=(int(x), int(y), int(bw), int(bh)),
                    dist_to_player=dist,
                    source="day_neutral",
                )
            )

    # Secondary branch B: gold-rimmed high-quality fish silhouettes inside cool deep ocean.
    # Open ocean has B > G >> R (r - b << 0), while an emissive golden rim blended over cool
    # cyan-blue water produces a yellow/chartreuse-gold outline (H in [24, 60], S in [42, 98]
    # median, G >= R) rather than desaturated white sun-glint ripples (S ~ 26..33), red-orange
    # bobber floats (H ~ 13..20, R >> G), or hyper-saturated opaque UI waypoint/buff icons
    # (S > 105, R > G).
    search_gold = (dist_from_shore >= 10.0) & (dist_from_sand >= 50.0) & (hud == 0)
    search_gold[:105, :] = False
    if max_y < h:
        search_gold[max_y:, :] = False
    # Exclude the player's own body and floating yellow overhead nameplate/title directly
    # above player_xy (default (640, 420); nameplate sits around y ~ 285..310) when wading
    # into shallow underwater seagrass surrounded by ocean_mask.
    px_i, py_i = int(round(px0)), int(round(py0))
    search_gold[
        max(0, py_i - 145) : min(h, py_i + 45),
        max(0, px_i - 48) : min(w, px_i + 48),
    ] = False
    rb_diff = r - b
    gb_diff = g - b
    gold_px = (
        search_gold
        & (hh >= 24.0)
        & (hh <= 60.0)
        & (ss >= 34.0)
        & (vv >= np.maximum(bg_v + 24.0 * s_gold, 115.0))
        & (rb_diff >= 4.0 * s_gold)
        & (gb_diff >= 18.0 * s_gold)
    ).astype(np.uint8) * 255

    gold_blobs: list[tuple[float, float, int, float, tuple[int, int, int, int]]] = []
    if int(np.count_nonzero(gold_px)) >= 12:
        gold_grouped = cv2.dilate(
            gold_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        g_num, g_labels, g_stats, _ = cv2.connectedComponentsWithStats(gold_grouped)
        for lbl in range(1, g_num):
            x, y, bw, bh, _ = g_stats[lbl]
            if max(bw, bh) > 210:
                continue
            sub_lbl = g_labels[y : y + bh, x : x + bw] == lbl
            sub_raw = (gold_px[y : y + bh, x : x + bw] > 0) & sub_lbl
            raw_px = int(np.sum(sub_raw))
            if raw_px < 12 or raw_px > 4500:
                continue
            ys, xs = np.nonzero(sub_raw)
            cx = x + float(np.mean(xs))
            cy = y + float(np.mean(ys))
            med_s = float(np.median(ss[y + ys, x + xs]))
            p90_s = float(np.percentile(ss[y + ys, x + xs], 90))
            if med_s < 42.0 or med_s > 98.0 or p90_s < 56.0:
                continue
            peak_gold = float(np.percentile(rb_diff[y + ys, x + xs], 90))
            peak_gb = float(np.percentile(gb_diff[y + ys, x + xs], 90))
            if peak_gold < 6.0 * s_gold or peak_gb < 40.0 * s_gold or peak_gb < peak_gold - 6.0:
                continue
            pad_r = max(30, int(max(bw, bh) * 0.58) + 14)
            rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
            rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
            if float(np.mean(ocean[rys, rxs] > 0)) < 0.65:
                continue
            # Ensure the surrounding ring is genuinely cool blue/cyan water, not warm sunset shore/sand.
            if float(np.median(rb_diff[rys, rxs])) > -18.0:
                continue

            # Defer merging until every body branch (primary / day / dusk / night-rim) has run,
            # so a rim around a dusk- or night-detected body still marks that fish as gold.
            gold_blobs.append((cx, cy, raw_px, peak_gold, (int(x), int(y), int(bw), int(bh))))

    # Secondary branch C: dusk/sunset cool-chroma & plum-contrast fish silhouettes in warm-reflected water.
    # Under dusk/sunset lighting, red/magenta sky reflection mutes the ocean surface
    # (ocean R/B >= 0.48, S ~ 30..95), while underwater fish silhouettes suppress sky glare
    # and stand out as noticeably more saturated, cooler steel-blue islands (`S - bg_S`,
    # `(B - R) - bg_(B - R)`) or darkened cool-contrast shapes against crimson-plum water.
    if ocean_r_med >= 0.48 and int(np.count_nonzero(ocean_px)) >= 15000:
        br = b - r
        w_dusk = (ocean_px & (vv >= 30.0) & (vv <= 125.0)).astype(np.float32)
        if tracker is not None and int(np.count_nonzero(w_dusk)) < 2000:
            w_dusk = ocean_px.astype(np.float32)
        bg_s_d = _masked_local_mean(ss, w_dusk, sigma=30.0)
        bg_br_d = _masked_local_mean(br, w_dusk, sigma=30.0)
        s_boost = ss - bg_s_d
        br_boost = br - bg_br_d
        dusk_v_cap = 105.0 if tracker is None else max(105.0, min(160.0, ocean_v_med + 12.0))

        search_dusk = (dist_from_shore >= 10.0) & (hud == 0)
        search_dusk[:95, :] = False
        if max_y < h:
            search_dusk[max_y:, :] = False
        dusk_cool_px = (
            search_dusk
            & (hh >= 97.0)
            & (hh <= 118.0)
            & (ss >= 58.0)
            & (vv >= 40.0)
            & (vv <= dusk_v_cap)
            & (s_boost >= 16.0 * s_dusk)
            & (br_boost >= 7.0 * s_dusk)
            & ((b - g) >= 11.0)
        )
        dusk_dark_px = (
            search_dusk
            & (ocean_r_med >= 0.68)
            & (v_drop >= 10.0 * s_dusk)
            & ((br_boost >= 10.0 * s_dusk) | (v_drop >= 16.0 * s_dusk))
            & (vv >= 30.0)
            & (vv <= 95.0)
            & ((r - b) <= 18.0)
        )
        dusk_px = (dusk_cool_px | dusk_dark_px).astype(np.uint8) * 255
        dusk_px = cv2.morphologyEx(
            dusk_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(dusk_px)) >= 75:
            dusk_grouped = cv2.dilate(
                dusk_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            )
            dk_num, dk_labels, dk_stats, _ = cv2.connectedComponentsWithStats(dusk_grouped)
            for lbl in range(1, dk_num):
                x, y, bw, bh, _ = dk_stats[lbl]
                if max(bw, bh) > 200:
                    continue
                sub_raw = (dusk_px[y : y + bh, x : x + bw] > 0) & (
                    dk_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 75 or raw_px > 4500:
                    continue
                ys, xs = np.nonzero(sub_raw)
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                peak_s = float(np.percentile(s_boost[y + ys, x + xs], 90))
                peak_br = float(np.percentile(br_boost[y + ys, x + xs], 90))
                peak_dv = float(np.percentile(v_drop[y + ys, x + xs], 90))
                if not (
                    (peak_s >= 24.0 * s_dusk and peak_br >= 10.0 * s_dusk)
                    or (ocean_r_med >= 0.90 and peak_br >= 14.0 * s_dusk and peak_dv >= 12.0 * s_dusk)
                    or (ocean_r_med >= 0.68 and peak_dv >= 18.0 * s_dusk)
                ):
                    continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.70:
                    continue
                body_s = float(np.median(ss[y + ys, x + xs]))
                body_br = float(np.median(br[y + ys, x + xs]))
                body_v = float(np.median(vv[y + ys, x + xs]))
                ring_s_p75 = float(np.percentile(ss[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_br_p75 = float(np.percentile(br[rys[oc_ring_mask], rxs[oc_ring_mask]], 75))
                ring_v_p25 = float(np.percentile(vv[rys[oc_ring_mask], rxs[oc_ring_mask]], 25))
                ok_cool = (body_s - ring_s_p75) >= 14.0 * s_dusk and (body_br - ring_br_p75) >= 6.0 * s_dusk
                ok_plum = (
                    ocean_r_med >= 0.90
                    and (body_br - ring_br_p75) >= 10.0 * s_dusk
                    and (ring_v_p25 - body_v) >= 8.0 * s_dusk
                )
                ok_slate_dark = ocean_r_med >= 0.68 and (
                    ((ring_v_p25 - body_v) >= 15.0 * s_dusk and (body_br - ring_br_p75) >= 2.0)
                    or (ring_v_p25 - body_v) >= 20.0 * s_dusk
                )
                if not (ok_cool or ok_plum or ok_slate_dark):
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=max(peak_s, peak_br),
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="dusk_chroma",
                    )
                )

    # Secondary branch D: dark blue-hour / night bright-rim fish & fish schools.
    # In deep dark night or blue-hour ocean (ocean_v_med <= 88, ocean R/B < 0.72), underwater
    # fish lose dark-shadow contrast and instead appear via a crisp pale-cyan/blue Fresnel rim
    # (+6..+42 V above local dark water). Underwater Fresnel rims stay neutral or slightly
    # cyan-shifted (`H - bg_H <= +1.0`) with sharp silhouette gradients (`Sobel grad p90 >= 26`),
    # cleanly separating real fish from purple-indigo moonlight surf foam (`H - bg_H >= +1.8`)
    # and smooth rolling wave swells (`grad p90 < 22`).
    if ocean_v_med <= 88.0 and ocean_r_med < 0.72 and int(np.count_nonzero(ocean_px)) >= 15000:
        if int(np.count_nonzero(w_f)) < int(np.count_nonzero(ocean_px)) // 2:
            w_rim = ocean_px.astype(np.float32)
            bg_v_rim, bg_b_rim, bg_h_rim = _masked_local_means((vv, b, hh), w_rim, sigma=30.0)
        else:
            bg_v_rim = bg_v
            bg_b_rim = _masked_local_mean(b, w_f, sigma=30.0)
            bg_h_rim = bg_h
        v_boost = vv - bg_v_rim
        b_boost = b - bg_b_rim
        h_shift_rim = hh - bg_h_rim
        gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
        v_grad = np.hypot(gx, gy)
        rim_r_cap = max(0.48, ocean_r_med + 0.08)
        search_rim = (dist_from_shore >= 20.0) & (dist_from_sand >= 46.0) & (hud == 0)
        search_rim[:95, :] = False
        if max_y < h:
            search_rim[max_y:, :] = False
        rim_px = (
            search_rim
            & (v_boost >= 6.0 * s_rim)
            & (b_boost >= 6.0 * s_rim)
            & (v_boost <= 42.0)
            & (vv <= 124.0)
            & (h_shift_rim <= 1.2)
            & (h_shift_rim >= -4.5)
            & (hh >= 95.0)
            & (hh <= 112.0)
            & (ss >= 95.0)
            & (ss <= 215.0)
            & ((b - g) >= 8.0)
            & (r_ratio <= rim_r_cap)
        ).astype(np.uint8) * 255
        rim_px = cv2.morphologyEx(
            rim_px, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if int(np.count_nonzero(rim_px)) >= 45:
            rim_grouped = cv2.dilate(
                rim_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            )
            rm_num, rm_labels, rm_stats, _ = cv2.connectedComponentsWithStats(rim_grouped)
            for lbl in range(1, rm_num):
                x, y, bw, bh, _ = rm_stats[lbl]
                if max(bw, bh) > 190:
                    continue
                sub_raw = (rim_px[y : y + bh, x : x + bw] > 0) & (
                    rm_labels[y : y + bh, x : x + bw] == lbl
                )
                raw_px = int(np.sum(sub_raw))
                if raw_px < 45 or raw_px > 3800:
                    continue
                ys, xs = np.nonzero(sub_raw)
                span_x = float(xs.max() - xs.min() + 1)
                span_y = float(ys.max() - ys.min() + 1)
                aspect = max(span_x, span_y) / max(min(span_x, span_y), 1.0)
                if aspect > 4.0:
                    continue
                cx = x + float(np.mean(xs))
                cy = y + float(np.mean(ys))
                if cx < 40.0 or cx > w - 40.0:
                    continue
                peak_dv = float(np.percentile(v_boost[y + ys, x + xs], 90))
                peak_db = float(np.percentile(b_boost[y + ys, x + xs], 90))
                if peak_dv < 10.0 * s_rim or peak_db < 10.0 * s_rim:
                    continue
                # Keep gradient floor strictly above smooth wave swells (< 22) even when loosened;
                # sparse thin wave-ripple streaks (< 6% fill inside the dilated box) also lack the
                # crisp Fresnel silhouette edge (>= 56) of a thin-rim underwater fish.
                grad_p90 = float(np.percentile(v_grad[y + ys, x + xs], 90))
                if grad_p90 < 26.0 * max(0.86, s_rim):
                    continue
                if (raw_px / max(float(bw * bh), 1.0)) < 0.06 and grad_p90 < 56.0:
                    continue
                # Underwater fish Fresnel rims shift cyan/neutral (H - bg_H <= +0.05), whereas
                # moonlight-lit surface wave lace & swells reflect indigo sky (H - bg_H >= +0.07).
                if float(np.median(h_shift_rim[y + ys, x + xs])) > 0.05:
                    continue
                if float(np.median(ss[y + ys, x + xs])) < 105.0:
                    continue
                # Reject smooth diffuse swells on brighter moonlit night water (ocean_v_med >= 70)
                # that lack the crisp high-pass rim contrast of an underwater fish silhouette.
                if ocean_v_med >= 70.0:
                    sub_vg_box = v_grad[y : y + bh, x : x + bw]
                    if float(np.percentile(sub_vg_box, 95)) < 35.0 * s_rim:
                        continue
                    py0_b, py1_b = max(0, y - 8), min(h, y + bh + 8)
                    px0_b, px1_b = max(0, x - 8), min(w, x + bw + 8)
                    v_blur = cv2.GaussianBlur(vv[py0_b:py1_b, px0_b:px1_b], (0, 0), 3.0)
                    v_hp = vv[y : y + bh, x : x + bw] - v_blur[y - py0_b : y - py0_b + bh, x - px0_b : x - px0_b + bw]
                    if float(np.percentile(v_hp, 98)) < 7.0 * s_rim:
                        continue
                pad_r = max(28, int(max(bw, bh) * 0.55) + 14)
                rxs = np.clip(np.round(cx + pad_r * ring_cos).astype(int), 0, w - 1)
                rys = np.clip(np.round(cy + pad_r * ring_sin).astype(int), 0, h - 1)
                oc_ring_mask = ocean[rys, rxs] > 0
                if float(np.mean(oc_ring_mask)) < 0.80:
                    continue
                ring_v = vv[rys[oc_ring_mask], rxs[oc_ring_mask]]
                ring_v_p75 = float(np.percentile(ring_v, 75))
                body_v_p90 = float(np.percentile(vv[y + ys, x + xs], 90))
                body_v_p50 = float(np.percentile(vv[y + ys, x + xs], 50))
                if ring_v_p75 > ocean_v_med + 16.0:
                    continue
                if (body_v_p90 - ring_v_p75) < 8.5 * s_rim or (body_v_p50 - float(np.median(ring_v))) < 4.5 * s_rim:
                    continue
                if any(float(np.hypot(existing.cx - cx, existing.cy - cy)) <= 45.0 for existing in candidates):
                    continue
                dist = float(np.hypot(cx - px0, cy - py0))
                candidates.append(
                    FishShadow(
                        cx=cx,
                        cy=cy,
                        area_px=raw_px,
                        peak_contrast=peak_dv,
                        box=(int(x), int(y), int(bw), int(bh)),
                        dist_to_player=dist,
                        source="night_rim",
                    )
                )

    # Attach gold rims to the fish body they outline (rim centroid within 55 px of the body
    # centroid). Rims too faint to stand alone (< 40 px) still upgrade a matching body.
    for g_cx, g_cy, g_px, g_peak, g_box in gold_blobs:
        merged = False
        for idx, existing in enumerate(candidates):
            if float(np.hypot(existing.cx - g_cx, existing.cy - g_cy)) > 55.0:
                continue
            ex0, ey0, ebw, ebh = existing.box
            gx0, gy0, gbw, gbh = g_box
            nx0 = min(ex0, gx0)
            ny0 = min(ey0, gy0)
            nx1 = max(ex0 + ebw, gx0 + gbw)
            ny1 = max(ey0 + ebh, gy0 + gbh)
            candidates[idx] = FishShadow(
                cx=existing.cx,
                cy=existing.cy,
                area_px=existing.area_px + g_px,
                peak_contrast=max(existing.peak_contrast, g_peak),
                box=(nx0, ny0, nx1 - nx0, ny1 - ny0),
                dist_to_player=existing.dist_to_player,
                is_gold=True,
                source=existing.source,
            )
            merged = True
            break
        if merged or g_px < 40:
            continue
        candidates.append(
            FishShadow(
                cx=g_cx,
                cy=g_cy,
                area_px=g_px,
                peak_contrast=g_peak,
                box=g_box,
                dist_to_player=float(np.hypot(g_cx - px0, g_cy - py0)),
                is_gold=True,
                source="gold",
            )
        )

    # Prefer closer, well-positioned targets within castable range.
    candidates.sort(key=lambda c: c.dist_to_player - min(c.area_px, 1800) * 0.04)
    return candidates


# Stall check: the shore counts as static only when the frame change is small in absolute
# terms AND small next to what this same shore texture shows for a known small shift.
WALK_MOTION_REF_SHIFT_PX = 8
WALK_MOTION_REF_FLOOR = 0.6
WALK_MOTION_STALL_RATIO = 0.45


def coastal_walk_motion(
    prev: np.ndarray | None,
    curr: np.ndarray,
    *,
    ocean_side: str | None = None,
    ocean_mask: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """Measure static-shore scrolling between two patrol frames.

    Returns `(motion, rel_motion)`:
    - `motion`: mean absolute change over dry/solid shore pixels (the historic measure). It
      scales with how textured the shore is, not with how far it moved, so on smooth sand it
      stays low even while walking at full speed.
    - `rel_motion`: `motion` divided by the change an 8 px vertical shift of the current frame
      produces on the same pixels. Walking at patrol speed (14..22 px per 0.4 s) gives about
      1.0 or more whatever the texture; a static shore gives about 0. `None` when the shore
      is too smooth to tell either way (uniform sand), which is not evidence of a stall.

    Samples only the inland/shore half opposite `ocean_side`, keeps dry/solid scenery
    (`S <= 105`: sand, piers, boulders, grass) so shimmering water and breaking surf never
    mask a genuine stall, and ignores static HUD pixels (unchanged on screen while walking).
    Falls back to Hann-windowed phase correlation on pure underwater shoals.
    """
    if prev is None or prev.shape != curr.shape:
        return (99.0, None)

    if ocean_side == "left":
        ys, xs = slice(130, 580), slice(700, 1180)
    elif ocean_side == "right":
        ys, xs = slice(130, 580), slice(100, 580)
    else:
        ys, xs = slice(130, 580), slice(180, 1100)
    p_roi = prev[ys, xs]
    c_roi = curr[ys, xs]

    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    # Widened V range covers dark midnight boulders/piers through bright sunlit dry sand
    # while still rejecting all blue/green water and breaking surf foam.
    solid = (hsv[:, :, 1] <= 105) & (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 238)
    if ocean_side is None:
        solid[200:380, 380:540] = False
    hud = build_hud_mask(curr.shape[0], curr.shape[1])[ys, xs] > 0

    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    region = solid & ~hud
    if int(np.count_nonzero(region)) < 3000:
        # Pure underwater coral flat fallback: coherent translation via phase correlation.
        pg = cv2.cvtColor(p_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cg = cv2.cvtColor(c_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hann = cv2.createHanningWindow((pg.shape[1], pg.shape[0]), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(pg, cg, hann)
        if resp >= 0.22 and float(math.hypot(sx, sy)) <= 2.5:
            return (0.0, 0.0)
        ocean = segment_open_ocean(curr) if ocean_mask is None else ocean_mask
        region = (ocean[ys, xs] == 0) & ~hud
        if int(np.count_nonzero(region)) < 3000:
            region = ~hud
    motion = float(np.mean(diff[region]))

    k = WALK_MOTION_REF_SHIFT_PX
    ref_mask = region[k:] & region[:-k]
    if int(np.count_nonzero(ref_mask)) < 1500:
        return (motion, None)
    shifted = cv2.absdiff(c_roi[k:], c_roi[:-k]).mean(axis=2)
    ref = float(np.mean(shifted[ref_mask]))
    if ref < WALK_MOTION_REF_FLOOR:
        return (motion, None)
    return (motion, motion / ref)


def coastal_scene_motion(
    prev: np.ndarray | None,
    curr: np.ndarray,
    *,
    ocean_side: str | None = None,
    ocean_mask: np.ndarray | None = None,
) -> float:
    """Absolute static-shore change between frames (see `coastal_walk_motion`)."""
    return coastal_walk_motion(prev, curr, ocean_side=ocean_side, ocean_mask=ocean_mask)[0]


def extract_shore_features(
    frame: np.ndarray,
    *,
    ocean_mask: np.ndarray | None = None,
) -> ShoreFeatures:
    """Extract ORB landmarks from static shore scenery (masking HUD, ocean, and player/shadow)."""
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ocean = segment_open_ocean(frame) if ocean_mask is None else ocean_mask
    ocean_s = cv2.resize(ocean, (640, 360), interpolation=cv2.INTER_NEAREST)
    hud_s = cv2.resize(
        build_hud_mask(frame.shape[0], frame.shape[1]),
        (640, 360),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = np.full((360, 640), 255, dtype=np.uint8)
    mask[ocean_s > 0] = 0
    mask[hud_s > 0] = 0
    # Generous exclusion margins for top/bottom HUD, left quest memo, right Tab icon, and player+shadow.
    mask[:65, :] = 0
    mask[300:, :] = 0
    mask[:165, :185] = 0
    mask[235:, 555:] = 0
    cv2.circle(mask, (320, 205), 75, 0, -1)
    kps, desc = _SHORE_ORB.detectAndCompute(gray, mask)
    return ShoreFeatures(keypoints=tuple(kps or ()), descriptors=desc)


def match_shore_progress(
    old: ShoreFeatures,
    curr: ShoreFeatures,
) -> tuple[bool, int, float, float, float]:
    """Estimate rigid 2D shore displacement at player feet between an older keyframe and `curr`.

    Uses ORB + RANSAC 4-DOF similarity (`estimateAffinePartial2D`), making it invariant to
    camera yaw rotation and wide lateral sliding (`+-450 px`) along diagonal boulders/cliffs
    while accurately measuring true forward walking progress (`dy_1280 > 0`) on textured shores.

    Returns `(matched, inliers, dy_1280, dx_1280, angle_deg)`.
    """
    if (
        old.descriptors is None
        or curr.descriptors is None
        or len(old.keypoints) < 12
        or len(curr.keypoints) < 12
    ):
        return (False, 0, 0.0, 0.0, 0.0)
    raw_matches = _SHORE_BF.knnMatch(old.descriptors, curr.descriptors, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 10:
        return (False, 0, 0.0, 0.0, 0.0)
    pts1 = np.float32([old.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([curr.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=500,
    )
    if M is None or inliers is None:
        return (False, 0, 0.0, 0.0, 0.0)
    n_in = int(np.sum(inliers))
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if n_in < 14 or not (0.85 <= scale <= 1.18):
        return (False, n_in, 0.0, 0.0, angle_deg)
    # Measure ground displacement directly under the player's feet (640, 420) -> (320, 210) in 640x360.
    px2 = float(M[0, 0] * 320.0 + M[0, 1] * 210.0 + M[0, 2])
    py2 = float(M[1, 0] * 320.0 + M[1, 1] * 210.0 + M[1, 2])
    dx_1280 = (px2 - 320.0) * 2.0
    dy_1280 = (py2 - 210.0) * 2.0
    return (True, n_in, dy_1280, dx_1280, angle_deg)


def sky_visible_ratio(frame: np.ndarray) -> float:
    """Return sky pixel fraction in the top band (should be ~0 in full top-down view)."""
    hsv = cv2.cvtColor(frame[60:220, 140:1140], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    # Exclude deep ocean (S >= 210) so looking at distant ocean isn't mistaken for sky.
    sky = sky & (hsv[:, :, 1] < 210)
    return float(np.mean(sky))


class CoastalVision:
    """Stateful template-backed detector for coastal cast reticles and coastline cues."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "fishing"):
        self._image_root = image_root
        self._bobber_templates: list[tuple[str, float, np.ndarray]] = []
        self._bobber_templates_half: list[tuple[str, float, np.ndarray]] = []
        self._last_bobber_scale: float | None = None
        self._load_templates()

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.ndim != 2:
            return None
        return np.ascontiguousarray(raw)

    def _load_templates(self) -> None:
        for name, filename in (
            ("miss", "cast_bobber_miss.png"),
            ("hit", "cast_bobber_hit.png"),
        ):
            base = self._load_gray(filename)
            if base is None:
                continue
            th, tw = base.shape[:2]
            for scale in _BOBBER_SCALES:
                sw = max(8, int(round(tw * scale)))
                sh = max(8, int(round(th * scale)))
                if abs(scale - 1.0) < 1e-6:
                    scaled = base
                else:
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                    scaled = cv2.resize(base, (sw, sh), interpolation=interp)
                scaled_c = np.ascontiguousarray(scaled)
                self._bobber_templates.append((name, scale, scaled_c))
                hw = max(5, int(round(sw * 0.5)))
                hh = max(5, int(round(sh * 0.5)))
                half = cv2.resize(scaled_c, (hw, hh), interpolation=cv2.INTER_AREA)
                self._bobber_templates_half.append((name, scale, np.ascontiguousarray(half)))

    @property
    def reticle_ready(self) -> bool:
        return bool(self._bobber_templates)

    def _match_bobber_in_crop(
        self,
        hp_crop: np.ndarray,
        ox: int,
        oy: int,
        best: tuple[float, float, int, int] | None = None,
        *,
        fast_scale: float | None = None,
    ) -> tuple[float, float, int, int] | None:
        ch, cw = hp_crop.shape[:2]
        templates = self._bobber_templates
        if fast_scale is not None:
            # Try templates near the last matched scale first and early-exit on a crisp match.
            near = [t for t in templates if abs(t[1] - fast_scale) <= 0.14]
            rest = [t for t in templates if abs(t[1] - fast_scale) > 0.14]
            for _, scale, tpl in near:
                th, tw = tpl.shape[:2]
                if ch < th or cw < tw:
                    continue
                res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                score = float(mv)
                if best is None or score > best[0]:
                    best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
            if best is not None and best[0] >= max(_BOBBER_MATCH_THRESHOLD + 0.12, 0.72):
                return best
            templates = rest
        for _, scale, tpl in templates:
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            res = cv2.matchTemplate(hp_crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            score = float(mv)
            if best is None or score > best[0]:
                best = (score, scale, ox + int(ml[0]) + tw // 2, oy + int(ml[1]) + th // 2)
        return best

    def _classify_bobber_ring(
        self,
        hsv_roi: np.ndarray,
        ox: int,
        oy: int,
        score: float,
        scale: float,
        cx: int,
        cy: int,
    ) -> CastReticle | None:
        rh, rw = hsv_roi.shape[:2]
        lx = cx - ox
        ly = cy - oy
        ry_center_l = ly + int(round(8.0 * scale))
        v = hsv_roi[:, :, 2].astype(np.float32)
        s = hsv_roi[:, :, 1].astype(np.float32)
        ring_map = np.clip(v - 0.35 * s, 0.0, 255.0)
        best_ring: dict[str, float | int] | None = None
        rx_lo = max(36, int(round(48.0 * scale)))
        rx_hi = min(92, int(round(72.0 * scale)))
        dr_vec = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)[:, None]
        cos_row = _ELLIPSE_COS[None, :]
        sin_row = _ELLIPSE_SIN[None, :]
        for rx in range(rx_lo, rx_hi, 2):
            x2 = np.clip(np.round(lx + (rx + dr_vec) * cos_row).astype(np.intp), 0, rw - 1)
            xi = np.clip(np.round(lx + rx * 0.72 * _ELLIPSE_COS).astype(np.intp), 0, rw - 1)
            for aspect in (0.48, 0.56, 0.64, 0.72, 0.80):
                ry = rx * aspect
                y2 = np.clip(
                    np.round(ry_center_l + (ry + dr_vec * aspect) * sin_row).astype(np.intp),
                    0,
                    rh - 1,
                )
                vals = ring_map[y2, x2].max(axis=0)
                yi = np.clip(np.round(ry_center_l + ry * 0.72 * _ELLIPSE_SIN).astype(np.intp), 0, rh - 1)
                contrast = vals - ring_map[yi, xi]
                mean_c = float(np.mean(contrast))
                if best_ring is None or mean_c > best_ring["mean_c"]:
                    # Keep vals >= 145.0 without 1-sample gap bridging: a real dashed miss ring
                    # sits over a faint translucent circular glow halo (~110..138) between dashes,
                    # so lowering vals below 145 turns dashed rings into false cov=1.00 solid hits.
                    on = (contrast >= 32.0) & (vals >= 145.0)
                    cov72 = float(np.mean(on))
                    tr = int(np.sum(on != np.roll(on, 1)))
                    best_ring = {
                        "mean_c": mean_c,
                        "cov72": cov72,
                        "tr": tr,
                        "p50": float(np.percentile(contrast, 50)),
                    }
        if best_ring is not None and best_ring["cov72"] >= 0.30 and best_ring["mean_c"] >= 22.0:
            p_v = v[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            p_s = s[max(0, ly - 12) : min(rh, ly + 13), max(0, lx - 12) : min(rw, lx + 13)]
            ib = int(np.sum((p_v >= 200.0) & (p_s <= 130.0)))
            tr = int(best_ring["tr"])
            cov = float(best_ring["cov72"])
            p50 = float(best_ring["p50"])
            is_hit = (cov >= 0.82 and tr <= 10) or (tr <= 10 and ib >= 170 and p50 >= 65.0)
            self._last_bobber_scale = scale
            return CastReticle(
                state="hit" if is_hit else "miss",
                cx=cx,
                cy=cy + int(round(8.0 * scale)),
                score=score,
                coverage=cov,
                transitions=tr,
                inner_bright=ib,
            )
        return None

    def detect_cast_reticle(
        self,
        bgr: np.ndarray,
        *,
        hint_xy: tuple[int, int] | None = None,
    ) -> CastReticle | None:
        """Locate the held-LMB fishing cast reticle and classify `"hit"`, `"miss"`, or `"red"`."""
        h, w = bgr.shape[:2]
        hud = build_hud_mask(h, w)

        # Fast path A: when previous reticle position is known, only run HSV + highpass +
        # scale-prioritized template match inside a local 360x280 crop (~5 ms vs ~225 ms!).
        if self._bobber_templates and hint_xy is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            x0 = max(0, hx - 180)
            y0 = max(0, hy - 140)
            x1 = min(w, hx + 180)
            y1 = min(h, hy + 140)
            if (x1 - x0) >= 80 and (y1 - y0) >= 80:
                sub_bgr = bgr[y0:y1, x0:x1]
                sub_hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
                sub_hp = whiteness_highpass(sub_bgr, hsv=sub_hsv)
                sub_hp[hud[y0:y1, x0:x1] > 0] = 0
                local_best = self._match_bobber_in_crop(
                    sub_hp, x0, y0, fast_scale=self._last_bobber_scale
                )
                if local_best is not None and local_best[0] >= _BOBBER_MATCH_THRESHOLD:
                    score, scale, cx, cy = local_best
                    # Expand ring check ROI slightly if matched near local crop edge.
                    if (cx - x0) >= 95 and (x1 - cx) >= 95 and (cy - y0) >= 95 and (y1 - cy) >= 95:
                        hit_ret = self._classify_bobber_ring(sub_hsv, x0, y0, score, scale, cx, cy)
                    else:
                        rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                        rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                        ring_hsv = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                        hit_ret = self._classify_bobber_ring(ring_hsv, rx0, ry0, score, scale, cx, cy)
                    if hit_ret is not None:
                        return hit_ret

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 1. Full-frame 0.5x coarse-to-fine bobber match + elliptical ring continuity check.
        if self._bobber_templates:
            hp = whiteness_highpass(bgr, hsv=hsv)
            hp[hud > 0] = 0
            best: tuple[float, float, int, int] | None = None
            if self._bobber_templates_half and h >= 120 and w >= 120:
                hp_half = cv2.resize(hp, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                hh_img, hw_img = hp_half.shape[:2]
                peaks: list[tuple[float, int, int]] = []
                coarse_floor = _BOBBER_MATCH_THRESHOLD - 0.16
                # Every other scale across miss/hit (6 coarse matches instead of 12) covers
                # the full 0.78..1.38 scale range, then full-res refines with all 12 templates.
                for idx_t, (_, _, tpl_h) in enumerate(self._bobber_templates_half):
                    if len(self._bobber_templates_half) >= 12 and (idx_t % 2 == 1):
                        continue
                    th, tw = tpl_h.shape[:2]
                    if hh_img < th or hw_img < tw:
                        continue
                    res_h = cv2.matchTemplate(hp_half, tpl_h, cv2.TM_CCOEFF_NORMED)
                    _, mv, _, ml = cv2.minMaxLoc(res_h)
                    if float(mv) >= coarse_floor:
                        peaks.append((float(mv), (int(ml[0]) + tw // 2) * 2, (int(ml[1]) + th // 2) * 2))
                peaks.sort(key=lambda item: item[0], reverse=True)
                chosen: list[tuple[int, int]] = []
                for _, px, py in peaks:
                    if all(abs(px - ox) > 28 or abs(py - oy) > 28 for ox, oy in chosen):
                        chosen.append((px, py))
                        if len(chosen) >= 4:
                            break
                for px, py in chosen:
                    x0 = max(0, px - 52)
                    y0 = max(0, py - 52)
                    x1 = min(w, px + 52)
                    y1 = min(h, py + 52)
                    best = self._match_bobber_in_crop(hp[y0:y1, x0:x1], x0, y0, best)
            else:
                best = self._match_bobber_in_crop(hp, 0, 0)

            if best is not None and best[0] >= _BOBBER_MATCH_THRESHOLD:
                score, scale, cx, cy = best
                rx0, ry0 = max(0, cx - 105), max(0, cy - 105)
                rx1, ry1 = min(w, cx + 105), min(h, cy + 105)
                hit_ret = self._classify_bobber_ring(hsv[ry0:ry1, rx0:rx1], rx0, ry0, score, scale, cx, cy)
                if hit_ret is not None:
                    return hit_ret

        # 2. Hollow red invalid cast indicator on dry land (rejects solid red lanterns/props).
        red = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 150)
        ).astype(np.uint8) * 255
        red[hud > 0] = 0
        if int(cv2.countNonZero(red)) < 180:
            return None
        dil_r = cv2.dilate(red, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        num_r, _, stats_r, _ = cv2.connectedComponentsWithStats(dil_r)
        for lbl in range(1, num_r):
            x, y, bw, bh, _ = stats_r[lbl]
            if not (42 <= bw <= 130 and 32 <= bh <= 115):
                continue
            aspect = bw / max(1, bh)
            if not (0.85 <= aspect <= 1.55):
                continue
            sub = red[y : y + bh, x : x + bw]
            px = int(cv2.countNonZero(sub))
            fill_ratio = px / float(bw * bh)
            if not (180 <= px <= 2200 and 0.08 <= fill_ratio <= 0.42):
                continue
            rcx = x + bw / 2.0
            rcy = y + bh / 2.0
            rx_e = bw * 0.40
            ry_e = bh * 0.40
            ring_hits = 0
            mid_hits = 0
            for c_th, s_th in zip(_RED_COS, _RED_SIN):
                px1 = int(round(rcx + rx_e * float(c_th)))
                py1 = int(round(rcy + ry_e * float(s_th)))
                if 0 <= px1 < w and 0 <= py1 < h and np.any(red[max(0, py1 - 2) : py1 + 3, max(0, px1 - 2) : px1 + 3] > 0):
                    ring_hits += 1
                px2 = int(round(rcx + rx_e * 0.52 * float(c_th)))
                py2 = int(round(rcy + ry_e * 0.52 * float(s_th)))
                if 0 <= px2 < w and 0 <= py2 < h and red[py2, px2] > 0:
                    mid_hits += 1
            if ring_hits >= 16 and mid_hits <= 6:
                return CastReticle(
                    state="red",
                    cx=int(round(rcx)),
                    cy=int(round(rcy)),
                    score=fill_ratio,
                    coverage=ring_hits / 36.0,
                    transitions=mid_hits,
                    inner_bright=px,
                )
        return None


def aim_and_cast_reticle(
    runtime,
    adapter,
    coastal: CoastalVision,
    fishing_vision,
    *,
    mode: str = "stationary",
    initial_target: FishShadow | None = None,
    ocean_side: str | None = None,
    fallback_hold_s: float = 0.35,
    timeout_s: float = 4.5,
    target_quality: str = "all",
    fish_detector=None,
    cancel_direction: str | None = None,
    tracker: CoastalAdaptiveTracker | None = None,
    abort_check=None,
) -> AimResult:
    """Hold Left Mouse Button and closed-loop steer the cast reticle onto a fish until solid HIT.

    Shared by both fixed-spot fishing (`mode="stationary"`) and coastal patrol fishing
    (`mode="strict"`):
    - While holding LMB, the camera locks in place and mouse deltas move the 2D cast reticle.
    - Tracks live fish velocity `(vx, vy)` on the frozen camera and applies a bounded predictive
      lead (`~0.55s` flight time, capped at `55 px`) so moving fish are intercepted ahead of
      their nose rather than behind their tail.
    - When `hit` (solid glowing ring) triggers on a swimming fish while the reticle is trailing
      behind its movement vector, applies one fast lead nudge before releasing.
    - `mode="strict"`: Servos onto `initial_target` (or live deep-water fish); fast-fails if
      the reticle covers the candidate without turning solid (proving it is not a real fish)
      or hits max cast radius, then drags onto dry land (`red`) before release to cancel cleanly.
    - `mode="stationary"`: Releases immediately if already solid; otherwise servos onto any
      detected fish shadow, and if none is detected (or target wasn't locked), sweeps across
      castable water watching for solid `hit` on every frame. If no fish is in range after the
      sweep, returns off dry land (`red`) onto valid water before releasing as a safe fallback.
    """
    from fishing_vision import CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS, retract_cast_and_wait, set_left_hold
    from navigation.controller import relative_camera
    from task_control import task_time

    strict = mode == "strict"
    quality_policy = normalize_fish_target_quality(target_quality)
    adapter.release()
    adapter.check()

    target_x = initial_target.cx if initial_target is not None else None
    target_y = initial_target.cy if initial_target is not None else None
    target_is_gold = bool(initial_target.is_gold) if initial_target is not None else False
    target_source: str | None = initial_target.source if initial_target is not None else None
    cancel_reason: str | None = None
    rejected_sources: list[str] = []
    fish_vx = 0.0
    fish_vy = 0.0
    vel_samples = 0
    last_fish_at = task_time.monotonic()
    # Verified from live SeizeInput telemetry: ~3.5-4.5 mouse counts per 1280x720 reticle px.
    # Start slightly conservative (3.2) and self-calibrate on observed displacement.
    gain_x = 3.2
    gain_y = 3.2
    prev_ret: CastReticle | None = None
    prev_move: tuple[int, int] | None = None
    last_water_ret: tuple[int, int] | None = None
    drop_xy: tuple[int, int] | None = None
    cached_ocean: np.ndarray | None = None
    best_ring_diag: tuple[float, int, int] = (0.0, 99, 0)
    hit_ring_diag: tuple[float, int, int] | None = None
    last_aim_frame = None
    clamped_streak = 0
    missing_ret_streak = 0
    on_target_miss_steps = 0
    lead_nudges_done = 0
    sweep_step = 0
    sweeping = False
    hit_cast = False
    abort_triggered = False
    last_ret: CastReticle | None = None
    first_live_snap = fish_detector is not None
    last_frame = runtime.capture()

    def _detect_reticle(img: np.ndarray, hint: tuple[int, int] | None = None) -> CastReticle | None:
        if hint is not None:
            try:
                return coastal.detect_cast_reticle(img, hint_xy=hint)
            except TypeError:
                pass
        return coastal.detect_cast_reticle(img)

    set_left_hold(adapter, True, allow_background=False)
    try:
        runtime.sleep(max(0.18, min(0.25, fallback_hold_s)))
        aim_deadline = task_time.monotonic() + timeout_s

        while task_time.monotonic() < aim_deadline and not runtime.stopped:
            adapter.check()
            frame = runtime.capture()
            now_t = task_time.monotonic()
            last_frame = frame
            last_aim_frame = frame

            hint_xy: tuple[int, int] | None = None
            if prev_ret is not None and prev_ret.state in ("hit", "miss"):
                if prev_move is not None:
                    hint_xy = (
                        int(round(prev_ret.cx + prev_move[0] / max(gain_x, 1.0))),
                        int(round(prev_ret.cy + prev_move[1] / max(gain_y, 1.0))),
                    )
                else:
                    hint_xy = (prev_ret.cx, prev_ret.cy)
            ret = _detect_reticle(frame, hint_xy)
            last_ret = ret
            if abort_check is not None:
                abort_reason = abort_check(frame, ret)
                if abort_reason:
                    cancel_reason = str(abort_reason)
                    abort_triggered = True
                    break
            if ret is None:
                missing_ret_streak += 1
                # Only run OCR for zero-stamina toast when reticle failed to appear
                # (keeps the active aiming loop running at ~10-12 FPS instead of ~1.8 FPS).
                if missing_ret_streak == 2:
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                        return AimResult("stamina", frame, None)
                max_missing = 6 if strict else 3
                if missing_ret_streak >= max_missing:
                    cancel_reason = "no_reticle"
                    if strict:
                        runtime.log("按住抛竿后未识别到抛竿落点指示器，取消本次瞄准。", detail=True)
                    else:
                        runtime.log("未识别到抛竿落点指示器，直接按常规抛竿松手。", detail=True)
                    break
                runtime.sleep(0.07)
                continue
            missing_ret_streak = 0

            if ret.state in ("hit", "miss"):
                last_water_ret = (ret.cx, ret.cy)
                drop_xy = (ret.cx, ret.cy)
                if ret.coverage > best_ring_diag[0] or (
                    abs(ret.coverage - best_ring_diag[0]) < 0.02 and ret.transitions < best_ring_diag[1]
                ):
                    best_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)

            # Fast real-time solid-ring lock-on BEFORE running fish shadow detection so a
            # confirmed solid ring releases immediately instead of waiting ~200 ms or drifting
            # off target. In strict gold_only mode, still ignore incidental hits far from our
            # locked gold target.
            hit_allowed = True
            if (
                strict
                and quality_policy == "gold_only"
                and target_x is not None
                and target_y is not None
                and math.hypot(ret.cx - target_x, ret.cy - target_y) > 95.0
            ):
                hit_allowed = False

            if ret.state == "hit" and hit_allowed:
                fish_speed_now = math.hypot(fish_vx, fish_vy)
                should_lead_nudge = False
                # A solid coastal lock is authoritative: release immediately instead of risking
                # losing the solid ring for a predictive nudge.
                if (
                    not strict
                    and lead_nudges_done == 0
                    and vel_samples >= 2
                    and fish_speed_now >= 32.0
                    and target_x is not None
                    and target_y is not None
                ):
                    rel_x = ret.cx - target_x
                    rel_y = ret.cy - target_y
                    along_v = (rel_x * fish_vx + rel_y * fish_vy) / fish_speed_now
                    if along_v < 8.0:
                        should_lead_nudge = True

                if should_lead_nudge and target_x is not None and target_y is not None:
                    lead_nudges_done += 1
                    lead_d = min(32.0, fish_speed_now * 0.45)
                    aim_tx = target_x + (fish_vx / fish_speed_now) * lead_d
                    aim_ty = target_y + (fish_vy / fish_speed_now) * lead_d
                    # Keep the lead nudge strictly inside the solid-ring lock radius (~30 px)
                    # so we never throw a confirmed solid lock out into empty water.
                    ndx = int(max(-110, min(110, round((aim_tx - ret.cx) * gain_x * 0.75))))
                    ndy = int(max(-85, min(85, round((aim_ty - ret.cy) * gain_y * 0.75))))
                    if abs(ndx) >= 16 or abs(ndy) >= 16:
                        prev_ret = ret
                        prev_move = (ndx, ndy)
                        relative_camera(runtime.controller, ndx, ndy)
                        runtime.sleep(0.065)
                        post = runtime.capture()
                        last_frame = post
                        post_hint = (
                            int(round(ret.cx + ndx / max(gain_x, 1.0))),
                            int(round(ret.cy + ndy / max(gain_y, 1.0))),
                        )
                        post_ret = _detect_reticle(post, post_hint)
                        if post_ret is not None and post_ret.state == "hit":
                            drop_xy = (post_ret.cx, post_ret.cy)
                            hit_ring_diag = (post_ret.coverage, post_ret.transitions, post_ret.inner_bright)
                            last_aim_frame = post
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点已带提前量实线命中游动鱼影（v={fish_speed_now:.0f}px/s），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        # If the small lead nudge stepped off the solid ring, immediately step back
                        # onto the confirmed solid lock instead of drifting into empty water.
                        relative_camera(runtime.controller, -ndx, -ndy)
                        runtime.sleep(0.065)
                        back = runtime.capture()
                        last_frame = back
                        back_ret = _detect_reticle(back, (ret.cx, ret.cy))
                        if back_ret is not None and back_ret.state == "hit":
                            drop_xy = (back_ret.cx, back_ret.cy)
                            hit_ring_diag = (back_ret.coverage, back_ret.transitions, back_ret.inner_bright)
                            last_aim_frame = back
                            hit_cast = True
                            runtime.log(
                                f"抛竿落点实线命中鱼影（cov={back_ret.coverage:.2f}, tr={back_ret.transitions}），立即松手抛竿。",
                                detail=True,
                            )
                            break
                        continue

                hit_cast = True
                drop_xy = (ret.cx, ret.cy)
                hit_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)
                runtime.log(
                    f"抛竿落点实线命中鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），立即松手抛竿。",
                    detail=True,
                )
                break

            # Refresh visible open-water fish shadows & estimate 2D swimming velocity on static camera.
            # Cache ocean_mask once on the locked aiming camera (~3x faster loop) and mask out the
            # active cast reticle itself so its glowing ring/halo on dark night water is never
            # self-detected as a moving fish shadow.
            if not sweeping:
                ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
                if fish_detector is not None:
                    raw_det = fish_detector(frame)
                    if ret_exclude is not None and not first_live_snap:
                        all_fishes = [
                            f
                            for f in raw_det
                            if abs(f.cx - ret_exclude[0]) > 72.0 or abs(f.cy - ret_exclude[1]) > 50.0
                        ]
                    else:
                        all_fishes = raw_det
                else:
                    if cached_ocean is None:
                        cached_ocean = (
                            segment_open_ocean(frame, tracker=tracker)
                            if tracker is not None
                            else segment_open_ocean(frame)
                        )
                    if tracker is not None:
                        all_fishes = detect_fish_shadows(
                            frame,
                            ocean_mask=cached_ocean,
                            tracker=tracker,
                            exclude_xy=ret_exclude,
                        )
                    else:
                        all_fishes = detect_fish_shadows(
                            frame,
                            ocean_mask=cached_ocean,
                            exclude_xy=ret_exclude,
                        )
                fishes = select_fish_shadows(all_fishes, quality_policy)
                if fishes:
                    if first_live_snap:
                        # Holding LMB zooms and pans the aiming camera (~1.7x in Bazaar canal),
                        # so re-anchor onto the closest live fish to the reticle on the first aim frame.
                        first_live_snap = False
                        picked = min(
                            fishes,
                            key=lambda f: (0 if f.is_gold else 1, math.hypot(f.cx - ret.cx, f.cy - ret.cy)),
                        )
                        target_x, target_y = picked.cx, picked.cy
                        target_is_gold = picked.is_gold
                        target_source = picked.source
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                    elif target_x is not None and target_y is not None:
                        if quality_policy == "gold_priority" and not target_is_gold and fishes[0].is_gold:
                            target_x, target_y = fishes[0].cx, fishes[0].cy
                            target_is_gold = True
                            target_source = fishes[0].source
                            fish_vx, fish_vy = 0.0, 0.0
                            vel_samples = 0
                            last_fish_at = now_t
                        else:
                            nearest = min(
                                fishes,
                                key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                            )
                            dt_f = now_t - last_fish_at
                            max_jump = max(75.0, min(145.0, 55.0 + 180.0 * max(0.0, dt_f)))
                            if math.hypot(nearest.cx - target_x, nearest.cy - target_y) <= max_jump:
                                if 0.04 <= dt_f <= 0.60:
                                    inst_vx = (nearest.cx - target_x) / dt_f
                                    inst_vy = (nearest.cy - target_y) / dt_f
                                    if math.hypot(inst_vx, inst_vy) <= 220.0:
                                        fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                        fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                        vel_samples += 1
                                target_x, target_y = nearest.cx, nearest.cy
                                target_is_gold = target_is_gold or nearest.is_gold
                                target_source = nearest.source
                                last_fish_at = now_t
                            elif ret.state == "red" or not strict:
                                target_x, target_y = fishes[0].cx, fishes[0].cy
                                target_is_gold = fishes[0].is_gold
                                target_source = fishes[0].source
                                fish_vx, fish_vy = 0.0, 0.0
                                vel_samples = 0
                                last_fish_at = now_t
                    else:
                        target_x, target_y = fishes[0].cx, fishes[0].cy
                        target_is_gold = fishes[0].is_gold
                        target_source = fishes[0].source
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0
                        last_fish_at = now_t
                elif (
                    quality_policy == "gold_only"
                    and target_x is not None
                    and target_y is not None
                    and all_fishes
                ):
                    # Keep tight continuity tracking (<= 75 px) on an already-confirmed gold fish
                    # if its golden rim momentarily flickers out for a single frame, without jumping
                    # to unrelated ordinary fish elsewhere in the ocean.
                    nearest_any = min(
                        all_fishes,
                        key=lambda f: math.hypot(f.cx - target_x, f.cy - target_y),
                    )
                    if math.hypot(nearest_any.cx - target_x, nearest_any.cy - target_y) <= 75.0:
                        dt_f = now_t - last_fish_at
                        if 0.04 <= dt_f <= 0.60:
                            inst_vx = (nearest_any.cx - target_x) / dt_f
                            inst_vy = (nearest_any.cy - target_y) / dt_f
                            if math.hypot(inst_vx, inst_vy) <= 220.0:
                                fish_vx = 0.50 * fish_vx + 0.50 * inst_vx
                                fish_vy = 0.50 * fish_vy + 0.50 * inst_vy
                                vel_samples += 1
                        target_x, target_y = nearest_any.cx, nearest_any.cy
                        last_fish_at = now_t
                elif (not strict) and target_x is None:
                    sweeping = True

                # Decay stale velocity if no fresh fish observation matched recently so the
                # reticle never keeps drifting away into empty water on old momentum.
                if (now_t - last_fish_at) > 0.60:
                    fish_vx *= 0.4
                    fish_vy *= 0.4
                    if math.hypot(fish_vx, fish_vy) < 15.0:
                        fish_vx, fish_vy = 0.0, 0.0
                        vel_samples = 0

            fish_speed = math.hypot(fish_vx, fish_vy)
            lead_x = 0.0
            lead_y = 0.0
            if vel_samples >= 2 and fish_speed >= 26.0 and target_x is not None and target_y is not None:
                # Predict ~0.45s bobber flight time ahead, capped at 42 px so we stay within lock range.
                lead_dist = min(42.0, fish_speed * 0.45)
                lead_x = (fish_vx / fish_speed) * lead_dist
                lead_y = (fish_vy / fish_speed) * lead_dist

            # Self-calibrate mouse-delta -> screen-pixel gain and detect max cast-radius clamping.
            if prev_ret is not None and prev_move is not None:
                sent_dx, sent_dy = prev_move
                drx = ret.cx - prev_ret.cx
                dry = ret.cy - prev_ret.cy
                if abs(sent_dx) >= 40 and abs(drx) >= 6:
                    obs_gx = float(sent_dx) / float(drx)
                    if 0.35 <= obs_gx <= 12.0:
                        gain_x = 0.55 * gain_x + 0.45 * obs_gx
                if abs(sent_dy) >= 40 and abs(dry) >= 6:
                    obs_gy = float(sent_dy) / float(dry)
                    if 0.35 <= obs_gy <= 12.0:
                        gain_y = 0.55 * gain_y + 0.45 * obs_gy

                if math.hypot(sent_dx, sent_dy) >= 90.0 and math.hypot(drx, dry) < 6.0:
                    clamped_streak += 1
                else:
                    clamped_streak = 0

                if strict and clamped_streak >= 3:
                    cancel_reason = "out_of_range"
                    runtime.log("抛竿落点已达最大抛竿半径仍未命中目标鱼影，放弃该目标继续巡逻。", detail=True)
                    break
                if (not strict) and (not sweeping) and clamped_streak >= 3:
                    sweeping = True
                    target_x = None
                    target_y = None
                    target_source = None
                    clamped_streak = 0

            if sweeping:
                if sweep_step >= len(_STATIONARY_SWEEP_DELTAS):
                    break
                if ret.state == "red" and last_water_ret is not None:
                    ex = last_water_ret[0] - ret.cx
                    ey = last_water_ret[1] - ret.cy
                    dx = int(max(-520, min(520, round(ex * gain_x * 0.95))))
                    dy = int(max(-260, min(260, round(ey * gain_y * 0.95))))
                    sweep_step += 1
                else:
                    base_dx, base_dy = _STATIONARY_SWEEP_DELTAS[sweep_step]
                    sweep_step += 1
                    scale = max(0.5, min(1.8, gain_x / 3.5))
                    dx = int(max(-520, min(520, round(base_dx * scale))))
                    dy = int(max(-260, min(260, round(base_dy * scale))))
            else:
                assert target_x is not None and target_y is not None
                aim_x = target_x + lead_x
                aim_y = target_y + lead_y
                ex = aim_x - ret.cx
                ey = aim_y - ret.cy
                dist = math.hypot(target_x - ret.cx, target_y - ret.cy)

                if dist <= 34.0 and ret.state == "miss":
                    # Reticle covers the candidate yet stayed dashed (not solid).
                    # Probe two small offsets for a swimming fish; if still dashed, it's not a real fish.
                    on_target_miss_steps += 1
                    if on_target_miss_steps >= 3:
                        if strict:
                            cancel_reason = "on_target_miss"
                            runtime.log(
                                "抛竿落点已移至目标处但虚线未变实线，判定并非真鱼影，取消抛竿继续巡逻。",
                                detail=True,
                            )
                            break
                        if target_source is not None:
                            rejected_sources.append(target_source)
                        sweeping = True
                        target_x = None
                        target_y = None
                        target_source = None
                        on_target_miss_steps = 0
                        continue
                    off_x, off_y = _MICRO_SWEEP_OFFSETS[(on_target_miss_steps - 1) % len(_MICRO_SWEEP_OFFSETS)]
                    dx = int(max(-280, min(280, round(off_x * gain_x))))
                    dy = int(max(-220, min(220, round(off_y * gain_y))))
                else:
                    scale_boost = 1.05 if ret.state == "red" else 0.85
                    # Keep each on-water step <= ~85 px (smaller than the ~115 px solid-ring lock
                    # diameter) so moving across a fish never skips past a solid ring between frames.
                    max_dx = 520 if ret.state == "red" else 320
                    max_dy = 260 if ret.state == "red" else 210
                    dx = int(max(-max_dx, min(max_dx, round(ex * gain_x * scale_boost))))
                    # Note: relative_camera caps |dy| <= 300; stay safely within +-260.
                    dy = int(max(-max_dy, min(max_dy, round(ey * gain_y * scale_boost))))
                    if dx == 0 and abs(ex) >= 5.0:
                        dx = 24 if ex > 0 else -24
                    if dy == 0 and abs(ey) >= 5.0:
                        dy = 24 if ey > 0 else -24

            prev_ret = ret
            prev_move = (dx, dy)
            relative_camera(runtime.controller, dx, dy)
            runtime.sleep(0.065)

        if runtime.stopped:
            return AimResult("stopped", last_frame, drop_xy)

        cancelled_on_red = False
        if not hit_cast:
            if strict or abort_triggered:
                if cancel_reason is None:
                    runtime.log(
                        f"闭环瞄准超时未触发实线命中（最佳 cov={best_ring_diag[0]:.2f}, tr={best_ring_diag[1]}, ib={best_ring_diag[2]}），取消本次抛竿。",
                        detail=True,
                    )
                if abort_triggered and last_ret is not None and last_ret.state == "red":
                    cancelled_on_red = True
                    cancel_steps: list[tuple[int, int]] = []
                # Drag reticle onto dry land (`red`) before release so unreachable casts cancel cleanly.
                # Pull both shoreward and back toward the player's feet so curved beaches & angled
                # views reach dry land reliably within max cast radius.
                elif cancel_direction == "down":
                    cancel_steps = [(0, 240)] * 5
                else:
                    land_dir = 1 if ocean_side == "left" else -1
                    cancel_steps = [
                        (land_dir * 550, 140),
                        (land_dir * 550, 140),
                        (land_dir * 550, 180),
                        (land_dir * 500, 220),
                        (land_dir * 420, 240),
                        (0, 260),
                    ]
                for cancel_dx, cancel_dy in cancel_steps:
                    if runtime.stopped:
                        return AimResult("stopped", last_frame, drop_xy)
                    relative_camera(runtime.controller, cancel_dx, cancel_dy)
                    runtime.sleep(0.07)
                    chk = runtime.capture()
                    last_frame = chk
                    r_chk = coastal.detect_cast_reticle(chk)
                    if (
                        not abort_triggered
                        and r_chk is not None
                        and r_chk.state == "hit"
                        and quality_policy != "gold_only"
                    ):
                        drop_xy = (r_chk.cx, r_chk.cy)
                        hit_ring_diag = (r_chk.coverage, r_chk.transitions, r_chk.inner_bright)
                        last_aim_frame = chk
                        hit_cast = True
                        runtime.log(
                            f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。",
                            detail=True,
                        )
                        break
                    if r_chk is not None and r_chk.state == "red":
                        cancelled_on_red = True
                        break
            else:
                # Stationary fallback: if sweep ended on dry land (`red`), nudge back onto water before release.
                chk = runtime.capture()
                last_frame = chk
                r_chk = coastal.detect_cast_reticle(chk)
                if r_chk is not None and r_chk.state == "hit":
                    hit_cast = True
                    drop_xy = (r_chk.cx, r_chk.cy)
                elif r_chk is not None and r_chk.state == "red" and last_water_ret is not None:
                    for _ in range(4):
                        if runtime.stopped:
                            return AimResult("stopped", last_frame, drop_xy)
                        ex = last_water_ret[0] - r_chk.cx
                        ey = last_water_ret[1] - r_chk.cy
                        dx = int(max(-520, min(520, round(ex * gain_x))))
                        dy = int(max(-260, min(260, round(ey * gain_y))))
                        relative_camera(runtime.controller, dx, dy)
                        runtime.sleep(0.07)
                        chk = runtime.capture()
                        last_frame = chk
                        r_chk = coastal.detect_cast_reticle(chk)
                        if r_chk is None or r_chk.state in ("hit", "miss"):
                            if r_chk is not None:
                                drop_xy = (r_chk.cx, r_chk.cy)
                                if r_chk.state == "hit":
                                    hit_cast = True
                            break
    finally:
        set_left_hold(adapter, False, allow_background=False)

    if runtime.stopped:
        return AimResult("stopped", last_frame, drop_xy)

    if not hit_cast and (strict or abort_triggered):
        # Wait for cancel settle (short when released on red land; ~1.05s when released over
        # water so any accidental cast bobber finishes flying and can accept a retract click).
        settle_wait = 0.55 if cancelled_on_red else 1.05
        settle_deadline = task_time.monotonic() + settle_wait
        chk = last_frame
        tab_restored = not fishing_vision.tool_tab_ready
        while task_time.monotonic() < settle_deadline and not runtime.stopped:
            runtime.sleep(0.15)
            chk = runtime.capture()
            if fishing_vision.tool_tab_ready and fishing_vision.is_tool_visible(chk):
                tab_restored = True
                break
        if runtime.stopped:
            return AimResult("stopped", chk, drop_xy)
        if not tab_restored and fishing_vision.tool_tab_ready:
            retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=2.6, retries=2)
            chk = runtime.capture()
        final_ring_diag = hit_ring_diag or (best_ring_diag if best_ring_diag[0] > 0.0 else None)
        return AimResult(
            "cancelled",
            chk,
            drop_xy,
            cancel_reason=cancel_reason or "timeout",
            target_source=target_source,
            rejected_sources=tuple(rejected_sources),
            aim_frame=last_aim_frame,
            ring_diag=final_ring_diag,
            target_xy=(float(target_x), float(target_y))
            if target_x is not None and target_y is not None
            else None,
        )

    final_ring_diag = hit_ring_diag or (best_ring_diag if best_ring_diag[0] > 0.0 else None)
    return AimResult(
        "hit_cast" if hit_cast else "fallback_cast",
        last_frame,
        drop_xy,
        cancel_reason=None,
        target_source=target_source,
        rejected_sources=tuple(rejected_sources),
        aim_frame=last_aim_frame,
        ring_diag=final_ring_diag,
    )

