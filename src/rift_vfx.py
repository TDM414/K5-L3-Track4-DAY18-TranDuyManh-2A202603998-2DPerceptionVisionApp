"""Donghua 'Xé Rách Hư Không' shattered-spacetime shader: FBM storm plasma, branching fissures, 3D shards, lensing & HUD."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from config import CLASS_COLORS, CLASS_NAMES
from rift_logic import RiftState
from world_gen import OtherworldRenderer


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: tuple[int, int, int]
    size: int


@dataclass
class RealityShard:
    x: float
    y: float
    vx: float
    vy: float
    roll: float
    v_roll: float
    spin: float
    v_spin: float
    scale: float
    life: float
    max_life: float
    shape: np.ndarray  # (N, 2) float32 normalized polygon


def _tri_wave(x: np.ndarray) -> np.ndarray:
    """Sharp piecewise-linear triangle wave in [-1, 1] for angular crystal-fracture edges."""
    return 2.0 * np.abs(2.0 * (x - np.floor(x + 0.5))) - 1.0


def _build_tileable_fbm(size: int = 256, seed: int = 99) -> np.ndarray:
    """Generate a seamless tileable multi-octave FBM turbulence map in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    for grid_n, weight in [(4, 0.46), (8, 0.28), (16, 0.16), (32, 0.10)]:
        base = rng.random((grid_n, grid_n), dtype=np.float32)
        tiled = np.tile(base, (3, 3))
        up = cv2.resize(tiled, (size * 3, size * 3), interpolation=cv2.INTER_CUBIC)
        acc += up[size:2 * size, size:2 * size] * weight
    acc = (acc - acc.min()) / max(1e-5, float(acc.max() - acc.min()))
    return np.clip(acc, 0.0, 1.0).astype(np.float32)


class RiftVFXRenderer:
    """Composites Donghua shattered-spacetime tears, volumetric plasma storms, branching cracks, and shards."""

    def __init__(self) -> None:
        self._sparks: list[Spark] = []
        self._shards: list[RealityShard] = []
        self._rng = np.random.default_rng(123)

        self._fbm_master = _build_tileable_fbm(256, seed=99)
        self._fbm_q_size: tuple[int, int] | None = None
        self._fbm_q1: np.ndarray | None = None
        self._fbm_q2: np.ndarray | None = None

        self._cached_half_size: tuple[int, int] | None = None
        self._gx_half: np.ndarray | None = None
        self._gy_half: np.ndarray | None = None
        self._vignette_half: np.ndarray | None = None

        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

    def _ensure_caches(self, w: int, h: int) -> None:
        hw, hh = max(1, w // 2), max(1, h // 2)
        if self._cached_half_size != (hw, hh):
            self._cached_half_size = (hw, hh)
            xs = np.arange(hw, dtype=np.float32)[None, :]
            ys = np.arange(hh, dtype=np.float32)[:, None]
            self._gx_half = np.broadcast_to(xs, (hh, hw)).copy()
            self._gy_half = np.broadcast_to(ys, (hh, hw)).copy()

            # Soft radial vignette in uint16 scale [155..255] for zero-float overhead
            nx = (xs / max(1, hw - 1)) * 2.0 - 1.0
            ny = (ys / max(1, hh - 1)) * 2.0 - 1.0
            r2 = nx * nx + ny * ny
            vig_f = np.clip(1.0 - 0.26 * r2, 0.58, 1.0).astype(np.float32)
            self._vignette_half = (vig_f * 255.0).astype(np.uint8)

        qw, qh = max(1, w // 4), max(1, h // 4)
        if self._fbm_q_size != (qw, qh):
            self._fbm_q_size = (qw, qh)
            self._fbm_q1 = cv2.resize(self._fbm_master, (qw, qh), interpolation=cv2.INTER_LINEAR)
            self._fbm_q2 = cv2.resize(np.rot90(self._fbm_master), (qw, qh), interpolation=cv2.INTER_LINEAR)

    def _sample_turbulence(self, qw: int, qh: int, t: float) -> np.ndarray:
        assert self._fbm_q1 is not None and self._fbm_q2 is not None
        sx1, sy1 = int(t * 22.0) % qw, int(t * 9.0) % qh
        sx2, sy2 = int(-t * 34.0) % qw, int(t * 17.0) % qh
        n1 = np.roll(self._fbm_q1, (sy1, sx1), axis=(0, 1))
        n2 = np.roll(self._fbm_q2, (sy2, sx2), axis=(0, 1))
        turb = 0.62 * n1 + 0.38 * n2
        # High-contrast billowing cloud density in [0.15, 1.55]
        return np.clip((turb - 0.20) * 1.95, 0.15, 1.65)[:, :, None]

    def _build_tear_polygon(self, state: RiftState, t: float, n_pts: int = 136) -> np.ndarray:
        """Sharp angular crystal-fracture polygon with razor tips."""
        half_l = max(18.0, 0.5 * state.length)
        half_w = max(5.0, 0.5 * state.width * state.open_progress)
        cos_a = math.cos(state.angle_rad)
        sin_a = math.sin(state.angle_rad)

        us = np.linspace(-1.0, 1.0, n_pts, dtype=np.float32)
        env = np.maximum(0.0, 1.0 - us * us) ** 1.15
        taper = np.maximum(0.0, 1.0 - us * us) ** 0.78

        # Angular faceted zig-zags + slight asymmetry (shattered spacetime gash)
        jag_top = (
            0.22 * half_w * _tri_wave(us * 2.4 + t * 0.25 + 0.17)
            + 0.12 * half_w * _tri_wave(us * 5.7 - t * 0.65)
            + 0.06 * half_w * _tri_wave(us * 11.3 + t * 1.45)
        ) * taper
        jag_bot = (
            0.22 * half_w * _tri_wave(us * 2.7 - t * 0.28 + 0.53)
            + 0.12 * half_w * _tri_wave(us * 6.1 + t * 0.70)
            + 0.06 * half_w * _tri_wave(us * 12.1 - t * 1.35)
        ) * taper

        lx = us * half_l
        ly_top = np.minimum(-2.0 * taper, -half_w * env + jag_top)
        ly_bot = np.maximum(2.0 * taper, half_w * env + jag_bot)

        tx = state.cx + lx * cos_a - ly_top * sin_a
        ty = state.cy + lx * sin_a + ly_top * cos_a
        bx = state.cx + lx * cos_a - ly_bot * sin_a
        by = state.cy + lx * sin_a + ly_bot * cos_a

        top_xy = np.stack([tx, ty], axis=1)
        bot_xy = np.stack([bx, by], axis=1)[-2:0:-1]
        return np.round(np.vstack([top_xy, bot_xy])).astype(np.int32)

    def _build_fissures(self, poly: np.ndarray, state: RiftState, t: float) -> list[np.ndarray]:
        """Generate far-reaching branching jagged fracture cracks extending into surrounding air."""
        n = len(poly)
        if n < 24:
            return []

        # Anchor indices biased toward sharp tips (0, n//2) and tension peaks
        base_anchors = [
            0, n // 14, n // 6, n // 3, n // 2 - n // 14, n // 2,
            n // 2 + n // 14, int(n * 0.64), int(n * 0.82), n - max(2, n // 14),
        ]
        fissures: list[np.ndarray] = []
        scale_open = 0.35 + 0.65 * state.open_progress

        for k, a_idx in enumerate(base_anchors):
            idx = a_idx % n
            px, py = float(poly[idx][0]), float(poly[idx][1])
            dx, dy = px - state.cx, py - state.cy
            base_ang = math.atan2(dy, dx)

            # Long dramatic cracks near tips, medium forks elsewhere
            is_tip = (k in (0, 5))
            total_len = (135.0 if is_tip else 82.0) * scale_open * (0.85 + 0.15 * math.sin(t * 4.5 + k))
            segs = 6 if is_tip else 5
            step_len = total_len / segs

            pts = [[int(px), int(py)]]
            cur_x, cur_y = px, py
            ang = base_ang
            for s in range(segs):
                # Deterministic angular kink + subtle live crackle
                kink = 0.52 * math.sin(k * 3.7 + s * 2.9) + 0.18 * math.cos(t * 14.0 + s * 4.1 + k)
                ang = base_ang + kink
                cur_x += math.cos(ang) * step_len
                cur_y += math.sin(ang) * step_len
                pts.append([int(cur_x), int(cur_y)])

                # Fork sub-branch midway
                if s in (1, 3):
                    sub_ang = ang + (0.65 if (s + k) % 2 == 0 else -0.65)
                    bx, by = cur_x, cur_y
                    sub_pts = [[int(bx), int(by)]]
                    sub_step = step_len * 0.72
                    for bs in range(2):
                        sub_ang += 0.35 * math.sin(k * 5.1 + bs * 3.3 + t * 9.0)
                        bx += math.cos(sub_ang) * sub_step
                        by += math.sin(sub_ang) * sub_step
                        sub_pts.append([int(bx), int(by)])
                    fissures.append(np.array(sub_pts, dtype=np.int32))

            fissures.append(np.array(pts, dtype=np.int32))

        return fissures

    def _apply_gravitational_lensing_roi(
        self,
        out: np.ndarray,
        mask_half: np.ndarray,
        state: RiftState,
    ) -> tuple[int, int, int, int] | None:
        """ROI-bounded spacetime warp around tear exterior; returns full-res ROI (x1, y1, x2, y2)."""
        h, w = out.shape[:2]
        hh, hw = mask_half.shape[:2]
        assert self._gx_half is not None and self._gy_half is not None

        halo = cv2.dilate(mask_half, self._dilate_kernel)
        ys, xs = np.nonzero(halo)
        if len(xs) == 0:
            return None

        hx1 = max(0, int(xs.min()) - 2)
        hy1 = max(0, int(ys.min()) - 2)
        hx2 = min(hw, int(xs.max()) + 3)
        hy2 = min(hh, int(ys.max()) + 3)
        rx1, ry1, rx2, ry2 = hx1 * 2, hy1 * 2, min(w, hx2 * 2), min(h, hy2 * 2)
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            return None

        ring = cv2.subtract(halo[hy1:hy2, hx1:hx2], mask_half[hy1:hy2, hx1:hx2])
        ring_blur = cv2.GaussianBlur(ring, (15, 15), 5.0).astype(np.float32) / 255.0

        dx = self._gx_half[hy1:hy2, hx1:hx2] - (state.cx * 0.5)
        dy = self._gy_half[hy1:hy2, hx1:hx2] - (state.cy * 0.5)
        dist = np.maximum(8.0, np.sqrt(dx * dx + dy * dy))
        nx, ny = dx / dist, dy / dist

        strength = ring_blur * (12.0 * state.open_progress)
        disp_x_half = (-nx * 0.85 - ny * 0.45) * strength
        disp_y_half = (-ny * 0.85 + nx * 0.45) * strength

        roi_w, roi_h = rx2 - rx1, ry2 - ry1
        disp_x = cv2.resize(disp_x_half, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR) * 2.0
        disp_y = cv2.resize(disp_y_half, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR) * 2.0

        pad = 24
        sx1, sy1 = max(0, rx1 - pad), max(0, ry1 - pad)
        sx2, sy2 = min(w, rx2 + pad), min(h, ry2 + pad)
        base_x = np.arange(rx1 - sx1, rx2 - sx1, dtype=np.float32)[None, :] + disp_x
        base_y = np.arange(ry1 - sy1, ry2 - sy1, dtype=np.float32)[:, None] + disp_y

        out[ry1:ry2, rx1:rx2] = cv2.remap(
            out[sy1:sy2, sx1:sx2],
            base_x,
            base_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return rx1, ry1, rx2, ry2

    def _spawn_shards_and_sparks(self, poly: np.ndarray, state: RiftState, world_name: str) -> None:
        if len(poly) < 12:
            return
        # 1. Tumbling 3D shattered reality shards
        if len(self._shards) < 22 and self._rng.random() < (0.75 if state.mode == "RIFT_ACTIVE" else 0.35):
            idx = int(self._rng.integers(0, len(poly)))
            px, py = float(poly[idx][0]), float(poly[idx][1])
            dx, dy = px - state.cx, py - state.cy
            norm = max(1.0, math.hypot(dx, dy))
            spd = float(self._rng.uniform(0.6, 2.4))
            n_v = int(self._rng.choice([3, 4, 4, 5]))
            angles = np.sort(self._rng.uniform(0.0, 2.0 * math.pi, size=n_v))
            radii = self._rng.uniform(0.45, 1.15, size=n_v)
            shape = np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1).astype(np.float32)
            self._shards.append(
                RealityShard(
                    x=px + float(self._rng.uniform(-16.0, 16.0)),
                    y=py + float(self._rng.uniform(-16.0, 16.0)),
                    vx=(dx / norm) * spd + float(self._rng.uniform(-0.7, 0.7)),
                    vy=(dy / norm) * spd + float(self._rng.uniform(-0.9, 0.5)),
                    roll=float(self._rng.uniform(0.0, 6.28)),
                    v_roll=float(self._rng.uniform(-0.08, 0.08)),
                    spin=float(self._rng.uniform(0.0, 6.28)),
                    v_spin=float(self._rng.uniform(0.06, 0.16)),
                    scale=float(self._rng.uniform(5.0, 15.0)),
                    life=1.0,
                    max_life=float(self._rng.uniform(26.0, 46.0)),
                    shape=shape,
                )
            )

        # 2. Glowing plasma sparks
        if len(self._sparks) > 130:
            return
        palette = (
            [(235, 90, 255), (170, 225, 255), (255, 195, 255)]
            if world_name == "celestial"
            else [(110, 195, 255), (255, 130, 235), (255, 220, 150)]
        )
        n_emit = 4 if state.mode == "RIFT_ACTIVE" else 2
        for idx in self._rng.integers(0, len(poly), size=n_emit):
            px, py = float(poly[idx][0]), float(poly[idx][1])
            dx, dy = px - state.cx, py - state.cy
            norm = max(1.0, math.hypot(dx, dy))
            spd = float(self._rng.uniform(1.2, 3.8))
            col = palette[int(self._rng.integers(0, len(palette)))]
            self._sparks.append(
                Spark(
                    x=px,
                    y=py,
                    vx=(dx / norm) * spd + float(self._rng.uniform(-0.9, 0.9)),
                    vy=(dy / norm) * spd + float(self._rng.uniform(-1.3, 0.4)),
                    life=1.0,
                    max_life=float(self._rng.uniform(16.0, 28.0)),
                    color=col,
                    size=int(self._rng.choice([1, 2, 2, 3])),
                )
            )

    def _update_and_draw_shards_and_sparks(self, canvas: np.ndarray, rim_col: tuple[int, int, int]) -> None:
        h, w = canvas.shape[:2]

        # 1. Tumbling dark obsidian shards with bright plasma rim
        if self._shards:
            alive_shards: list[RealityShard] = []
            for sh in self._shards:
                sh.x += sh.vx
                sh.y += sh.vy
                sh.roll += sh.v_roll
                sh.spin += sh.v_spin
                sh.life -= 1.0 / sh.max_life
                if sh.life > 0.0:
                    alive_shards.append(sh)
                    cos_r, sin_r = math.cos(sh.roll), math.sin(sh.roll)
                    foreshorten = 0.35 + 0.65 * abs(math.cos(sh.spin))
                    s = sh.scale * min(1.0, sh.life * 2.0)
                    pts = sh.shape.copy()
                    pts[:, 0] *= s * foreshorten
                    pts[:, 1] *= s
                    rx = sh.x + pts[:, 0] * cos_r - pts[:, 1] * sin_r
                    ry = sh.y + pts[:, 0] * sin_r + pts[:, 1] * cos_r
                    poly_sh = np.round(np.stack([rx, ry], axis=1)).astype(np.int32)
                    cv2.fillPoly(canvas, [poly_sh], (16, 10, 24), cv2.LINE_AA)
                    edge_col = tuple(int(c * min(1.0, sh.life * 1.3)) for c in rim_col)
                    cv2.polylines(canvas, [poly_sh], True, edge_col, 1, cv2.LINE_AA)
            self._shards = alive_shards

        # 2. Additive bokeh sparks
        if self._sparks:
            hw, hh = max(1, w // 2), max(1, h // 2)
            spark_half = np.zeros((hh, hw, 3), dtype=np.uint8)
            alive_sparks: list[Spark] = []
            for s in self._sparks:
                s.x += s.vx
                s.y += s.vy
                s.vy -= 0.03
                s.life -= 1.0 / s.max_life
                if s.life > 0.0:
                    alive_sparks.append(s)
                    col = tuple(int(c * s.life) for c in s.color)
                    cv2.circle(spark_half, (int(s.x * 0.5), int(s.y * 0.5)), max(1, s.size), col, -1, cv2.LINE_AA)
            self._sparks = alive_sparks
            spark_soft = cv2.GaussianBlur(spark_half, (5, 5), 1.4)
            cv2.add(canvas, cv2.resize(spark_soft, (w, h), interpolation=cv2.INTER_LINEAR), dst=canvas)

    def _draw_anchor_effects(self, canvas: np.ndarray, state: RiftState, t: float) -> None:
        if not state.anchor_pts:
            return
        h, w = canvas.shape[:2]
        hw, hh = max(1, w // 2), max(1, h // 2)
        glow_half = np.zeros((hh, hw, 3), dtype=np.uint8)
        core = np.zeros((h, w, 3), dtype=np.uint8)

        for idx, (ax, ay) in enumerate(state.anchor_pts):
            cx, cy = int(round(ax)), int(round(ay))
            r1 = 38 + int(5 * math.sin(t * 7.0 + idx))
            r2 = 22 + int(2 * math.cos(t * 9.0 + idx))
            start_deg = int((t * 165.0) % 360)
            cv2.ellipse(glow_half, (cx // 2, cy // 2), (r1 // 2, r1 // 2), 0, start_deg, start_deg + 125, (235, 75, 255), 3, cv2.LINE_AA)
            cv2.ellipse(glow_half, (cx // 2, cy // 2), (r1 // 2, r1 // 2), 0, start_deg + 180, start_deg + 305, (235, 75, 255), 3, cv2.LINE_AA)
            cv2.ellipse(core, (cx, cy), (r2, r2), 0, -start_deg, -start_deg + 150, (220, 255, 210), 2, cv2.LINE_AA)
            cv2.circle(core, (cx, cy), 6, (255, 240, 255), -1, cv2.LINE_AA)

        if len(state.anchor_pts) >= 2 and state.mode == "ANCHORING":
            p1, p2 = state.anchor_pts[0], state.anchor_pts[1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            nx, ny = -dy, dx
            norm = max(1.0, math.hypot(nx, ny))
            nx /= norm
            ny /= norm
            pts = []
            for i in range(25):
                u = i / 24.0
                jitter = 0.0 if (i == 0 or i == 24) else 12.0 * math.sin(u * 26.0 + t * 20.0)
                pts.append([int(round(p1[0] + dx * u + nx * jitter)), int(round(p1[1] + dy * u + ny * jitter))])
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(glow_half, [(arr // 2).astype(np.int32)], False, (235, 75, 255), 4, cv2.LINE_AA)
            cv2.polylines(core, [arr], False, (255, 195, 255), 2, cv2.LINE_AA)
            cv2.polylines(core, [arr], False, (255, 255, 255), 1, cv2.LINE_AA)

        bloom = cv2.GaussianBlur(glow_half, (0, 0), 5.0)
        cv2.add(canvas, cv2.resize(bloom, (w, h), interpolation=cv2.INTER_LINEAR), dst=canvas)
        cv2.add(canvas, core, dst=canvas)

    def render(
        self,
        frame: np.ndarray,
        state: RiftState,
        world: OtherworldRenderer,
        t: float,
        fps: float,
        conf_thresh: float,
        show_debug: bool = False,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        self._ensure_caches(w, h)
        hw, hh = max(1, w // 2), max(1, h // 2)
        qw, qh = max(1, w // 4), max(1, h // 4)
        out = frame.copy()

        # Palette: Iconic Donghua hot-magenta/crimson storm exterior framing the world inside
        if world.world == "celestial":
            storm_col = (145, 18, 225)   # deep crimson-magenta storm clouds
            plasma_col = (240, 80, 255)  # electric neon magenta plasma
            abyss_col = (135, 145, 28)   # eerie jade-teal dimensional rim mist
        else:
            storm_col = (210, 45, 155)   # cosmic violet-magenta storm
            plasma_col = (115, 200, 255) # electric cyan-gold flare
            abyss_col = (165, 70, 35)    # deep sapphire void mist

        if state.open_progress > 0.02:
            # Darken ambient room subtly during active tear via OpenCV SIMD (~0.2 ms)
            alpha_dim = 1.0 - 0.22 * min(1.0, state.open_progress * 1.2)
            out = cv2.convertScaleAbs(out, alpha=alpha_dim)

            poly = self._build_tear_polygon(state, t)
            fissures = self._build_fissures(poly, state, t)
            poly_half = (poly // 2).astype(np.int32)
            fissures_half = [(f // 2).astype(np.int32) for f in fissures]

            mask_half = np.zeros((hh, hw), dtype=np.uint8)
            cv2.fillPoly(mask_half, [poly_half], 255)

            # 1. Gravitational lensing warp around tear exterior
            roi = self._apply_gravitational_lensing_roi(out, mask_half, state)

            # 2. Recessed dimensional abyss shadow + rim mist + 4K otherworld composite
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                hx1, hy1, hx2, hy2 = rx1 // 2, ry1 // 2, (rx2 + 1) // 2, (ry2 + 1) // 2
                roi_w, roi_h = rx2 - rx1, ry2 - ry1

                inner_eroded = cv2.erode(mask_half[hy1:hy2, hx1:hx2], self._erode_kernel)
                depth_half = cv2.GaussianBlur(inner_eroded, (11, 11), 4.0)
                depth_full = cv2.resize(depth_half, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)[:, :, None].astype(np.uint16)
                bevel_u16 = (depth_full * 155) // 255 + 100

                ox = (state.cx - w * 0.5) / max(1.0, w * 0.5)
                oy = (state.cy - h * 0.5) / max(1.0, h * 0.5)
                other_frame = world.render(t, ox, oy, w, h)
                other_roi = (other_frame[ry1:ry2, rx1:rx2].astype(np.uint16) * bevel_u16) >> 8

                mist_weight = ((255 - depth_full) * 70) // 255
                abyss_arr = np.array(abyss_col, dtype=np.uint16).reshape(1, 1, 3)
                other_roi = np.clip(other_roi + ((abyss_arr * mist_weight) >> 8), 0, 255)

                soft_half = cv2.GaussianBlur(mask_half[hy1:hy2, hx1:hx2], (7, 7), 2.0)
                soft_mask = cv2.resize(soft_half, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)[:, :, None].astype(np.uint16)
                inv_mask = 255 - soft_mask
                out_roi = out[ry1:ry2, rx1:rx2].astype(np.uint16)
                out[ry1:ry2, rx1:rx2] = ((out_roi * inv_mask + other_roi * soft_mask) >> 8).astype(np.uint8)

            # 3. Volumetric FBM billowing storm clouds (quarter + eighth res)
            turb_q = self._sample_turbulence(qw, qh, t)
            storm_q = np.zeros((qh, qw, 3), dtype=np.uint8)
            poly_q = (poly // 4).astype(np.int32)
            fissures_q = [(f // 4).astype(np.int32) for f in fissures]
            cv2.polylines(storm_q, [poly_q], True, storm_col, 11, cv2.LINE_AA)
            cv2.polylines(storm_q, fissures_q, False, storm_col, 5, cv2.LINE_AA)
            storm_q = cv2.GaussianBlur(storm_q, (13, 13), 4.5)
            storm_vol_q = np.clip(storm_q.astype(np.float32) * turb_q * 1.55, 0, 255).astype(np.uint8)

            ew, eh = max(1, w // 8), max(1, h // 8)
            spill_e = cv2.GaussianBlur(cv2.resize(storm_vol_q, (ew, eh)), (15, 15), 5.0)
            cv2.add(storm_vol_q, cv2.resize(spill_e, (qw, qh), interpolation=cv2.INTER_LINEAR) // 2, dst=storm_vol_q)

            # 4. Tight electric plasma rim + RGB chromatic split + flares, merged at half-res (single resize+add)
            glow_half = np.zeros((hh, hw, 3), dtype=np.uint8)
            cv2.polylines(glow_half, [poly_half], True, plasma_col, 4, cv2.LINE_AA)
            cv2.polylines(glow_half, fissures_half, False, plasma_col, 2, cv2.LINE_AA)

            flare_q = np.zeros((qh, qw, 3), dtype=np.uint8)
            tip_l = poly_q[0]
            tip_r = poly_q[len(poly_q) // 2]
            cv2.circle(flare_q, (int(tip_l[0]), int(tip_l[1])), 4, plasma_col, -1)
            cv2.circle(flare_q, (int(tip_r[0]), int(tip_r[1])), 4, plasma_col, -1)
            flare_q = cv2.GaussianBlur(flare_q, (33, 3), 9.0)

            tight_bloom = cv2.GaussianBlur(glow_half, (9, 9), 2.8)
            tight_bloom[:, :, 0] = np.roll(tight_bloom[:, :, 0], -2, axis=1)
            tight_bloom[:, :, 2] = np.roll(tight_bloom[:, :, 2], 2, axis=1)
            cv2.add(tight_bloom, cv2.resize(storm_vol_q, (hw, hh), interpolation=cv2.INTER_LINEAR), dst=tight_bloom)
            cv2.add(tight_bloom, cv2.resize(flare_q, (hw, hh), interpolation=cv2.INTER_LINEAR), dst=tight_bloom)
            cv2.add(out, cv2.resize(tight_bloom, (w, h), interpolation=cv2.INTER_LINEAR), dst=out)

            # 5. Razor-sharp full-res white-hot electric core + branching crack veins directly on out
            cv2.polylines(out, fissures, False, plasma_col, 2, cv2.LINE_AA)
            cv2.polylines(out, fissures, False, (255, 245, 255), 1, cv2.LINE_AA)
            cv2.polylines(out, [poly], True, plasma_col, 2, cv2.LINE_AA)
            cv2.polylines(out, [poly], True, (255, 250, 255), 1, cv2.LINE_AA)

            self._spawn_shards_and_sparks(poly, state, world.world)

        if state.mode == "ANCHORING":
            self._draw_anchor_effects(out, state, t)

        self._update_and_draw_shards_and_sparks(out, plasma_col)

        # Micro screen-shake during active tearing or sealing impulse
        if 0.05 < state.open_progress < 0.85:
            sx = int(round(3.0 * math.sin(t * 47.0)))
            sy = int(round(2.5 * math.cos(t * 53.0)))
            if sx != 0 or sy != 0:
                M = np.float32([[1, 0, sx], [0, 1, sy]])
                out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        if show_debug:
            for d in state.detections:
                col = CLASS_COLORS.get(d.cls_id, (255, 255, 255))
                name = CLASS_NAMES.get(d.cls_id, str(d.cls_id))
                x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
                cv2.putText(out, f"{name} {d.conf:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

        # Sleek translucent telemetry HUD
        hud_w, hud_h = 336, 108
        overlay = out.copy()
        cv2.rectangle(overlay, (14, 14), (14 + hud_w, 14 + hud_h), (12, 14, 22), -1)
        cv2.addWeighted(overlay, 0.68, out, 0.32, 0, out)
        cv2.rectangle(out, (14, 14), (14 + hud_w, 14 + hud_h), (210, 95, 235), 1)

        mode_col = {
            "IDLE": (175, 185, 195),
            "ANCHORING": (235, 140, 255),
            "RIFT_ACTIVE": (145, 255, 200),
            "SEALING": (110, 130, 255),
        }.get(state.mode, (230, 230, 230))

        deg = math.degrees(state.angle_rad)
        cv2.putText(out, f"RIFTWEAVER // {state.mode}", (26, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, mode_col, 2, cv2.LINE_AA)
        cv2.putText(out, f"World: {world.world.upper()}  |  Conf >= {conf_thresh:.2f}", (26, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 228, 240), 1, cv2.LINE_AA)
        cv2.putText(out, f"Rift Area: {state.rift_area_pct:5.1f}%  |  Angle: {deg:+5.1f} deg", (26, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 228, 240), 1, cv2.LINE_AA)
        cv2.putText(out, f"FPS: {fps:4.1f}  |  [W] World  [D] Debug  [Q] Quit", (26, 109),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 195), 1, cv2.LINE_AA)

        return out
