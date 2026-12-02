"""Cinema-grade 4K plate & procedural parallax otherworld renderer for RiftWeaver."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from config import ASSETS_DIR


def _fractal_ridge(
    pw: int,
    ph: int,
    base_y: float,
    amp: float,
    seed: int,
    peaks: list[tuple[float, float]],
) -> np.ndarray:
    """Fallback procedural mountain ridge polygon."""
    rng = np.random.default_rng(seed)
    n_pts = 96
    xs = np.linspace(0, pw, n_pts)
    ys = np.full(n_pts, base_y * ph, dtype=np.float32)
    for px_frac, py_frac in peaks:
        dist = np.abs(xs / pw - px_frac)
        ys -= np.maximum(0.0, 1.0 - dist / 0.16) * (base_y - py_frac) * ph
    ys += np.sin(xs * 0.018 + seed) * amp * ph * 0.45
    ys += rng.normal(0.0, amp * ph * 0.25, size=n_pts)
    ys = np.clip(ys, ph * 0.18, ph * 0.94)
    pts = [[0, ph], *([int(x), int(y)] for x, y in zip(xs, ys)), [pw, ph]]
    return np.array(pts, dtype=np.int32)


class OtherworldRenderer:
    """Renders 4K cinematic otherworld plates (with procedural fallback) + live bokeh & light shafts."""

    def __init__(self, world: str = "celestial", custom_path: Path | None = None) -> None:
        self.world = world if world in ("celestial", "nebula") else "celestial"
        self.custom_path = custom_path

        self._cached_size: tuple[int, int] | None = None
        self._cached_world: str | None = None
        self._plate_raw: np.ndarray | None = None
        self._plate_scaled: np.ndarray | None = None
        self._beam_quarter: np.ndarray | None = None

        # Procedural fallback layers
        self._sky: np.ndarray | None = None
        self._far_rgb: np.ndarray | None = None
        self._far_a: np.ndarray | None = None
        self._mid_rgb: np.ndarray | None = None
        self._mid_a: np.ndarray | None = None
        self._clouds_rgb: np.ndarray | None = None
        self._clouds_a: np.ndarray | None = None

        self._custom_cap: cv2.VideoCapture | None = None
        self._embers_far: list[tuple[float, float, float, float, int]] = []
        self._embers_near: list[tuple[float, float, float, float, int]] = []
        self._init_embers()
        self._load_source()

    def _init_embers(self) -> None:
        rng = np.random.default_rng(2026)
        self._embers_far = [
            (
                float(rng.uniform(0.0, 1.0)),
                float(rng.uniform(0.0, 1.0)),
                float(rng.uniform(0.012, 0.032)),
                float(rng.uniform(0.0, 6.28)),
                int(rng.choice([1, 2])),
            )
            for _ in range(28)
        ]
        self._embers_near = [
            (
                float(rng.uniform(0.0, 1.0)),
                float(rng.uniform(0.0, 1.0)),
                float(rng.uniform(0.025, 0.055)),
                float(rng.uniform(0.0, 6.28)),
                int(rng.choice([2, 3, 4])),
            )
            for _ in range(18)
        ]

    def _resolve_plate_path(self) -> Path | None:
        if self.custom_path is not None and self.custom_path.exists():
            return self.custom_path
        worlds_dir = ASSETS_DIR / "worlds"
        stem = "celestial_4k" if self.world == "celestial" else "nebula_4k"
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = worlds_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _load_source(self) -> None:
        if self._custom_cap is not None:
            self._custom_cap.release()
            self._custom_cap = None
        self._plate_raw = None
        self._plate_scaled = None

        src = self._resolve_plate_path()
        if src is None:
            return
        if src.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
            self._custom_cap = cv2.VideoCapture(str(src))
        else:
            img = cv2.imread(str(src))
            if img is not None:
                self._plate_raw = img

    def set_world(self, world: str) -> None:
        if world in ("celestial", "nebula") and world != self.world:
            self.world = world
            self._cached_size = None
            self._load_source()

    def toggle_world(self) -> str:
        self.set_world("nebula" if self.world == "celestial" else "celestial")
        return self.world

    def close(self) -> None:
        if self._custom_cap is not None:
            self._custom_cap.release()
            self._custom_cap = None

    def _ensure_cache(self, w: int, h: int) -> None:
        if self._cached_size == (w, h) and self._cached_world == self.world:
            return
        self._cached_size = (w, h)
        self._cached_world = self.world

        pw, ph = int(w * 1.28), int(h * 1.28)
        if self._plate_raw is not None:
            rh, rw = self._plate_raw.shape[:2]
            interp = cv2.INTER_AREA if (rw >= pw and rh >= ph) else cv2.INTER_LANCZOS4
            # Preserve cover aspect ratio so image never looks stretched
            scale = max(pw / max(1, rw), ph / max(1, rh))
            sw, sh = int(math.ceil(rw * scale)), int(math.ceil(rh * scale))
            resized = cv2.resize(self._plate_raw, (sw, sh), interpolation=interp)
            x0 = max(0, (sw - pw) // 2)
            y0 = max(0, (sh - ph) // 2)
            self._plate_scaled = resized[y0:y0 + ph, x0:x0 + pw].copy()
        else:
            self._plate_scaled = None
            if self.world == "celestial":
                self._build_celestial_fallback(pw, ph)
            else:
                self._build_nebula_fallback(pw, ph)

        # Quarter-res diagonal atmospheric light-shaft mask
        qw, qh = max(1, w // 4), max(1, h // 4)
        beam = np.zeros((qh, qw, 3), dtype=np.uint8)
        if self.world == "celestial":
            for bx, bw, col in [(0.32, 18, (22, 34, 42)), (0.58, 24, (24, 38, 44)), (0.76, 14, (18, 30, 36))]:
                pts = np.array([
                    [int(qw * bx), 0],
                    [int(qw * bx) + bw, 0],
                    [int(qw * (bx - 0.22)) + bw * 2, qh],
                    [int(qw * (bx - 0.22)), qh],
                ], dtype=np.int32)
                cv2.fillPoly(beam, [pts], col)
        else:
            cv2.circle(beam, (int(qw * 0.52), int(qh * 0.46)), int(min(qw, qh) * 0.34), (42, 26, 16), -1)
        self._beam_quarter = cv2.GaussianBlur(beam, (0, 0), 7)

    def _build_celestial_fallback(self, pw: int, ph: int) -> None:
        rng = np.random.default_rng(42)
        y = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
        top = np.array([72.0, 44.0, 14.0], dtype=np.float32)
        mid = np.array([162.0, 154.0, 56.0], dtype=np.float32)
        bot = np.array([175.0, 224.0, 248.0], dtype=np.float32)
        t_up = np.clip(y / 0.56, 0.0, 1.0)[:, :, None]
        t_dn = np.clip((y - 0.56) / 0.44, 0.0, 1.0)[:, :, None]
        sky = np.where((y < 0.56)[:, :, None], top * (1.0 - t_up) + mid * t_up, mid * (1.0 - t_dn) + bot * t_dn)
        sky = np.broadcast_to(sky, (ph, pw, 3)).copy()
        sun_cx, sun_cy = int(pw * 0.53), int(ph * 0.34)
        yy, xx = np.ogrid[:ph, :pw]
        dist = np.sqrt((xx - sun_cx) ** 2 + (yy - sun_cy) ** 2).astype(np.float32)
        aura = np.exp(-dist / (min(pw, ph) * 0.22))[:, :, None]
        disc = np.clip(1.0 - (dist - min(pw, ph) * 0.052) / 5.0, 0.0, 1.0)[:, :, None]
        sky += aura * np.array([80.0, 125.0, 145.0], dtype=np.float32)
        sky += disc * np.array([140.0, 185.0, 205.0], dtype=np.float32)
        self._sky = np.clip(sky, 0, 255).astype(np.uint8)

        far = np.zeros((ph, pw, 4), dtype=np.uint8)
        ridge1 = _fractal_ridge(pw, ph, 0.64, 0.04, 11, [(0.16, 0.44), (0.37, 0.36), (0.61, 0.40), (0.83, 0.34)])
        cv2.fillPoly(far, [ridge1], (118, 108, 62, 215))
        self._far_rgb = far[:, :, :3]
        self._far_a = far[:, :, 3:4].astype(np.uint16)

        mid_img = np.zeros((ph, pw, 4), dtype=np.uint8)
        ridge2 = _fractal_ridge(pw, ph, 0.76, 0.035, 29, [(0.21, 0.54), (0.48, 0.60), (0.68, 0.50), (0.90, 0.56)])
        cv2.fillPoly(mid_img, [ridge2], (66, 62, 32, 240))
        self._mid_rgb = mid_img[:, :, :3]
        self._mid_a = mid_img[:, :, 3:4].astype(np.uint16)

        clouds = np.zeros((ph, pw, 4), dtype=np.uint8)
        for _ in range(36):
            cx = int(rng.integers(0, pw))
            cy = int(rng.integers(int(ph * 0.58), int(ph * 0.90)))
            rx = int(rng.integers(int(pw * 0.06), int(pw * 0.16)))
            ry = int(rng.integers(int(ph * 0.02), int(ph * 0.055)))
            cv2.ellipse(clouds, (cx, cy), (rx, ry), 0, 0, 360, (225, 245, 250, 90), -1)
        clouds[:, :, :3] = cv2.GaussianBlur(clouds[:, :, :3], (0, 0), 12)
        clouds[:, :, 3] = cv2.GaussianBlur(clouds[:, :, 3], (0, 0), 12)
        self._clouds_rgb = clouds[:, :, :3]
        self._clouds_a = clouds[:, :, 3:4].astype(np.uint16)

    def _build_nebula_fallback(self, pw: int, ph: int) -> None:
        rng = np.random.default_rng(77)
        sky = np.full((ph, pw, 3), [26.0, 10.0, 18.0], dtype=np.float32)
        nebula = np.zeros((ph, pw, 3), dtype=np.float32)
        palette = [(195.0, 60.0, 165.0), (220.0, 155.0, 42.0), (150.0, 45.0, 100.0)]
        for i in range(16):
            cx = int(rng.integers(int(pw * 0.1), int(pw * 0.9)))
            cy = int(rng.integers(int(ph * 0.1), int(ph * 0.9)))
            rx = int(rng.integers(int(pw * 0.10), int(pw * 0.28)))
            ry = int(rng.integers(int(ph * 0.08), int(ph * 0.22)))
            cv2.ellipse(nebula, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, palette[i % len(palette)], -1)
        nebula = cv2.GaussianBlur(nebula, (0, 0), 42)
        self._sky = np.clip(sky + nebula * 0.78, 0, 255).astype(np.uint8)
        self._far_rgb = np.zeros((ph, pw, 3), dtype=np.uint8)
        self._far_a = np.zeros((ph, pw, 1), dtype=np.uint16)
        self._mid_rgb = None
        self._mid_a = None
        self._clouds_rgb = None
        self._clouds_a = None

    @staticmethod
    def _crop_slice(layer: np.ndarray, w: int, h: int, ox: float, oy: float, gain: float, extra_x: int = 0) -> np.ndarray:
        lh, lw = layer.shape[:2]
        max_dx = max(0, (lw - w) // 2)
        max_dy = max(0, (lh - h) // 2)
        sx = int(np.clip(max_dx + ox * max_dx * gain, 0, lw - w))
        sy = int(np.clip(max_dy + oy * max_dy * gain, 0, lh - h))
        if extra_x == 0:
            return layer[sy:sy + h, sx:sx + w]
        shift = extra_x % lw
        sx_mod = (sx - shift) % lw
        if sx_mod + w <= lw:
            return layer[sy:sy + h, sx_mod:sx_mod + w]
        first = lw - sx_mod
        return np.concatenate([layer[sy:sy + h, sx_mod:], layer[sy:sy + h, :w - first]], axis=1)

    @staticmethod
    def _blend_u16(dst: np.ndarray, src_rgb: np.ndarray, src_a_u16: np.ndarray) -> None:
        dst_u16 = dst.astype(np.uint16)
        inv_a = 255 - src_a_u16
        dst[:] = ((dst_u16 * inv_a + src_rgb.astype(np.uint16) * src_a_u16) >> 8).astype(np.uint8)

    def _add_atmosphere(self, out: np.ndarray, t: float, ox: float, oy: float, w: int, h: int) -> None:
        # 1. Animated light-shaft / core pulse shimmer
        if self._beam_quarter is not None:
            pulse = 0.55 + 0.45 * math.sin(t * 1.4)
            beam_scaled = cv2.resize((self._beam_quarter.astype(np.float32) * pulse).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.add(out, beam_scaled, dst=out)

        # 2. Quarter-res additive bokeh embers (cheap & cinematic)
        hw, hh = max(1, w // 2), max(1, h // 2)
        bokeh = np.zeros((hh, hw, 3), dtype=np.uint8)
        col_a = (120, 235, 255) if self.world == "celestial" else (115, 200, 255)
        col_b = (200, 255, 185) if self.world == "celestial" else (255, 165, 235)

        for depth_gain, particles, col in [
            (0.14, self._embers_far, col_a),
            (0.28, self._embers_near, col_b),
        ]:
            for idx, (fx, fy, spd, phase, rad) in enumerate(particles):
                px = int(((fx + 0.025 * math.sin(t * 0.9 + phase) - ox * depth_gain) % 1.0) * hw)
                py = int(((fy - t * spd - oy * depth_gain) % 1.0) * hh)
                glow = 0.55 + 0.45 * math.sin(t * 2.6 + phase + idx)
                c = (int(col[0] * glow), int(col[1] * glow), int(col[2] * glow))
                cv2.circle(bokeh, (px, py), rad, c, -1, cv2.LINE_AA)

        bokeh_soft = cv2.GaussianBlur(bokeh, (5, 5), 1.8)
        bokeh_full = cv2.resize(bokeh_soft, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(out, bokeh_full, dst=out)

    def render(self, t: float, offset_x: float, offset_y: float, w: int, h: int) -> np.ndarray:
        """Return a (h, w, 3) uint8 BGR world slice shifted by normalized parallax offset."""
        ox = float(np.clip(offset_x + 0.05 * math.sin(t * 0.45), -1.0, 1.0))
        oy = float(np.clip(offset_y + 0.04 * math.cos(t * 0.35), -1.0, 1.0))

        if self._custom_cap is not None:
            ok, frame = self._custom_cap.read()
            if not ok or frame is None:
                self._custom_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._custom_cap.read()
            if ok and frame is not None:
                pw, ph = int(w * 1.25), int(h * 1.25)
                scaled = cv2.resize(frame, (pw, ph))
                out = self._crop_slice(scaled, w, h, ox, oy, 0.85).copy()
                self._add_atmosphere(out, t, ox, oy, w, h)
                return out

        self._ensure_cache(w, h)

        if self._plate_scaled is not None:
            out = self._crop_slice(self._plate_scaled, w, h, ox, oy, 0.85).copy()
            self._add_atmosphere(out, t, ox, oy, w, h)
            return out

        # Procedural fallback when 4K plates are absent
        assert self._sky is not None
        out = self._crop_slice(self._sky, w, h, ox, oy, 0.25).copy()
        if self.world == "celestial":
            assert self._far_rgb is not None and self._far_a is not None
            assert self._mid_rgb is not None and self._mid_a is not None
            assert self._clouds_rgb is not None and self._clouds_a is not None
            self._blend_u16(out, self._crop_slice(self._far_rgb, w, h, ox, oy, 0.45),
                            self._crop_slice(self._far_a, w, h, ox, oy, 0.45))
            shift_px = int(t * 20.0)
            self._blend_u16(out, self._crop_slice(self._clouds_rgb, w, h, ox, oy, 0.65, extra_x=shift_px),
                            self._crop_slice(self._clouds_a, w, h, ox, oy, 0.65, extra_x=shift_px))
            self._blend_u16(out, self._crop_slice(self._mid_rgb, w, h, ox, oy, 0.85),
                            self._crop_slice(self._mid_a, w, h, ox, oy, 0.85))
        self._add_atmosphere(out, t, ox, oy, w, h)
        return out
