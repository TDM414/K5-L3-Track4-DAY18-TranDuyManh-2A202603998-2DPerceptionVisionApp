"""Temporal hysteresis state machine and geometric rift control for RiftWeaver."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from config import EMA_ALPHA, M_LOST, N_CLOSE, N_OPEN


@dataclass
class Detection:
    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class RiftState:
    mode: str  # "IDLE" | "ANCHORING" | "RIFT_ACTIVE" | "SEALING"
    open_progress: float
    cx: float
    cy: float
    length: float
    width: float
    angle_rad: float
    anchor_pts: list[tuple[float, float]] = field(default_factory=list)
    rift_area_pct: float = 0.0
    detections: list[Detection] = field(default_factory=list)


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


class RiftStateMachine:
    """Converts noisy frame-by-frame hand detections into smooth dimensional rift geometry."""

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        n_open: int = N_OPEN,
        n_close: int = N_CLOSE,
        m_lost: int = M_LOST,
        ema_alpha: float = EMA_ALPHA,
    ) -> None:
        self.frame_w = max(1, int(frame_w))
        self.frame_h = max(1, int(frame_h))
        self.n_open = max(1, int(n_open))
        self.n_close = max(1, int(n_close))
        self.m_lost = max(1, int(m_lost))
        self.ema_alpha = float(ema_alpha)

        self.mode = "IDLE"
        self.open_progress = 0.0
        self.cx = self.frame_w * 0.5
        self.cy = self.frame_h * 0.5
        self.length = self.frame_w * 0.36
        self.width = self.frame_h * 0.30
        self.angle_rad = -0.18
        self.anchor_pts: list[tuple[float, float]] = []
        self._geom_initialized = False

        self._open_run = 0
        self._close_run = 0
        self._anchor_run = 0
        self._lost_run = 0

    def _smooth_geometry(
        self,
        target_cx: float,
        target_cy: float,
        target_len: float,
        target_w: float,
        target_ang: float | None,
    ) -> None:
        if not self._geom_initialized:
            self.cx = target_cx
            self.cy = target_cy
            self.length = target_len
            self.width = target_w
            if target_ang is not None:
                self.angle_rad = _wrap_angle(target_ang)
            self._geom_initialized = True
            return

        a = self.ema_alpha
        self.cx += a * (target_cx - self.cx)
        self.cy += a * (target_cy - self.cy)
        self.length += a * (target_len - self.length)
        self.width += a * (target_w - self.width)
        if target_ang is not None:
            diff = _wrap_angle(target_ang - self.angle_rad)
            self.angle_rad = _wrap_angle(self.angle_rad + a * diff)

    def update(self, detections: list[Detection]) -> RiftState:
        pinches = sorted((d for d in detections if d.cls_id == 0), key=lambda d: d.conf, reverse=True)
        tears = sorted((d for d in detections if d.cls_id == 1), key=lambda d: d.conf, reverse=True)
        fists = sorted((d for d in detections if d.cls_id == 2), key=lambda d: d.conf, reverse=True)

        if tears:
            self._open_run += 1
            self._close_run = 0
            self._anchor_run = 0
            self._lost_run = 0

            if len(tears) >= 2:
                p1, p2 = tears[0], tears[1]
                tcx = 0.5 * (p1.cx + p2.cx)
                tcy = 0.5 * (p1.cy + p2.cy)
                dx = p2.cx - p1.cx
                dy = p2.cy - p1.cy
                # Canonicalize orientation so flip between hand 1/2 doesn't spin 180 deg
                if dx < 0:
                    dx, dy = -dx, -dy
                dist = math.hypot(dx, dy)
                tlen = max(150.0, min(self.frame_w * 0.88, dist * 1.18))
                tw = max(90.0, min(self.frame_h * 0.72, dist * 0.58))
                tang = math.atan2(dy, dx) if dist > 20.0 else None
                self._smooth_geometry(tcx, tcy, tlen, tw, tang)
            else:
                p1 = tears[0]
                diag = math.hypot(p1.w, p1.h)
                tlen = max(170.0, min(self.frame_w * 0.60, diag * 1.65))
                tw = max(105.0, min(self.frame_h * 0.52, diag * 1.05))
                self._smooth_geometry(p1.cx, p1.cy, tlen, tw, None)

            self.anchor_pts = [(d.cx, d.cy) for d in tears[:2]]
            if self.mode in ("IDLE", "ANCHORING", "SEALING") and self._open_run >= self.n_open:
                self.mode = "RIFT_ACTIVE"

        elif fists:
            self._close_run += 1
            self._open_run = 0
            self._anchor_run = 0
            self._lost_run = 0
            self.anchor_pts = [(d.cx, d.cy) for d in fists[:2]]

            if self.mode == "RIFT_ACTIVE" and self._close_run >= self.n_close:
                self.mode = "SEALING"
            elif self.mode == "ANCHORING" and self._close_run >= self.n_close:
                self.mode = "IDLE"

        elif pinches:
            self._anchor_run += 1
            self._open_run = 0
            self._close_run = 0
            self.anchor_pts = [(d.cx, d.cy) for d in pinches[:2]]

            if len(pinches) >= 2:
                p1, p2 = pinches[0], pinches[1]
                dx = p2.cx - p1.cx
                dy = p2.cy - p1.cy
                if dx < 0:
                    dx, dy = -dx, -dy
                dist = math.hypot(dx, dy)
                self._smooth_geometry(
                    0.5 * (p1.cx + p2.cx),
                    0.5 * (p1.cy + p2.cy),
                    max(150.0, dist * 1.15),
                    max(90.0, dist * 0.55),
                    math.atan2(dy, dx) if dist > 20.0 else None,
                )
            else:
                self._smooth_geometry(pinches[0].cx, pinches[0].cy, self.length, self.width, None)

            if self.mode == "IDLE" and self._anchor_run >= 2:
                self.mode = "ANCHORING"
            elif self.mode == "RIFT_ACTIVE":
                self._lost_run += 1
                if self._lost_run >= self.m_lost:
                    self.mode = "SEALING"
        else:
            self._open_run = 0
            self._close_run = 0
            self._anchor_run = 0
            self._lost_run += 1
            if self.mode == "RIFT_ACTIVE" and self._lost_run >= self.m_lost:
                self.mode = "SEALING"
            elif self.mode == "ANCHORING" and self._lost_run >= self.m_lost:
                self.mode = "IDLE"
                self.anchor_pts = []

        if self.mode == "RIFT_ACTIVE":
            self.open_progress = min(1.0, self.open_progress + 0.14)
        elif self.mode == "SEALING":
            self.open_progress = max(0.0, self.open_progress - 0.16)
            if self.open_progress <= 0.0:
                self.mode = "IDLE"
                self.anchor_pts = []
                self._geom_initialized = False
        else:
            self.open_progress = max(0.0, self.open_progress - 0.16)

        frame_area = float(self.frame_w * self.frame_h)
        eff_area = math.pi * (0.5 * self.length) * (0.5 * self.width * self.open_progress)
        rift_area_pct = min(100.0, max(0.0, (eff_area / frame_area) * 100.0))

        return RiftState(
            mode=self.mode,
            open_progress=self.open_progress,
            cx=self.cx,
            cy=self.cy,
            length=self.length,
            width=self.width,
            angle_rad=self.angle_rad,
            anchor_pts=list(self.anchor_pts),
            rift_area_pct=rift_area_pct,
            detections=list(detections),
        )
