"""Build a lightweight test-split sample video (assets/sample_input.mp4) for webcam-free reproducibility."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from config import ASSETS_DIR, DATASET_DIR
from eval_utils import load_yolo_gt


def _extract_test_crop(cls_id: int) -> np.ndarray | None:
    img_dir = DATASET_DIR / "images" / "test"
    lbl_dir = DATASET_DIR / "labels" / "test"
    for img_path in sorted(img_dir.iterdir()):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        boxes = load_yolo_gt(lbl_dir / f"{img_path.stem}.txt", iw, ih)
        for b in boxes:
            if b.cls_id == cls_id:
                x1, y1 = max(0, int(b.x1)), max(0, int(b.y1))
                x2, y2 = min(iw, int(b.x2)), min(ih, int(b.y2))
                if x2 - x1 > 40 and y2 - y1 > 40:
                    return img[y1:y2, x1:x2].copy()
    return None


def _paste_soft(bg: np.ndarray, crop: np.ndarray, cx: int, cy: int, target_h: int, flip: bool = False) -> None:
    h, w = bg.shape[:2]
    ch, cw = crop.shape[:2]
    scale = target_h / max(1, ch)
    nw, nh = max(24, int(cw * scale)), target_h
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    if flip:
        resized = cv2.flip(resized, 1)

    x1, y1 = cx - nw // 2, cy - nh // 2
    x2, y2 = x1 + nw, y1 + nh
    sx1, sy1 = max(0, -x1), max(0, -y1)
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(w, x2), min(h, y2)
    if dx2 <= dx1 or dy2 <= dy1:
        return

    patch = resized[sy1:sy1 + (dy2 - dy1), sx1:sx1 + (dx2 - dx1)]
    mask = np.zeros((nh, nw), dtype=np.float32)
    cv2.ellipse(mask, (nw // 2, nh // 2), (int(nw * 0.45), int(nh * 0.45)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (17, 17), 5.0)
    m_patch = mask[sy1:sy1 + (dy2 - dy1), sx1:sx1 + (dx2 - dx1), None]
    roi = bg[dy1:dy2, dx1:dx2].astype(np.float32)
    bg[dy1:dy2, dx1:dx2] = (roi * (1.0 - m_patch) + patch.astype(np.float32) * m_patch).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create sample_input.mp4 from held-out test hand crops.")
    parser.add_argument("--out", type=Path, default=ASSETS_DIR / "sample_input.mp4")
    parser.add_argument("--frames", type=int, default=168)
    args = parser.parse_args()

    c_pinch = _extract_test_crop(0)
    c_tear = _extract_test_crop(1)
    c_fist = _extract_test_crop(2)
    if c_pinch is None or c_tear is None or c_fist is None:
        print("ERROR: Missing test crops for one or more classes under dataset/images/test.")
        return 1

    w, h = 960, 540
    bg_base = np.zeros((h, w, 3), dtype=np.uint8)
    y_grad = np.linspace(22, 46, h, dtype=np.uint8)[:, None, None]
    bg_base[:, :] = y_grad
    for gx in range(0, w, 80):
        cv2.line(bg_base, (gx, 0), (gx, h), (38, 44, 56), 1)
    for gy in range(0, h, 80):
        cv2.line(bg_base, (0, gy), (w, gy), (38, 44, 56), 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))

    for i in range(args.frames):
        frame = bg_base.copy()
        p = i / max(1, args.frames - 1)
        if p < 0.20:
            # Anchoring with 2 real aim_pinch hands
            cx1 = int(w * (0.34 + 0.03 * math.sin(p * 12.0)))
            cy1 = int(h * 0.52)
            cx2 = int(w * (0.66 - 0.03 * math.sin(p * 12.0)))
            cy2 = int(h * 0.48)
            _paste_soft(frame, c_pinch, cx1, cy1, 165, flip=False)
            _paste_soft(frame, c_pinch, cx2, cy2, 165, flip=True)
        elif p < 0.80:
            # Active rift with 2 real tear_open hands pulling & rotating
            u = (p - 0.20) / 0.60
            pan_x = w * 0.09 * math.sin(u * math.pi * 2.0)
            pan_y = h * 0.05 * math.cos(u * math.pi * 2.0)
            span = w * (0.18 + 0.16 * math.sin(u * math.pi))
            ang = -0.22 + 0.42 * math.sin(u * math.pi * 1.5)
            cx, cy = w * 0.5 + pan_x, h * 0.5 + pan_y
            dx, dy = span * math.cos(ang), span * math.sin(ang)
            _paste_soft(frame, c_tear, int(cx - dx), int(cy - dy), 175, flip=False)
            _paste_soft(frame, c_tear, int(cx + dx), int(cy + dy), 175, flip=True)
        else:
            # Sealing with real seal_fist hand
            _paste_soft(frame, c_fist, w // 2, h // 2, 175, flip=False)

        writer.write(frame)

    writer.release()
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved sample video -> {args.out} ({args.frames} frames, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
