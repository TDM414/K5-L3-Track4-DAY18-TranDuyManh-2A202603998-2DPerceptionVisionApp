"""Lightweight local OpenCV YOLO bounding-box labeler for RiftWeaver."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2

from config import CLASS_COLORS, CLASS_NAMES, RAW_DIR

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEY_LEFT = 2424832
KEY_RIGHT = 2555904


@dataclass
class Box:
    cls_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_xyxy(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        bw = self.w * img_w
        bh = self.h * img_h
        x1 = int(round(self.cx * img_w - bw / 2))
        y1 = int(round(self.cy * img_h - bh / 2))
        x2 = int(round(self.cx * img_w + bw / 2))
        y2 = int(round(self.cy * img_h + bh / 2))
        return max(0, x1), max(0, y1), min(img_w - 1, x2), min(img_h - 1, y2)

    @classmethod
    def from_xyxy(cls, cls_id: int, x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int) -> "Box":
        x1, x2 = sorted((max(0, x1), min(img_w - 1, x2)))
        y1, y2 = sorted((max(0, y1), min(img_h - 1, y2)))
        cx = ((x1 + x2) / 2.0) / img_w
        cy = ((y1 + y2) / 2.0) / img_h
        w = max(1e-4, (x2 - x1) / img_w)
        h = max(1e-4, (y2 - y1) / img_h)
        return cls(cls_id=cls_id, cx=cx, cy=cy, w=w, h=h)


def load_boxes(label_path: Path) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:])
        if cls_id in CLASS_NAMES and w > 0 and h > 0:
            boxes.append(Box(cls_id=cls_id, cx=cx, cy=cy, w=w, h=h))
    return boxes


def save_boxes(label_path: Path, boxes: list[Box]) -> None:
    lines = [f"{b.cls_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def collect_images(root_dir: Path) -> list[Path]:
    return sorted(
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate YOLO bounding boxes locally.")
    parser.add_argument("--dir", type=Path, default=RAW_DIR, help="Directory with images (searched recursively)")
    args = parser.parse_args()

    if not args.dir.exists():
        print(f"ERROR: Directory not found: {args.dir}")
        return 1

    images = collect_images(args.dir)
    if not images:
        print(f"No images found under {args.dir}")
        return 0

    idx = 0
    active_cls = 1  # tear_open default
    header_h = 68
    max_disp_w, max_disp_h = 1280, 760
    win_name = "RiftWeaver YOLO Labeler"

    drag_start: tuple[int, int] | None = None
    drag_cur: tuple[int, int] | None = None
    current_boxes: list[Box] = []
    current_img = None
    current_scale = 1.0

    def load_index(i: int) -> None:
        nonlocal current_img, current_boxes, current_scale, drag_start, drag_cur
        img_path = images[i]
        current_img = cv2.imread(str(img_path))
        lbl_path = img_path.with_suffix(".txt")
        current_boxes = load_boxes(lbl_path)
        drag_start = None
        drag_cur = None
        if current_img is not None:
            ih, iw = current_img.shape[:2]
            current_scale = min(1.0, max_disp_w / iw, max_disp_h / ih)

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal drag_start, drag_cur
        if current_img is None:
            return
        iy = y - header_h
        if iy < 0:
            iy = 0
        ix = int(round(x / current_scale))
        iy = int(round(iy / current_scale))
        ih, iw = current_img.shape[:2]
        ix = max(0, min(iw - 1, ix))
        iy = max(0, min(ih - 1, iy))

        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start = (ix, iy)
            drag_cur = (ix, iy)
        elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
            drag_cur = (ix, iy)
        elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
            x1, y1 = drag_start
            x2, y2 = ix, iy
            if abs(x2 - x1) >= 8 and abs(y2 - y1) >= 8:
                current_boxes.append(Box.from_xyxy(active_cls, x1, y1, x2, y2, iw, ih))
            drag_start = None
            drag_cur = None

    load_index(idx)
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while images:
            img_path = images[idx]
            lbl_path = img_path.with_suffix(".txt")
            if current_img is None:
                print(f"WARN: Unreadable image {img_path}, skipping.")
                idx = (idx + 1) % len(images)
                load_index(idx)
                continue

            ih, iw = current_img.shape[:2]
            dw, dh = int(round(iw * current_scale)), int(round(ih * current_scale))
            canvas_img = cv2.resize(current_img, (dw, dh)) if current_scale != 1.0 else current_img.copy()

            # Draw existing boxes
            for b in current_boxes:
                x1, y1, x2, y2 = b.to_xyxy(dw, dh)
                col = CLASS_COLORS.get(b.cls_id, (255, 255, 255))
                name = CLASS_NAMES.get(b.cls_id, str(b.cls_id))
                cv2.rectangle(canvas_img, (x1, y1), (x2, y2), col, 2)
                cv2.putText(
                    canvas_img,
                    name,
                    (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col,
                    2,
                    cv2.LINE_AA,
                )

            # Draw active drag preview
            if drag_start is not None and drag_cur is not None:
                sx1 = int(round(drag_start[0] * current_scale))
                sy1 = int(round(drag_start[1] * current_scale))
                sx2 = int(round(drag_cur[0] * current_scale))
                sy2 = int(round(drag_cur[1] * current_scale))
                col = CLASS_COLORS[active_cls]
                cv2.rectangle(canvas_img, (sx1, sy1), (sx2, sy2), col, 2)

            # Header bar
            full = cv2.copyMakeBorder(canvas_img, header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 24, 32))
            rel = img_path.relative_to(args.dir) if img_path.is_relative_to(args.dir) else img_path.name
            saved_flag = "SAVED" if lbl_path.exists() else "UNSAVED"
            cls_summary = "  ".join(
                f"[{k + 1}:{v}]" if k != active_cls else f"*{k + 1}:{v}*"
                for k, v in CLASS_NAMES.items()
            )
            cv2.putText(
                full,
                f"[{idx + 1}/{len(images)}] {rel} | Boxes: {len(current_boxes)} | {saved_flag}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (235, 240, 245),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                full,
                f"Class: {cls_summary}  |  A/D: prev/next  Z: undo  C: clear  X: delete  Q: quit",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                CLASS_COLORS[active_cls],
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(win_name, full)
            key = cv2.waitKeyEx(20)
            if key == -1:
                continue

            low = key & 0xFF
            if low in (ord("q"), ord("Q"), 27):
                save_boxes(lbl_path, current_boxes)
                break
            elif low == ord("1"):
                active_cls = 0
            elif low == ord("2"):
                active_cls = 1
            elif low == ord("3"):
                active_cls = 2
            elif low in (ord("z"), ord("Z")):
                if current_boxes:
                    current_boxes.pop()
            elif low in (ord("c"), ord("C")):
                current_boxes.clear()
                save_boxes(lbl_path, current_boxes)
            elif low in (ord("s"), ord("S")):
                save_boxes(lbl_path, current_boxes)
            elif low in (ord("d"), ord("D"), 32) or key == KEY_RIGHT:
                save_boxes(lbl_path, current_boxes)
                if idx < len(images) - 1:
                    idx += 1
                    load_index(idx)
            elif low in (ord("a"), ord("A")) or key == KEY_LEFT:
                save_boxes(lbl_path, current_boxes)
                if idx > 0:
                    idx -= 1
                    load_index(idx)
            elif low in (ord("x"), ord("X")):
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                images.pop(idx)
                if not images:
                    break
                if idx >= len(images):
                    idx = len(images) - 1
                load_index(idx)
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
