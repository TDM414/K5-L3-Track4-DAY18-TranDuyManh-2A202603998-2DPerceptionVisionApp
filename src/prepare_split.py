"""Source-based train/val/test splitter, YAML generator, and visual GT contact-sheet exporter."""
from __future__ import annotations

import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import CLASS_COLORS, CLASS_NAMES, DATASET_DIR, DATASET_SUMMARY_PATH, RAW_DIR, ROOT

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _validate_label_lines(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for lineno, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{lbl_path}:{lineno}: expected 5 fields, got {len(parts)}")
        cls_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        if cls_id not in CLASS_NAMES:
            raise ValueError(f"{lbl_path}:{lineno}: unknown class id {cls_id}")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{lbl_path}:{lineno}: out-of-range normalized box {(cx, cy, w, h)}")
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def _draw_contact_sheet(pairs: list[tuple[Path, list[tuple[int, float, float, float, float]]]], out_path: Path) -> None:
    if not pairs:
        return
    cols = 6
    cell_w, cell_h = 260, 180
    rows = math.ceil(len(pairs) / cols)
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)

    for idx, (img_path, boxes) in enumerate(pairs):
        r, c = divmod(idx, cols)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        thumb = cv2.resize(img, (cell_w, cell_h))
        for cls_id, cx, cy, w, h in boxes:
            x1 = int((cx - w / 2) * cell_w)
            y1 = int((cy - h / 2) * cell_h)
            x2 = int((cx + w / 2) * cell_w)
            y2 = int((cy + h / 2) * cell_h)
            col = CLASS_COLORS.get(cls_id, (255, 255, 255))
            cv2.rectangle(thumb, (x1, y1), (x2, y2), col, 2)
            cv2.putText(thumb, CLASS_NAMES[cls_id], (max(2, x1), max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        tag = f"{img_path.stem} ({len(boxes)})"
        cv2.putText(thumb, tag[:28], (6, cell_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
        sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = thumb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def main() -> int:
    parser = argparse.ArgumentParser(description="Split raw sessions into train/val/test without leakage.")
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="Raw data root directory")
    parser.add_argument("--out", type=Path, default=DATASET_DIR, help="Output YOLO dataset directory")
    parser.add_argument("--train", nargs="+", default=["session_01", "session_02", "session_03"], help="Train session names")
    parser.add_argument("--val", nargs="+", default=["session_04"], help="Val session names")
    parser.add_argument("--test", nargs="+", default=["session_05", "session_06"], help="Test session names")
    parser.add_argument("--require-labels", action="store_true", help="Fail if any image is missing a .txt label file")
    args = parser.parse_args()

    split_sessions = {
        "train": list(dict.fromkeys(args.train)),
        "val": list(dict.fromkeys(args.val)),
        "test": list(dict.fromkeys(args.test)),
    }

    # Check disjointness
    seen: dict[str, str] = {}
    for split, sess_list in split_sessions.items():
        for s in sess_list:
            if s in seen:
                print(f"ERROR: Data leakage! Session '{s}' appears in both '{seen[s]}' and '{split}'.")
                return 1
            seen[s] = split
            s_dir = args.raw / s
            if not s_dir.is_dir():
                print(f"ERROR: Missing session folder: {s_dir}")
                return 1

    # Clean output images/ and labels/
    for sub in ("images", "labels"):
        target = args.out / sub
        if target.exists():
            shutil.rmtree(target)
        for split in ("train", "val", "test"):
            (target / split).mkdir(parents=True, exist_ok=True)

    summary_lines = [
        "RiftWeaver Dataset Summary (Source-Split Verified)",
        "=" * 52,
    ]

    for split, sess_list in split_sessions.items():
        img_count = 0
        neg_count = 0
        missing_txt = 0
        cls_counter: Counter[int] = Counter()
        check_pairs: list[tuple[Path, list[tuple[int, float, float, float, float]]]] = []

        for sess in sess_list:
            s_dir = args.raw / sess
            imgs = sorted(p for p in s_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
            if not imgs:
                print(f"ERROR: Session '{sess}' has 0 images.")
                return 1
            for img_path in imgs:
                lbl_path = img_path.with_suffix(".txt")
                if not lbl_path.exists():
                    if args.require_labels:
                        print(f"ERROR: Missing label file for {img_path}")
                        return 1
                    missing_txt += 1
                    boxes = []
                else:
                    boxes = _validate_label_lines(lbl_path)

                dst_name = f"{sess}__{img_path.name}"
                dst_img = args.out / "images" / split / dst_name
                dst_lbl = (args.out / "labels" / split / dst_name).with_suffix(".txt")
                shutil.copy2(img_path, dst_img)
                if lbl_path.exists():
                    shutil.copy2(lbl_path, dst_lbl)
                else:
                    dst_lbl.write_text("", encoding="utf-8")

                img_count += 1
                if not boxes:
                    neg_count += 1
                for b in boxes:
                    cls_counter[b[0]] += 1
                check_pairs.append((dst_img, boxes))

        cls_str = ", ".join(f"{CLASS_NAMES[k]}={cls_counter[k]}" for k in sorted(CLASS_NAMES))
        line = (
            f"[{split.upper()}] sessions={sess_list} | images={img_count} "
            f"(negatives={neg_count}, auto_empty={missing_txt}) | boxes: {cls_str}"
        )
        print(line)
        summary_lines.append(line)

        if split in ("val", "test"):
            grid_path = ROOT / "runs" / "label-check" / f"{split}_grid.jpg"
            _draw_contact_sheet(check_pairs, grid_path)
            print(f"  -> Label inspection grid saved to {grid_path}")

    data_yaml = {
        "path": args.out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    yaml_path = args.out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Wrote {yaml_path}")

    DATASET_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_SUMMARY_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Wrote {DATASET_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
