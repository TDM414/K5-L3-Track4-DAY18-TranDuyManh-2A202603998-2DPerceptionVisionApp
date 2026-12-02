"""One-shot honest evaluation on held-out test split and error visualization export."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    CLASS_COLORS,
    CLASS_NAMES,
    CONF_PATH,
    DATASET_DIR,
    ERRORS_DIR,
    MODEL_PATH,
    TEST_METRICS_PATH,
)
from eval_utils import BoxEval, ImageErrorRecord, evaluate_split


def _draw_boxes(img: np.ndarray, boxes: list[BoxEval], title: str, show_conf: bool) -> np.ndarray:
    canvas = img.copy()
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 34), (20, 22, 28), -1)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2, cv2.LINE_AA)
    for b in boxes:
        x1, y1 = max(0, int(round(b.x1))), max(0, int(round(b.y1)))
        x2, y2 = min(w - 1, int(round(b.x2))), min(h - 1, int(round(b.y2)))
        col = CLASS_COLORS.get(b.cls_id, (255, 255, 255))
        name = CLASS_NAMES.get(b.cls_id, str(b.cls_id))
        lbl = f"{name} {b.conf:.2f}" if show_conf else name
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        cv2.putText(canvas, lbl, (x1, max(48, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return canvas


def _save_error_panel(rec: ImageErrorRecord, out_path: Path) -> None:
    img = cv2.imread(str(rec.img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    target_w = 560
    scale = target_w / w
    target_h = int(round(h * scale))

    gt_scaled = [BoxEval(b.cls_id, b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale, 1.0) for b in rec.gt_boxes]
    pr_scaled = [BoxEval(b.cls_id, b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale, b.conf) for b in rec.pred_boxes]
    base = cv2.resize(img, (target_w, target_h))

    left = _draw_boxes(base, gt_scaled, f"Ground Truth ({len(gt_scaled)})", show_conf=False)
    right = _draw_boxes(base, pr_scaled, f"Prediction ({len(pr_scaled)})", show_conf=True)
    pair = np.hstack([left, right])

    footer_h = 28 + 22 * min(4, max(1, len(rec.notes)))
    footer = np.full((footer_h, pair.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(footer, f"File: {rec.img_path.name} | FP={rec.fp}, FN={rec.fn}", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 210, 120), 1, cv2.LINE_AA)
    for i, note in enumerate(rec.notes[:4]):
        cv2.putText(footer, f"- {note}", (12, 46 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 225, 235), 1, cv2.LINE_AA)

    panel = np.vstack([pair, footer])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate locked model once on held-out test split.")
    parser.add_argument("--weights", type=Path, default=MODEL_PATH, help="Locked final weights")
    parser.add_argument("--conf-file", type=Path, default=CONF_PATH, help="Locked val threshold file")
    parser.add_argument("--conf", type=float, default=None, help="Override threshold (only if conf-file missing)")
    parser.add_argument("--data", type=Path, default=DATASET_DIR, help="Dataset directory")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU match threshold")
    parser.add_argument("--max-errors", type=int, default=10, help="Max error panels to export")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Weights not found at {args.weights}")
        return 1

    if args.conf is not None:
        conf = args.conf
    elif args.conf_file.exists():
        conf = float(args.conf_file.read_text(encoding="utf-8").strip())
    else:
        print(f"ERROR: Locked threshold file not found at {args.conf_file}. Run src/eval_val.py first.")
        return 1

    data_yaml = args.data / "data.yaml"
    test_img_dir = args.data / "images" / "test"
    test_lbl_dir = args.data / "labels" / "test"
    if not data_yaml.exists() or not test_img_dir.is_dir():
        print(f"ERROR: Test split missing under {args.data}")
        return 1

    model = YOLO(str(args.weights))

    # Official Ultralytics mAP on test split
    metrics = model.val(data=str(data_yaml.resolve()), split="test", conf=conf, workers=0, verbose=False)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    # Exact operating-point Precision / Recall / F1 + per-image error capture
    res = evaluate_split(model, test_img_dir, test_lbl_dir, conf=conf, iou_thresh=args.iou)

    if ERRORS_DIR.exists():
        shutil.rmtree(ERRORS_DIR)
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)

    exported_errors: list[str] = []
    for idx, rec in enumerate(res["errors"][:args.max_errors], start=1):
        out_name = f"error_{idx:02d}_{rec.img_path.stem}.jpg"
        _save_error_panel(rec, ERRORS_DIR / out_name)
        exported_errors.append(f"{out_name}: FP={rec.fp}, FN={rec.fn} | " + "; ".join(rec.notes))

    lines = [
        f"Kết quả test: mAP50 = {map50:.3f}, mAP50-95 = {map50_95:.3f}, Precision = {res['precision']:.3f}, Recall = {res['recall']:.3f}, F1 = {res['f1']:.3f}",
        "",
        f"Weights: {args.weights.relative_to(args.weights.parent.parent) if args.weights.parent.parent.exists() else args.weights}",
        f"Locked conf (from val): {conf:.2f} | IoU match: {args.iou:.2f}",
        f"Test images: {res['n_images']} | Total TP={res['tp']}, FP={res['fp']}, FN={res['fn']}",
        f"Mean inference latency: {res['mean_ms']:.2f} ms/frame",
        "",
        "Per-class metrics at locked threshold:",
    ]
    for cls_id, stats in res["per_class"].items():
        lines.append(
            f"  - {CLASS_NAMES[cls_id]:12s}: TP={stats['tp']:3d} FP={stats['fp']:3d} FN={stats['fn']:3d} | "
            f"P={stats['precision']:.3f} R={stats['recall']:.3f} F1={stats['f1']:.3f}"
        )
    lines.append("")
    lines.append(f"Error images found: {len(res['errors'])} (exported {len(exported_errors)} to docs/errors/)")
    for err_line in exported_errors:
        lines.append(f"  * {err_line}")

    report_text = "\n".join(lines) + "\n"
    TEST_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_METRICS_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Saved test report -> {TEST_METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
