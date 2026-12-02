"""Sweep confidence thresholds on the validation split and lock models/conf.txt."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from config import CONF_PATH, DATASET_DIR, MODEL_PATH, ROOT, VAL_SWEEP_PATH
from eval_utils import evaluate_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune confidence threshold on val split.")
    parser.add_argument("--weights", type=Path, default=MODEL_PATH, help="Model weights path")
    parser.add_argument("--data", type=Path, default=DATASET_DIR, help="Dataset root containing images/val and labels/val")
    parser.add_argument("--confs", nargs="+", type=float, default=[0.25, 0.35, 0.45, 0.55, 0.65], help="Thresholds to sweep")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU match threshold")
    parser.add_argument("--set-conf", type=float, default=None, help="Explicitly override chosen threshold after sweep")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: Weights not found at {args.weights}")
        return 1

    val_img_dir = args.data / "images" / "val"
    val_lbl_dir = args.data / "labels" / "val"
    if not val_img_dir.is_dir():
        print(f"ERROR: Val image dir not found: {val_img_dir}")
        return 1

    model = YOLO(str(args.weights))
    rows: list[dict] = []

    for conf in args.confs:
        preview_dir = ROOT / "runs" / "val-preview" / f"conf-{conf:g}"
        res = evaluate_split(model, val_img_dir, val_lbl_dir, conf=conf, iou_thresh=args.iou, save_dir=preview_dir)
        rows.append(res)

    lines = [
        f"Validation Threshold Sweep (weights={args.weights.name}, iou={args.iou:.2f})",
        f"{'conf':>6} | {'TP':>4} {'FP':>4} {'FN':>4} | {'Prec':>7} {'Rec':>7} {'F1':>7} | {'ms/img':>7}",
        "-" * 62,
    ]
    for r in rows:
        lines.append(
            f"{r['conf']:>6.2f} | {r['tp']:>4d} {r['fp']:>4d} {r['fn']:>4d} | "
            f"{r['precision']:>7.3f} {r['recall']:>7.3f} {r['f1']:>7.3f} | {r['mean_ms']:>7.2f}"
        )

    best = max(rows, key=lambda r: (r["f1"], r["recall"], -r["fp"]))
    chosen_conf = args.set_conf if args.set_conf is not None else best["conf"]
    lines.append("-" * 62)
    lines.append(f"Best F1 on val: conf={best['conf']:.2f} (F1={best['f1']:.3f}, P={best['precision']:.3f}, R={best['recall']:.3f})")
    lines.append(f"Locked conf -> {chosen_conf:.2f}")

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    VAL_SWEEP_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_SWEEP_PATH.write_text(report_text, encoding="utf-8")

    CONF_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONF_PATH.write_text(f"{chosen_conf:.2f}\n", encoding="utf-8")
    print(f"Saved locked threshold to {CONF_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
