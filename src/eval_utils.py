"""Shared YOLO ground-truth loading and IoU evaluation helpers."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from config import CLASS_NAMES

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class BoxEval:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0


@dataclass
class ImageErrorRecord:
    img_path: Path
    gt_boxes: list[BoxEval]
    pred_boxes: list[BoxEval]
    fp: int
    fn: int
    notes: list[str]


def compute_iou(a: BoxEval, b: BoxEval) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> list[BoxEval]:
    if not label_path.exists():
        return []
    boxes: list[BoxEval] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:])
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        boxes.append(BoxEval(cls_id=cls_id, x1=x1, y1=y1, x2=x2, y2=y2, conf=1.0))
    return boxes


def match_predictions(
    gt_boxes: list[BoxEval],
    pred_boxes: list[BoxEval],
    iou_thresh: float = 0.50,
) -> tuple[dict[int, int], dict[int, int], dict[int, int], int, int, list[str]]:
    """Greedy IoU matching per image. Returns per-class tp/fp/fn dicts, total fp, fn, error notes."""
    tp = {c: 0 for c in CLASS_NAMES}
    fp = {c: 0 for c in CLASS_NAMES}
    fn = {c: 0 for c in CLASS_NAMES}
    notes: list[str] = []

    preds_sorted = sorted(pred_boxes, key=lambda b: b.conf, reverse=True)
    matched_gt: set[int] = set()
    unmatched_preds: list[BoxEval] = []

    for pred in preds_sorted:
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt or gt.cls_id != pred.cls_id:
                continue
            iou = compute_iou(pred, gt)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            if pred.cls_id in tp:
                tp[pred.cls_id] += 1
        else:
            if pred.cls_id in fp:
                fp[pred.cls_id] += 1
            unmatched_preds.append(pred)

    # Check class confusions vs pure FP / FN
    confused_gt: set[int] = set()
    for pred in unmatched_preds:
        best_other_iou = 0.0
        best_other_gi = -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt or gi in confused_gt:
                continue
            iou = compute_iou(pred, gt)
            if iou >= iou_thresh and iou > best_other_iou:
                best_other_iou = iou
                best_other_gi = gi
        pname = CLASS_NAMES.get(pred.cls_id, str(pred.cls_id))
        if best_other_gi >= 0:
            confused_gt.add(best_other_gi)
            gname = CLASS_NAMES.get(gt_boxes[best_other_gi].cls_id, str(gt_boxes[best_other_gi].cls_id))
            notes.append(f"Confusion: GT={gname} predicted as {pname} ({pred.conf:.2f}, IoU={best_other_iou:.2f})")
        else:
            notes.append(f"FP: {pname} ({pred.conf:.2f})")

    for gi, gt in enumerate(gt_boxes):
        if gi not in matched_gt:
            if gt.cls_id in fn:
                fn[gt.cls_id] += 1
            if gi not in confused_gt:
                gname = CLASS_NAMES.get(gt.cls_id, str(gt.cls_id))
                notes.append(f"FN: missed {gname}")

    return tp, fp, fn, sum(fp.values()), sum(fn.values()), notes


def safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_split(
    model: Any,
    img_dir: Path,
    lbl_dir: Path,
    conf: float,
    iou_thresh: float = 0.50,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    total_tp = {c: 0 for c in CLASS_NAMES}
    total_fp = {c: 0 for c in CLASS_NAMES}
    total_fn = {c: 0 for c in CLASS_NAMES}
    latencies_ms: list[float] = []
    errors: list[ImageErrorRecord] = []

    for img_path in imgs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        ih, iw = frame.shape[:2]
        gt_boxes = load_yolo_gt(lbl_dir / f"{img_path.stem}.txt", iw, ih)

        t0 = time.perf_counter()
        results = model.predict(source=frame, conf=conf, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_boxes: list[BoxEval] = []
        if results and results[0].boxes is not None:
            r0 = results[0]
            xyxy = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()
            clss = r0.boxes.cls.cpu().numpy()
            for box, c_val, cls_val in zip(xyxy, confs, clss):
                pred_boxes.append(
                    BoxEval(
                        cls_id=int(cls_val),
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        conf=float(c_val),
                    )
                )

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            vis = results[0].plot() if results else frame
            cv2.imwrite(str(save_dir / img_path.name), vis)

        tp, fp, fn, n_fp, n_fn, notes = match_predictions(gt_boxes, pred_boxes, iou_thresh=iou_thresh)
        for c in CLASS_NAMES:
            total_tp[c] += tp[c]
            total_fp[c] += fp[c]
            total_fn[c] += fn[c]

        if n_fp > 0 or n_fn > 0:
            errors.append(
                ImageErrorRecord(
                    img_path=img_path,
                    gt_boxes=gt_boxes,
                    pred_boxes=pred_boxes,
                    fp=n_fp,
                    fn=n_fn,
                    notes=notes,
                )
            )

    all_tp = sum(total_tp.values())
    all_fp = sum(total_fp.values())
    all_fn = sum(total_fn.values())
    p, r, f1 = safe_prf(all_tp, all_fp, all_fn)
    per_class = {
        c: {
            "tp": total_tp[c],
            "fp": total_fp[c],
            "fn": total_fn[c],
            **dict(zip(("precision", "recall", "f1"), safe_prf(total_tp[c], total_fp[c], total_fn[c]))),
        }
        for c in CLASS_NAMES
    }
    mean_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    errors.sort(key=lambda e: (e.fp + e.fn), reverse=True)

    return {
        "n_images": len(imgs),
        "conf": conf,
        "iou": iou_thresh,
        "tp": all_tp,
        "fp": all_fp,
        "fn": all_fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "per_class": per_class,
        "mean_ms": mean_ms,
        "errors": errors,
    }
