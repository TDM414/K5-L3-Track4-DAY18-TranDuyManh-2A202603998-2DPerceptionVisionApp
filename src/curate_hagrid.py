"""Curate, face-blur, and auto-label a source-split hand-gesture dataset from HaGRID (CC BY 4.0)."""
from __future__ import annotations

import argparse
import csv
import io
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests

from config import RAW_DIR

HF_BASE = "https://huggingface.co/datasets/schwein69/hagrid-subset/resolve/main"
LABEL_MAP: dict[str, int] = {
    "ok": 0,    # aim_pinch
    "palm": 1,  # tear_open
    "fist": 2,  # seal_fist
}


def _blur_faces(img: np.ndarray, face_cascade: cv2.CascadeClassifier) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
    if len(faces) == 0:
        return img
    out = img.copy()
    for (x, y, w, h) in faces:
        pad_x, pad_y = int(w * 0.12), int(h * 0.15)
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(out.shape[1], x + w + pad_x), min(out.shape[0], y + h + pad_y)
        roi = out[y1:y2, x1:x2]
        if roi.size > 0:
            k = max(15, (min(w, h) // 3) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _detect_gesture_hand_bbox(
    img_bgr: np.ndarray,
    landmarker: object,
) -> tuple[float, float, float, float] | None:
    """Return normalized (cx, cy, w, h) of the highest/active hand via MediaPipe HandLandmarker."""
    import mediapipe as mp

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_img)
    if not res.hand_landmarks:
        return None

    candidates: list[tuple[float, float, float, float, float]] = []
    for lm_list in res.hand_landmarks:
        xs = [lm.x for lm in lm_list]
        ys = [lm.y for lm in lm_list]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.03 or bh < 0.03:
            continue
        pad_x, pad_y = bw * 0.22, bh * 0.22
        x1 = max(0.0, x1 - pad_x)
        y1 = max(0.0, y1 - pad_y)
        x2 = min(1.0, x2 + pad_x)
        y2 = min(1.0, y2 + pad_y)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        candidates.append((cy, cx, cy, x2 - x1, y2 - y1))

    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    _, cx, cy, w, h = candidates[0]
    return cx, cy, w, h


def _download_image(rel_path: str) -> np.ndarray | None:
    url = f"{HF_BASE}/{rel_path}"
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            return None
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        ih, iw = img.shape[:2]
        max_side = 800
        if max(ih, iw) > max_side:
            scale = max_side / max(ih, iw)
            img = cv2.resize(img, (int(iw * scale), int(ih * scale)), interpolation=cv2.INTER_AREA)
        return img
    except Exception:
        return None


def _build_twohand_composites(
    crops_by_cls: dict[int, list[np.ndarray]],
    out_dir: Path,
    n_images: int = 36,
    seed: int = 42,
) -> int:
    """Create multi-hand training scenes by compositing 2 real HaGRID hand crops onto studio backdrops."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 800, 600
    created = 0

    for i in range(n_images):
        # Rich varied background (gradient + subtle texture)
        c1 = np_rng.integers(25, 160, size=3, dtype=np.uint8)
        c2 = np_rng.integers(35, 180, size=3, dtype=np.uint8)
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = (c1.astype(np.float32) * (1.0 - t) + c2.astype(np.float32) * t).astype(np.uint8)
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
        noise = np_rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Pick pair class (mostly same-class 2-hand gestures like 2x tear_open or 2x aim_pinch)
        cls_id = rng.choice([0, 1, 1, 2])
        pool = crops_by_cls.get(cls_id, [])
        if len(pool) < 2:
            continue
        c_left = rng.choice(pool)
        c_right = rng.choice(pool)

        lbl_lines: list[str] = []
        for slot, crop in enumerate((c_left, c_right)):
            ch, cw = crop.shape[:2]
            target_h = rng.randint(150, 230)
            scale = target_h / max(1, ch)
            nw, nh = max(32, int(cw * scale)), target_h
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            if slot == 1 and rng.random() < 0.7:
                resized = cv2.flip(resized, 1)

            x_min = 40 if slot == 0 else w // 2 + 20
            x_max = max(x_min + 1, (w // 2 - nw - 20) if slot == 0 else (w - nw - 30))
            px = rng.randint(x_min, x_max)
            py = rng.randint(60, max(61, h - nh - 40))

            # Soft oval edge blend so hand crop integrates smoothly
            mask = np.zeros((nh, nw), dtype=np.float32)
            cv2.ellipse(mask, (nw // 2, nh // 2), (int(nw * 0.46), int(nh * 0.46)), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (15, 15), 5.0)[:, :, None]
            roi = bg[py:py + nh, px:px + nw].astype(np.float32)
            bg[py:py + nh, px:px + nw] = (roi * (1.0 - mask) + resized.astype(np.float32) * mask).astype(np.uint8)

            cx = (px + nw * 0.5) / w
            cy = (py + nh * 0.5) / h
            bw = (nw * 0.92) / w
            bh = (nh * 0.92) / h
            lbl_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        stem = f"synth_twohand_train_{i:04d}"
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
        created += 1

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate and auto-label HaGRID subset for RiftWeaver.")
    parser.add_argument("--out", type=Path, default=RAW_DIR, help="Output raw sessions dir")
    parser.add_argument("--train-per-cls", type=int, default=48)
    parser.add_argument("--val-per-cls", type=int, default=16)
    parser.add_argument("--test-per-cls", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    task_path = Path(tempfile.gettempdir()) / "hand_landmarker.task"
    if not task_path.exists():
        print("Downloading MediaPipe hand_landmarker.task for auto-labeling...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        r_task = requests.get(url, timeout=30)
        r_task.raise_for_status()
        task_path.write_bytes(r_task.content)

    print("Fetching HaGRID subset index (annotations.csv)...")
    csv_txt = requests.get(f"{HF_BASE}/annotations.csv", timeout=30).text
    rows = list(csv.DictReader(io.StringIO(csv_txt)))

    rng = random.Random(args.seed)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    split_specs = [
        ("train", "hagrid_train", args.train_per_cls, 15),
        ("val", "hagrid_val", args.val_per_cls, 5),
        ("test", "hagrid_test", args.test_per_cls, 6),
    ]

    train_crops: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}

    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(task_path)),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.45,
    )
    with HandLandmarker.create_from_options(opts) as mp_hands:
        for hf_split, sess_name, n_pos, n_neg in split_specs:
            sess_dir = args.out / sess_name
            sess_dir.mkdir(parents=True, exist_ok=True)
            saved_idx = 0

            # Sample slightly more candidates to account for any dropped misses
            candidates: list[tuple[str, int | None]] = []
            for hag_lbl, cls_id in LABEL_MAP.items():
                pool = [r["image_path"] for r in rows if r["split"] == hf_split and r["label"] == hag_lbl]
                rng.shuffle(pool)
                for p in pool[: int(n_pos * 1.45)]:
                    candidates.append((p, cls_id))
            neg_pool = [r["image_path"] for r in rows if r["split"] == hf_split and r["label"] == "no_gesture"]
            rng.shuffle(neg_pool)
            for p in neg_pool[:n_neg]:
                candidates.append((p, None))

            print(f"[{hf_split}] Downloading {len(candidates)} candidate images...")
            downloaded: dict[str, tuple[np.ndarray, int | None]] = {}
            with ThreadPoolExecutor(max_workers=12) as ex:
                fut_map = {ex.submit(_download_image, p): (p, c) for p, c in candidates}
                for fut in as_completed(fut_map):
                    p, c = fut_map[fut]
                    img = fut.result()
                    if img is not None:
                        downloaded[p] = (img, c)

            cls_kept = {0: 0, 1: 0, 2: 0}
            neg_kept = 0
            for p, cls_id in candidates:
                if p not in downloaded:
                    continue
                img, _ = downloaded[p]
                if cls_id is not None:
                    if cls_kept[cls_id] >= n_pos:
                        continue
                    bbox = _detect_gesture_hand_bbox(img, mp_hands)
                    if bbox is None:
                        continue
                    cx, cy, bw, bh = bbox
                    if hf_split == "train" and len(train_crops[cls_id]) < 24:
                        ih, iw = img.shape[:2]
                        x1 = max(0, int((cx - bw * 0.5) * iw))
                        y1 = max(0, int((cy - bh * 0.5) * ih))
                        x2 = min(iw, int((cx + bw * 0.5) * iw))
                        y2 = min(ih, int((cy + bh * 0.5) * ih))
                        if x2 - x1 > 40 and y2 - y1 > 40:
                            train_crops[cls_id].append(img[y1:y2, x1:x2].copy())
                    lbl_text = f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
                    cls_kept[cls_id] += 1
                else:
                    if neg_kept >= n_neg:
                        continue
                    lbl_text = ""
                    neg_kept += 1

                clean_img = _blur_faces(img, face_cascade)
                stem = f"{sess_name}_{saved_idx:04d}"
                cv2.imwrite(str(sess_dir / f"{stem}.jpg"), clean_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (sess_dir / f"{stem}.txt").write_text(lbl_text, encoding="utf-8")
                saved_idx += 1

            print(f"  Saved {saved_idx} images to {sess_dir} (pos={cls_kept}, neg={neg_kept})")

    n_synth = _build_twohand_composites(train_crops, args.out / "synth_twohand_train", n_images=36, seed=args.seed)
    print(f"Created {n_synth} two-hand composite training scenes in {args.out / 'synth_twohand_train'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
