"""Train / fine-tune YOLO detector on the source-split RiftWeaver dataset."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from config import DATASET_DIR, MODEL_PATH, ROOT, TRAIN_LOG_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on RiftWeaver hand gestures.")
    parser.add_argument("--data", type=Path, default=DATASET_DIR / "data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Base checkpoint (e.g. yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--name", default="rift_640", help="Run folder name under runs/detect/")
    parser.add_argument(
        "--export-final",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy best.pt -> models/final.pt and results.csv -> docs/train-log.csv",
    )
    args = parser.parse_args()

    if not args.data.exists():
        print(f"ERROR: data.yaml not found at {args.data}. Run src/prepare_split.py first.")
        return 1

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=args.seed,
        project=str((ROOT / "runs" / "detect").resolve()),
        name=args.name,
        exist_ok=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"
    print(f"Training finished. Run dir: {save_dir}")

    if args.export_final:
        if not best_pt.exists():
            print(f"ERROR: best.pt not found in {save_dir}")
            return 1
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, MODEL_PATH)
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        print(f"Exported checkpoint -> {MODEL_PATH} ({size_mb:.2f} MB)")
        if size_mb > 48.0:
            print("WARN: Checkpoint is near/above 50 MB GitHub verification limit!")

        if results_csv.exists():
            TRAIN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(results_csv, TRAIN_LOG_PATH)
            print(f"Exported train log -> {TRAIN_LOG_PATH}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
