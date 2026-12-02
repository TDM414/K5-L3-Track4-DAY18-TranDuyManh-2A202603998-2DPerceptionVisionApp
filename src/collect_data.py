"""Webcam data capture script organized by source session to prevent split leakage."""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import cv2

from config import RAW_DIR


def _next_index(session_dir: Path, session_name: str) -> int:
    pattern = re.compile(rf"^{re.escape(session_name)}_(\d+)\.(?:jpg|jpeg|png)$", re.I)
    max_idx = -1
    for p in session_dir.iterdir():
        if p.is_file():
            m = pattern.match(p.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture raw hand-gesture frames by session.")
    parser.add_argument("--session", required=True, help="Session folder name, e.g. session_01")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--out", type=Path, default=RAW_DIR, help="Root output directory")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--interval", type=float, default=0.45, help="Burst capture interval (seconds)")
    args = parser.parse_args()

    session_dir = args.out / args.session
    session_dir.mkdir(parents=True, exist_ok=True)
    idx = _next_index(session_dir, args.session)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera index {args.camera}.")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    burst = False
    last_burst_t = 0.0
    saved_this_run = 0
    flash_until = 0.0
    win_name = f"RiftWeaver Collect - {args.session}"

    print(f"Saving frames to: {session_dir}")
    print("Controls: SPACE = capture | B = toggle burst | Q/ESC = quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("ERROR: Failed to read frame from camera.")
                break

            now = time.monotonic()
            save_now = False
            if burst and (now - last_burst_t >= args.interval):
                save_now = True
                last_burst_t = now

            disp = frame.copy()
            h, w = disp.shape[:2]

            # Translucent HUD banner (only on preview, never saved into raw frame)
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (w, 72), (18, 22, 30), -1)
            cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)

            status_txt = "BURST: ON" if burst else "BURST: OFF"
            status_col = (80, 240, 140) if burst else (190, 200, 210)
            cv2.putText(
                disp,
                f"Session: {args.session} | Saved: {saved_this_run} (next #{idx:04d}) | {status_txt}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                status_col,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                disp,
                "SPACE: save 1 | B: burst | Q/ESC: quit | Keep face & PII out of frame",
                (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 220, 240),
                1,
                cv2.LINE_AA,
            )

            if now < flash_until:
                cv2.rectangle(disp, (2, 2), (w - 3, h - 3), (120, 255, 170), 4)

            cv2.imshow(win_name, disp)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("b"), ord("B")):
                burst = not burst
                last_burst_t = now
            elif key == 32:  # SPACE
                save_now = True

            if save_now:
                out_path = session_dir / f"{args.session}_{idx:04d}.jpg"
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                idx += 1
                saved_this_run += 1
                flash_until = now + 0.12
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Done. Saved {saved_this_run} frames to {session_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
