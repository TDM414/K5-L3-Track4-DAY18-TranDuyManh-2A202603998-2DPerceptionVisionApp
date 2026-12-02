"""RiftWeaver live/video/simulated AR application."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config import CONF_PATH, DEFAULT_CONF, MODEL_PATH
from rift_logic import Detection, RiftStateMachine
from rift_vfx import RiftVFXRenderer
from world_gen import OtherworldRenderer


def _load_conf(conf_override: float | None, conf_file: Path) -> float:
    if conf_override is not None:
        return float(conf_override)
    if conf_file.exists():
        try:
            return float(conf_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    print(f"INFO: {conf_file} not found/invalid, using default conf={DEFAULT_CONF:.2f}")
    return DEFAULT_CONF


def _scripted_sim_frame(idx: int, total: int, w: int, h: int) -> tuple[np.ndarray, list[Detection], str | None]:
    """Generate a synthetic dark-studio backdrop and scripted gesture detections for offline VFX verification."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Subtle dark ambient studio gradient + grid lines so tear contrast pops
    y = np.linspace(18, 42, h, dtype=np.uint8)[:, None, None]
    frame[:, :] = y
    for gx in range(0, w, 80):
        cv2.line(frame, (gx, 0), (gx, h), (36, 42, 54), 1)
    for gy in range(0, h, 80):
        cv2.line(frame, (0, gy), (w, gy), (36, 42, 54), 1)

    p = idx / max(1, total - 1)
    dets: list[Detection] = []
    switch_world: str | None = None

    if p < 0.18:
        # Anchoring phase: two pinch gestures converging
        cx1 = int(w * (0.34 + 0.04 * math.sin(p * 12.0)))
        cy1 = int(h * 0.52)
        cx2 = int(w * (0.66 - 0.04 * math.sin(p * 12.0)))
        cy2 = int(h * 0.48)
        dets = [
            Detection(0, 0.91, cx1 - 36, cy1 - 36, cx1 + 36, cy1 + 36),
            Detection(0, 0.89, cx2 - 36, cy2 - 36, cx2 + 36, cy2 + 36),
        ]
    elif p < 0.82:
        # Active rift: hands pull apart, rotate smoothly, and pan to showcase parallax
        u = (p - 0.18) / 0.64
        if abs(u - 0.55) < (1.0 / max(1, total)):
            switch_world = "nebula"
        pan_x = w * 0.10 * math.sin(u * math.pi * 2.0)
        pan_y = h * 0.06 * math.cos(u * math.pi * 2.0)
        span = w * (0.18 + 0.18 * math.sin(u * math.pi))
        ang = -0.25 + 0.48 * math.sin(u * math.pi * 1.5)
        cx, cy = w * 0.5 + pan_x, h * 0.5 + pan_y
        dx, dy = span * math.cos(ang), span * math.sin(ang)
        dets = [
            Detection(1, 0.94, cx - dx - 44, cy - dy - 44, cx - dx + 44, cy - dy + 44),
            Detection(1, 0.92, cx + dx - 44, cy + dy - 44, cx + dx + 44, cy + dy + 44),
        ]
    else:
        # Sealing phase: fist closes the rift
        dets = [Detection(2, 0.93, w * 0.5 - 45, h * 0.5 - 45, w * 0.5 + 45, h * 0.5 + 45)]

    # Draw subtle simulated hand markers on backdrop so debug/sim feels tangible
    for d in dets:
        cv2.circle(frame, (int(d.cx), int(d.cy)), 26, (70, 82, 102), 2, cv2.LINE_AA)
        cv2.circle(frame, (int(d.cx), int(d.cy)), 8, (130, 155, 185), -1, cv2.LINE_AA)

    return frame, dets, switch_world


def _save_gif(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 10, target_w: int = 720) -> None:
    if not frames_bgr:
        return
    pil_frames: list[Image.Image] = []
    for f in frames_bgr:
        h, w = f.shape[:2]
        if w > target_w:
            nh = int(round(h * target_w / w))
            f = cv2.resize(f, (target_w, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000 / max(1, fps)))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved GIF -> {out_path} ({len(pil_frames)} frames, {size_mb:.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RiftWeaver dimensional-rift AR app.")
    parser.add_argument("--weights", type=Path, default=MODEL_PATH, help="YOLO weights path")
    parser.add_argument("--conf-file", type=Path, default=CONF_PATH, help="Locked confidence threshold file")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0) or path to video/image")
    parser.add_argument("--world", default="celestial", choices=["celestial", "nebula"], help="Initial otherworld")
    parser.add_argument("--custom-world", type=Path, default=None, help="Optional custom image/video for otherworld")
    parser.add_argument("--save-video", type=Path, default=None, help="Optional output .mp4 path")
    parser.add_argument("--save-gif", type=Path, default=None, help="Optional output .gif path")
    parser.add_argument("--demo-sim", action="store_true", help="Run scripted synthetic gesture demo (no webcam/weights needed)")
    parser.add_argument("--sim-frames", type=int, default=140, help="Frame count in --demo-sim mode")
    parser.add_argument("--headless", action="store_true", help="Do not open GUI window")
    parser.add_argument("--debug", action="store_true", help="Start with detection bounding boxes shown")
    parser.add_argument("--save-keyframe-dir", type=Path, default=None, help="Save sample keyframes in --demo-sim mode")
    args = parser.parse_args()

    conf_thresh = _load_conf(args.conf, args.conf_file)
    model = None
    cap = None
    static_img: np.ndarray | None = None

    if not args.demo_sim:
        from ultralytics import YOLO

        if not args.weights.exists():
            print(f"ERROR: Model weights not found at {args.weights}. Train first or use --demo-sim.")
            return 1
        model = YOLO(str(args.weights))

        src_str = str(args.source)
        if src_str.isdigit():
            cap = cv2.VideoCapture(int(src_str))
            if not cap.isOpened():
                print(f"ERROR: Could not open camera index {src_str}.")
                return 1
        else:
            src_path = Path(src_str)
            if not src_path.exists():
                print(f"ERROR: Source not found: {src_path}")
                return 1
            if src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                static_img = cv2.imread(str(src_path))
                if static_img is None:
                    print(f"ERROR: Failed to read image: {src_path}")
                    return 1
            else:
                cap = cv2.VideoCapture(str(src_path))
                if not cap.isOpened():
                    print(f"ERROR: Failed to open video: {src_path}")
                    return 1

    world = OtherworldRenderer(world=args.world, custom_path=args.custom_world)
    vfx = RiftVFXRenderer()
    state_machine: RiftStateMachine | None = None
    writer: cv2.VideoWriter | None = None
    gif_frames: list[np.ndarray] = []
    show_debug = args.debug

    win_name = "RiftWeaver - Dimensional Rift AR"
    t0 = time.perf_counter()
    frame_idx = 0
    last_t = t0
    fps = 30.0

    try:
        while True:
            switch_world = None
            if args.demo_sim:
                if frame_idx >= args.sim_frames:
                    break
                frame, dets, switch_world = _scripted_sim_frame(frame_idx, args.sim_frames, 960, 540)
                if switch_world is not None:
                    world.set_world(switch_world)
            elif static_img is not None:
                if frame_idx > 0 and args.headless:
                    break
                frame = static_img.copy()
                dets = []
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if str(args.source).isdigit():
                    frame = cv2.flip(frame, 1)
                dets = []

            h, w = frame.shape[:2]
            if state_machine is None:
                state_machine = RiftStateMachine(w, h)

            if not args.demo_sim and model is not None:
                res = model.predict(source=frame, conf=conf_thresh, verbose=False)
                if res and res[0].boxes is not None:
                    r0 = res[0]
                    for box, c_val, cls_val in zip(
                        r0.boxes.xyxy.cpu().numpy(),
                        r0.boxes.conf.cpu().numpy(),
                        r0.boxes.cls.cpu().numpy(),
                    ):
                        dets.append(
                            Detection(
                                cls_id=int(cls_val),
                                conf=float(c_val),
                                x1=float(box[0]),
                                y1=float(box[1]),
                                x2=float(box[2]),
                                y2=float(box[3]),
                            )
                        )

            now = time.perf_counter()
            dt = max(1e-4, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            fps = 0.85 * fps + 0.15 * min(120.0, inst_fps)
            sim_t = (frame_idx / 24.0) if args.demo_sim else (now - t0)

            state = state_machine.update(dets)
            rendered = vfx.render(frame, state, world, sim_t, fps, conf_thresh, show_debug=show_debug)

            if args.save_keyframe_dir is not None and args.demo_sim:
                args.save_keyframe_dir.mkdir(parents=True, exist_ok=True)
                p_frac = frame_idx / max(1, args.sim_frames - 1)
                if frame_idx == int(0.12 * args.sim_frames):
                    cv2.imwrite(str(args.save_keyframe_dir / "frame_anchor.png"), rendered)
                elif frame_idx == int(0.42 * args.sim_frames):
                    cv2.imwrite(str(args.save_keyframe_dir / "frame_rift_celestial.png"), rendered)
                elif frame_idx == int(0.72 * args.sim_frames):
                    cv2.imwrite(str(args.save_keyframe_dir / "frame_rift_nebula.png"), rendered)

            if args.save_video is not None:
                if writer is None:
                    args.save_video.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(args.save_video), fourcc, 24.0, (w, h))
                writer.write(rendered)

            if args.save_gif is not None and frame_idx % 2 == 0:
                gif_frames.append(rendered.copy())

            if not args.headless:
                cv2.imshow(win_name, rendered)
                wait_ms = 25 if static_img is not None else 1
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("w"), ord("W")):
                    world.toggle_world()
                elif key in (ord("d"), ord("D")):
                    show_debug = not show_debug

            frame_idx += 1
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        world.close()
        if not args.headless:
            cv2.destroyAllWindows()

    if args.save_gif is not None and gif_frames:
        _save_gif(gif_frames, args.save_gif, fps=10, target_w=720)

    print(f"Processed {frame_idx} frames (avg display FPS ~ {fps:.1f}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
