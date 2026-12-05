#!/usr/bin/env python
"""Run YOLO fruit detection on a video and write an annotated output video.

Only every N-th frame is inferred (default 10). The output video contains the
processed frames and is written at ``source_fps / stride`` by default, so its
duration matches the input.

Examples
--------
    python scripts/detect_video.py --video models/NVR_ch22_main_h264.mp4
    python scripts/detect_video.py --video models/NVR_ch22_main_h264.mp4 \
        --stride 5 --conf 0.3 --out outputs/ch22_detect.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


DEFAULT_MODEL = "models/best_fruit_finetuned.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="Input video path")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"YOLO weights (default: {DEFAULT_MODEL})")
    p.add_argument("--stride", type=int, default=10, help="Run inference every N-th frame (default: 10)")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    p.add_argument("--imgsz", type=int, default=960, help="Inference image size (default: 960)")
    p.add_argument("--fps", type=float, default=None,
                   help="Output FPS override. Default: source_fps / stride")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after this many source frames")
    p.add_argument("--out", default=None, help="Output video path (default: outputs/<name>_detect.mp4)")
    p.add_argument("--device", default=None, help="Inference device, e.g. cpu, 0 (default: auto)")
    p.add_argument("--no-labels", action="store_true", help="Draw boxes only, no labels (less clutter)")
    return p.parse_args(argv)


def default_output(video: Path) -> Path:
    return Path("outputs") / f"{video.stem}_detect.mp4"


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open output video writer: {path}")
    return writer


def draw_boxes(frame: np.ndarray, result, conf: float, labels: bool = True) -> int:
    """Draw boxes/labels on frame in place. Returns number of boxes drawn."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0

    names = result.names
    count = 0
    for xyxy, score, cls in zip(
        boxes.xyxy.cpu().numpy(),
        boxes.conf.cpu().numpy(),
        boxes.cls.cpu().numpy().astype(int),
    ):
        if score < conf:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 3)
        if labels:
            label = f"{names.get(cls, cls)} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            ty = max(y1 - th - 6, 0)
            cv2.rectangle(frame, (x1, ty), (x1 + tw + 6, ty + th + 6), (0, 200, 0), -1)
            cv2.putText(frame, label, (x1 + 3, ty + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    video = Path(args.video)
    if not video.is_file():
        print(f"error: video not found: {video}", file=sys.stderr)
        return 2

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"error: model not found: {model_path}", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"error: cannot open video: {video}", file=sys.stderr)
        return 2

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stride = max(1, args.stride)
    out_fps = args.fps if args.fps and args.fps > 0 else src_fps / stride
    out_path = Path(args.out) if args.out else default_output(video)
    writer = open_writer(out_path, out_fps, (width, height))

    print(f"input : {video} ({width}x{height}, {src_fps:.2f} fps, {total} frames)")
    print(f"model : {model_path}")
    print(f"output: {out_path} ({out_fps:.2f} fps, stride={stride})")

    idx = 0
    processed = 0
    boxes_total = 0
    t0 = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride:
                idx += 1
                continue

            result = model.predict(
                frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )[0]

            n = draw_boxes(frame, result, args.conf, labels=not args.no_labels)
            boxes_total += n
            writer.write(frame)
            processed += 1

            if processed % 10 == 0:
                elapsed = time.time() - t0
                rate = processed / elapsed if elapsed else 0.0
                print(f"  frame {idx}/{total}  processed={processed}  boxes={boxes_total}  {rate:.2f} fps")

            idx += 1
            if args.max_frames is not None and idx >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t0
    print(f"done: {processed} frames processed in {elapsed:.1f}s "
          f"({processed / elapsed:.2f} fps), {boxes_total} boxes total")
    print(f"video: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
