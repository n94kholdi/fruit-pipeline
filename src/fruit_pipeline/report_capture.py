"""Persist per-detection model output for scheduled/interval "general report" runs.

Each processed frame gets a folder under one stable tree per camera::

    <root>/<camera_id>/<YYYY-MM-DD>/<HHMMSS_ffffff>_<frame_label>/
        fruit_0001.jpg        # model crop, mask applied, box + scores drawn
        fruit_0001_mask.png   # optional, binary mask crop
        frame.json            # model output for every detection in this frame
    <root>/<camera_id>/<YYYY-MM-DD>/detections.jsonl   # append-only frame index

The layout is deliberately per-camera (not per dashboard job) so repeated
5-minute report runs for the same camera land in the same tree and can be
inspected or shipped as model logs. Writes are best-effort: a capture failure
must never kill the report run, so callers log and continue.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2
import numpy as np

from fruit_pipeline.segmentation.sam import FruitInstance

logger = logging.getLogger(__name__)

_LOG_LOCK = threading.Lock()


def safe_folder_name(value: str) -> str:
    """Keep camera/frame names usable as directory names without rejecting them."""
    cleaned = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in value
    ).strip("._")
    return cleaned or "unknown"


def capture_detections(
    root: str | Path,
    camera_id: str,
    image_bgr: np.ndarray,
    instances: Iterable[FruitInstance],
    *,
    frame_info: Mapping[str, Any],
    measurements: Mapping[int, Any] | None = None,
    frame_label: str | None = None,
    timestamp: datetime | None = None,
    jpeg_quality: int = 92,
    max_crops: int | None = None,
    save_masks: bool = False,
    keep_last: int | None = None,
    padding_ratio: float = 0.05,
) -> Path:
    """Write one frame's detection crops plus a JSON record.

    ``image_bgr`` is the frame the instance boxes/masks refer to. Crops are
    written in BGR JPEG. ``frame_info`` carries model/run metadata (inference
    mode, source, frame index, scores). Returns the per-frame directory.
    """
    if keep_last is not None and keep_last < 1:
        raise ValueError("keep_last must be at least 1, or None for no retention limit")

    if keep_last is not None and keep_last < 1:
        raise ValueError("keep_last must be at least 1, or None for no retention limit")

    root = Path(root)
    stamp = timestamp or datetime.now()
    frame_name = safe_folder_name(
        frame_label or f"frame_{int(frame_info.get('frame_index') or 0):06d}"
    )
    frame_dir = (
        root
        / safe_folder_name(camera_id)
        / stamp.strftime("%Y-%m-%d")
        / f"{stamp.strftime('%H%M%S_%f')}_{frame_name}"
    )
    frame_dir.mkdir(parents=True, exist_ok=True)

    measured = measurements or {}
    image_height, image_width = image_bgr.shape[:2]
    detection_records: list[dict[str, Any]] = []
    kept = 0

    for instance in instances:
        if max_crops is not None and kept >= max_crops:
            break
        record, crop, mask_crop = _crop_instance(
            instance,
            image_bgr,
            image_height,
            image_width,
            padding_ratio=padding_ratio,
        )
        if record is None or crop is None:
            continue

        crop_name = f"fruit_{kept + 1:04d}.jpg"
        if not _write_jpeg(frame_dir / crop_name, crop, jpeg_quality):
            continue
        record["crop_file"] = crop_name

        if save_masks and mask_crop is not None:
            mask_name = f"fruit_{kept + 1:04d}_mask.png"
            if cv2.imwrite(str(frame_dir / mask_name), mask_crop.astype(np.uint8) * 255):
                record["mask_file"] = mask_name

        measurement = measured.get(instance.instance_id)
        if measurement is not None and hasattr(measurement, "to_dict"):
            record["size"] = measurement.to_dict()

        detection_records.append(record)
        kept += 1

    payload: dict[str, Any] = {
        "camera_id": camera_id,
        "captured_at": stamp.isoformat(),
        "frame_label": frame_label,
        "image_width": image_width,
        "image_height": image_height,
        "num_detections": len(detection_records),
        "detections": detection_records,
    }
    payload.update(dict(frame_info))
    (frame_dir / "frame.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    log_path = frame_dir.parent / "detections.jsonl"
    index_record = {key: value for key, value in payload.items() if key != "detections"}
    index_record["frame_dir"] = str(frame_dir.relative_to(root))
    index_record["num_detections"] = len(detection_records)
    index_record["detections"] = [
        {
            "fruit_id": item.get("fruit_id"),
            "box": item.get("box"),
            "detector_score": item.get("detector_score"),
            "sam_score": item.get("sam_score"),
            "mask_area": item.get("mask_area"),
            "crop_file": item.get("crop_file"),
        }
        for item in detection_records
    ]
    with _LOG_LOCK:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(index_record) + "\n")
        if keep_last is not None:
            _prune_camera_frames(root, root / safe_folder_name(camera_id), keep_last)

    logger.info(
        "Captured %d detection crop(s) for camera %s into %s",
        len(detection_records),
        camera_id,
        frame_dir,
    )
    return frame_dir


def _prune_camera_frames(root: Path, camera_root: Path, keep_last: int) -> None:
    """Keep only the newest ``keep_last`` captured frames for one camera."""
    if not camera_root.is_dir():
        return

    frame_dirs = sorted(
        (path.parent for path in camera_root.rglob("frame.json")),
        key=lambda path: (path.parent.name, path.name),
    )
    for victim in frame_dirs[:-keep_last]:
        shutil.rmtree(victim, ignore_errors=True)

    _rewrite_jsonl_indexes(root, camera_root)
    _drop_empty_date_dirs(camera_root)


def _rewrite_jsonl_indexes(root: Path, camera_root: Path) -> None:
    """Drop index lines whose frame folder no longer exists."""
    for log_path in camera_root.glob("*/detections.jsonl"):
        kept_lines: list[str] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            frame_dir = record.get("frame_dir")
            if isinstance(frame_dir, str) and (root / frame_dir).is_dir():
                kept_lines.append(json.dumps(record))
        if kept_lines:
            log_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
        else:
            log_path.unlink(missing_ok=True)


def _drop_empty_date_dirs(camera_root: Path) -> None:
    for candidate in camera_root.iterdir():
        if not candidate.is_dir():
            continue
        has_frame = any(candidate.rglob("frame.json"))
        if not has_frame:
            shutil.rmtree(candidate, ignore_errors=True)


def _crop_instance(
    instance: FruitInstance,
    image_bgr: np.ndarray,
    image_height: int,
    image_width: int,
    *,
    padding_ratio: float,
) -> tuple[dict[str, Any] | None, np.ndarray | None, np.ndarray | None]:
    try:
        left, top, right, bottom = (float(value) for value in instance.box)
    except (TypeError, ValueError):
        logger.warning("Skipping detection with an unreadable box: %r", instance.box)
        return None, None, None

    box_width = max(1.0, right - left)
    box_height = max(1.0, bottom - top)
    pad_x = max(2, int(round(box_width * padding_ratio)))
    pad_y = max(2, int(round(box_height * padding_ratio)))
    x1 = max(0, int(np.floor(left)) - pad_x)
    y1 = max(0, int(np.floor(top)) - pad_y)
    x2 = min(image_width, int(np.ceil(right)) + pad_x)
    y2 = min(image_height, int(np.ceil(bottom)) + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None, None, None

    crop = image_bgr[y1:y2, x1:x2].copy()
    mask = np.asarray(instance.mask)
    mask_crop = None
    mask_area = int(mask.sum()) if mask.ndim == 2 else 0

    if mask.ndim == 2 and mask.shape[:2] == (image_height, image_width):
        instance_mask = mask[y1:y2, x1:x2].astype(bool)
        mask_crop = instance_mask.astype(np.uint8)
        # Dim everything outside the model mask, keep the fruit itself intact.
        background = (crop * 0.25).astype(np.uint8)
        crop = np.where(instance_mask[..., None], crop, background).astype(np.uint8)
        contours, _ = cv2.findContours(
            instance_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(crop, contours, -1, (0, 255, 0), 1)

    label = (
        f"id={instance.instance_id} {instance.category_name} "
        f"sam={instance.sam_score:.2f} det={instance.detector_score:.2f}"
    )
    cv2.putText(
        crop,
        label,
        (4, max(12, min(18, crop.shape[0] - 4))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    record = {
        "fruit_id": instance.instance_id,
        "box": [round(value, 2) for value in instance.box],
        "crop_box": [x1, y1, x2, y2],
        "category_name": instance.category_name,
        "detector_score": round(float(instance.detector_score), 4),
        "sam_score": round(float(instance.sam_score), 4),
        "mask_area": mask_area,
    }
    return record, crop, mask_crop


def _write_jpeg(path: Path, image: np.ndarray, quality: int) -> bool:
    quality = int(min(100, max(1, quality)))
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        logger.warning("Could not encode detection crop: %s", path)
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        logger.exception("Could not write detection crop: %s", path)
        return False
    return True
