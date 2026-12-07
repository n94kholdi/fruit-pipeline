"""End-to-end pallet setup, fruit detection, segmentation, and sizing.

The manual pallet provider used here implements the same ``PalletDetector``
interface as the planned learned pallet model.  Replacing it therefore does
not change the fruit or measurement stages.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Callable
from urllib.parse import urlsplit

import cv2
import numpy as np

from fruit_pipeline.camera_calibration.calibration_store import CalibrationStore
from fruit_pipeline.measurement.fruit_measurement import FruitMeasurement
from fruit_pipeline.pallet_geometry.detector import (
    ManualPalletDetector,
    PalletDetector,
    PalletGeometryError,
)
from fruit_pipeline.pipeline import PipelineConfig, load_models, mask_to_polygons, run_pipeline
from fruit_pipeline.report_capture import capture_detections
from fruit_pipeline.sam_only_pipeline import SamOnlyConfig
from fruit_pipeline.sam_only_pipeline import load_models as load_sam_only_models
from fruit_pipeline.sam_only_pipeline import run_sam_only_pipeline
from fruit_pipeline.segmentation.sam import FruitInstance
from fruit_pipeline.segmentation.video_segmentation import (
    VideoFrameTimings,
    VideoSegmentationConfig,
    VideoSegmentationManager,
)
from fruit_pipeline.size_estimation.manual_selection import load_points, select_points
from fruit_pipeline.size_estimation.pipeline import (
    SizeEstimationConfig,
    SizeEstimationPipeline,
    SizeEstimationResult,
    draw_measurement_overlay,
)
from fruit_pipeline.visualization.rendering import draw_overlays

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PALLET_CORNER_LABELS = ("TL", "TR", "BR", "BL")
INPUT_ROTATIONS = ("auto", "none", "clockwise", "counterclockwise", "180")
FrameProcessedCallback = Callable[["FrameResult", np.ndarray, int, int | None], None]


def media_source_stem(source: str | Path) -> str:
    """Return a filesystem-safe stem for either a local path or stream URL."""
    text = str(source)
    if "://" in text:
        candidate = Path(urlsplit(text).path.rstrip("/")).stem
        return candidate if candidate and candidate not in {".", ".."} else "live_stream"
    return Path(text).stem


@dataclass(frozen=True)
class IntegratedPipelineConfig:
    """Sizing config plus exactly one inference backend's config.

    Set ``detection`` (a ``PipelineConfig``) for the original detector +
    box-prompted-SAM pipeline, or ``sam_only`` (a ``SamOnlyConfig``) for the
    detector-free path where SAM's own automatic mask generator proposes and
    segments every instance. Exactly one of the two must be provided --
    ``inference_mode`` reports which.
    """

    sizing: SizeEstimationConfig
    pallet_type: str
    pallet_selection_path: str | Path
    detection: PipelineConfig | None = None
    sam_only: SamOnlyConfig | None = None
    pallet_points_file: str | Path | None = None
    frame_step: int = 10
    max_frames: int | None = None
    max_preview_size: int = 900
    resize_to_calibration: bool = False
    allow_unsafe_resize: bool = False
    input_rotation: str = "auto"
    reuse_pallet_selection: bool = False
    min_pallet_overlap: float = 0.5
    video_segmentation: VideoSegmentationConfig = field(default_factory=VideoSegmentationConfig)
    inference_crop: Path | None = None
    inference_crop_box: tuple[int, int, int, int] | None = None
    # When set, every processed frame writes its model output (per-detection
    # crops, scores, mask area, optional masks) under this tree, one folder per
    # camera. Intended for scheduled "general report" diagnostics.
    detection_crops_dir: Path | None = None
    detection_crops_max_per_frame: int | None = None
    detection_crops_jpeg_quality: int = 92
    detection_crops_save_masks: bool = False
    # Keep only the newest N captured frames per camera; None disables cleanup.
    detection_crops_keep_last: int | None = 5

    def __post_init__(self) -> None:
        if (self.inference_crop is None) != (self.inference_crop_box is None):
            raise ValueError("Inference crop and its frame coordinates must be supplied together")
        if (self.detection is None) == (self.sam_only is None):
            raise ValueError(
                "IntegratedPipelineConfig requires exactly one of 'detection' or 'sam_only'"
            )

    @property
    def inference_mode(self) -> str:
        return "sam_only" if self.sam_only is not None else "detector"

    @property
    def output_dir(self) -> str:
        active = self.sam_only if self.sam_only is not None else self.detection
        return active.output_dir


@dataclass
class FrameResult:
    source_image: str
    frame_index: int | None
    timestamp_ms: float | None
    instances: list[FruitInstance]
    sizing: SizeEstimationResult
    artifact_dir: str
    full_image_num_fruits: int
    used_sam: bool = True
    sam_ms: float = 0.0
    tracking_ms: float = 0.0

    @property
    def num_fruits(self) -> int:
        return len(self.instances)

    def to_dict(self) -> dict[str, object]:
        measurements = {item.fruit_id: item for item in self.sizing.measurements}
        corners_px = [
            [round(float(point[0]), 2), round(float(point[1]), 2)]
            for point in self.sizing.pallet_detection.corners_px
        ]
        height, width = (int(value) for value in self.sizing.calibration.resolution[::-1])
        if self.instances:
            mask_shape = np.asarray(self.instances[0].mask).shape
            if len(mask_shape) == 2:
                height, width = int(mask_shape[0]), int(mask_shape[1])
        frame_id = (
            f"frame_{self.frame_index:06d}"
            if self.frame_index is not None
            else Path(self.source_image).stem
        )
        return {
            "frame_id": frame_id,
            "source_image": self.source_image,
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "image_width": width,
            "image_height": height,
            "num_fruits": self.num_fruits,
            "full_image_num_fruits": self.full_image_num_fruits,
            "num_measured_fruits": len(measurements),
            "measurement_mode": self.sizing.measurement_mode,
            "pallet_type": self.sizing.pallet_detection.pallet_type,
            "pallet_confidence": self.sizing.pallet_detection.confidence,
            "pallet_polygon": corners_px,
            "artifact_dir": self.artifact_dir,
            "used_sam": self.used_sam,
            "sam_ms": round(self.sam_ms, 2),
            "tracking_ms": round(self.tracking_ms, 2),
            "fruits": [
                _fruit_record(
                    instance,
                    measurements.get(instance.instance_id),
                    pallet_corners_px=self.sizing.pallet_detection.corners_px,
                )
                for instance in self.instances
            ],
        }


@dataclass
class MediaResult:
    source: str
    pallet_selection_path: str
    frames: list[FrameResult]

    @property
    def num_fruits(self) -> int:
        """Fruit count for an image, or the sum across sampled video frames."""
        return sum(frame.num_fruits for frame in self.frames)

    @property
    def average_size_mm(self) -> dict[str, float] | None:
        measurements = [
            measurement
            for frame in self.frames
            for measurement in frame.sizing.measurements
        ]
        if not measurements:
            return None
        return {
            "width": float(np.mean([item.width_mm for item in measurements])),
            "length": float(np.mean([item.length_mm for item in measurements])),
            "equivalent_diameter": float(
                np.mean([item.equivalent_diameter_mm for item in measurements])
            ),
        }

    def to_dict(self) -> dict[str, object]:
        pallet_polygon = (
            [
                [round(float(point[0]), 2), round(float(point[1]), 2)]
                for point in self.frames[0].sizing.pallet_detection.corners_px
            ]
            if self.frames
            else []
        )
        return {
            "contract_version": 1,
            "source": self.source,
            "pallet_selection_path": self.pallet_selection_path,
            "pallet_polygon": pallet_polygon,
            "processed_frame_count": len(self.frames),
            "total_fruit_observations": self.num_fruits,
            "average_fruit_size_mm": self.average_size_mm,
            "measurement_mode": (
                self.frames[0].sizing.measurement_mode if self.frames else "calibrated"
            ),
            "frames": [frame.to_dict() for frame in self.frames],
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return destination


def _fruit_record(
    instance: FruitInstance,
    measurement: FruitMeasurement | None,
    *,
    pallet_corners_px: np.ndarray | None = None,
) -> dict[str, object]:
    mask_bool = np.asarray(instance.mask, dtype=bool)
    mask_area = int(mask_bool.sum())
    pallet_overlap: float | None = None
    inside_pallet = True
    if pallet_corners_px is not None and mask_bool.ndim == 2 and mask_area > 0:
        pallet_mask = np.zeros(mask_bool.shape, dtype=np.uint8)
        cv2.fillConvexPoly(pallet_mask, np.round(pallet_corners_px).astype(np.int32), 1)
        overlap = int(np.count_nonzero(mask_bool & pallet_mask.astype(bool))) / mask_area
        pallet_overlap = round(float(overlap), 4)
        inside_pallet = overlap > 0.0
    return {
        "fruit_id": instance.instance_id,
        "box": [round(float(value), 2) for value in instance.box],
        "mask_polygon": mask_to_polygons(mask_bool),
        "mask_area": mask_area,
        "inside_pallet": inside_pallet,
        "pallet_overlap": pallet_overlap,
        "category_name": instance.category_name,
        "detector_score": round(float(instance.detector_score), 4),
        "sam_score": round(float(instance.sam_score), 4),
        "size": measurement.to_dict() if measurement is not None else None,
    }


def draw_pallet_preview(image_bgr: np.ndarray, detector: PalletDetector) -> np.ndarray:
    """Draw the active pallet provider's corners for setup verification."""
    detection = detector.detect(image_bgr)
    if detection is None:
        raise ValueError("No pallet available for preview")
    canvas = image_bgr.copy()
    corners = np.round(detection.corners_px).astype(np.int32)
    cv2.polylines(canvas, [corners], True, (0, 220, 255), 3, cv2.LINE_AA)
    for label, point in zip(PALLET_CORNER_LABELS, corners):
        center = tuple(point)
        cv2.circle(canvas, center, 7, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (center[0] + 9, center[1] - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


class IntegratedFruitSizingPipeline:
    """Run manual pallet setup first, then detection and calibrated sizing."""

    def __init__(
        self,
        config: IntegratedPipelineConfig,
        *,
        pallet_detector: PalletDetector | None = None,
        detector=None,
        sam_predictor=None,
        sam_generator=None,
        model_loader: Callable[[PipelineConfig], tuple[object, object]] = load_models,
        detection_runner: Callable[..., list[FruitInstance]] = run_pipeline,
        sam_only_model_loader: Callable[[SamOnlyConfig], object] = load_sam_only_models,
        sam_only_runner: Callable[..., list[FruitInstance]] = run_sam_only_pipeline,
        frame_processed: FrameProcessedCallback | None = None,
    ) -> None:
        if config.frame_step <= 0:
            raise ValueError("frame_step must be positive")
        if config.max_frames is not None and config.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided")
        if config.max_preview_size <= 0:
            raise ValueError("max_preview_size must be positive")
        if not config.pallet_type:
            raise ValueError("pallet_type cannot be empty")
        if config.input_rotation not in INPUT_ROTATIONS:
            raise ValueError(f"input_rotation must be one of {INPUT_ROTATIONS}")
        if not 0.0 <= config.min_pallet_overlap <= 1.0:
            raise ValueError("min_pallet_overlap must be between 0 and 1")
        self.config = config
        self.pallet_detector = pallet_detector
        self._pallet_detector_injected = pallet_detector is not None
        self.detector = detector
        self.sam_predictor = sam_predictor
        self.sam_generator = sam_generator
        self._model_loader = model_loader
        self._detection_runner = detection_runner
        self._sam_only_model_loader = sam_only_model_loader
        self._sam_only_runner = sam_only_runner
        self._frame_processed = frame_processed
        self._sizing_pipeline: SizeEstimationPipeline | None = None
        self._calibration_resolution: tuple[int, int] | None = None
        self._video_segmentation_manager: VideoSegmentationManager | None = None

    def prepare_pallet(self, image_bgr: np.ndarray) -> PalletDetector:
        """Load or collect pallet corners, validate them, and save a preview.

        This method intentionally runs before model loading.  A dashboard can
        call it as its setup step, then call ``run`` once the user accepts the
        generated preview.
        """
        selection_path = Path(self.config.pallet_selection_path)
        if not self._pallet_detector_injected and not self.config.reuse_pallet_selection:
            self.pallet_detector = None
        if self.pallet_detector is None:
            if self.config.pallet_points_file is not None:
                corners = load_points(self.config.pallet_points_file)
                self.pallet_detector = ManualPalletDetector(
                    corners,
                    self.config.pallet_type,
                    image_resolution=(image_bgr.shape[1], image_bgr.shape[0]),
                )
                self.pallet_detector.save(selection_path)
            elif self.config.reuse_pallet_selection and selection_path.is_file():
                self.pallet_detector = ManualPalletDetector.load(selection_path)
            else:
                corners = select_points(
                    image_bgr,
                    title="Pallet corners: TL, TR, BR, BL",
                    labels=PALLET_CORNER_LABELS,
                    exact_count=4,
                    max_display_size=self.config.max_preview_size,
                )
                self.pallet_detector = ManualPalletDetector(
                    corners,
                    self.config.pallet_type,
                    image_resolution=(image_bgr.shape[1], image_bgr.shape[0]),
                )
                self.pallet_detector.save(selection_path)
        elif isinstance(self.pallet_detector, ManualPalletDetector):
            self.pallet_detector.save(selection_path)

        # detect() validates resolution and any provider-specific constraints.
        detection = self.pallet_detector.detect(image_bgr)
        if detection is None:
            raise PalletGeometryError("No pallet detected during setup")
        if (
            isinstance(self.pallet_detector, ManualPalletDetector)
            and detection.pallet_type != self.config.pallet_type
        ):
            raise PalletGeometryError(
                f"Saved pallet type '{detection.pallet_type}' does not match requested "
                f"'{self.config.pallet_type}'. Provide --pallet-points-file or a different "
                "--pallet-selection to create a new selection."
            )
        preview = draw_pallet_preview(image_bgr, self.pallet_detector)
        preview_path = Path(self.config.pallet_selection_path).with_name(
            f"{Path(self.config.pallet_selection_path).stem}_preview.png"
        )
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(preview_path), preview):
            raise OSError(f"Cannot write pallet preview: {preview_path}")
        self._sizing_pipeline = SizeEstimationPipeline(self.config.sizing, self.pallet_detector)
        logger.info(
            "Pallet setup ready: %s (preview: %s)",
            self.config.pallet_selection_path,
            preview_path,
        )
        return self.pallet_detector

    def run(self, source: str | Path) -> MediaResult:
        source_text = str(source)
        source_path = Path(source_text)
        if "://" not in source_text and source_path.suffix.lower() in IMAGE_EXTENSIONS:
            return self.run_image(source_path)
        return self.run_video(source_text)

    def run_image(self, image_path: str | Path) -> MediaResult:
        path = Path(image_path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        original_shape = image.shape[:2]
        image = self._normalize_frame(image)
        processing_path = path
        if image.shape[:2] != original_shape:
            input_dir = Path(self.config.output_dir) / "normalized_inputs"
            input_dir.mkdir(parents=True, exist_ok=True)
            processing_path = input_dir / f"{path.stem}.png"
            if not cv2.imwrite(str(processing_path), image):
                raise OSError(f"Cannot write normalized input: {processing_path}")
        else:
            output_root = Path(self.config.output_dir).resolve()
            try:
                path.resolve().relative_to(output_root)
            except ValueError:
                input_dir = output_root / "normalized_inputs"
                input_dir.mkdir(parents=True, exist_ok=True)
                processing_path = input_dir / path.name
                if not cv2.imwrite(str(processing_path), image):
                    raise OSError(f"Cannot write normalized input: {processing_path}")
        self.prepare_pallet(image)
        self._ensure_models(str(processing_path))
        crop_instances = None
        # Inference uses the shared crop, while calibration and report overlays
        # still use the coordinates of the original camera frame.
        if self.config.inference_crop is not None and self.config.inference_crop_box is not None:
            x1, y1, x2, y2 = self.config.inference_crop_box
            height, width = image.shape[:2]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("Inference crop coordinates must be inside the sizing frame")
            crop_instances = []
            for instance in self._discover_instances(self.config.inference_crop, Path(self.config.output_dir)):
                full_mask = np.zeros((height, width), dtype=bool)
                full_mask[y1:y2, x1:x2] = instance.mask
                left, top, right, bottom = instance.box
                crop_instances.append(replace(
                    instance,
                    box=[left + x1, top + y1, right + x1, bottom + y1],
                    mask=full_mask,
                ))
        frame = self._process_frame(
            image,
            processing_path,
            None,
            None,
            Path(self.config.output_dir),
            full_image_instances=crop_instances,
        )
        self._notify_frame(frame, image, 1, 1)
        result = MediaResult(str(path), str(self.config.pallet_selection_path), [frame])
        result.save(Path(self.config.output_dir) / f"{path.stem}_summary.json")
        return result

    def run_video(self, video_path: str | Path) -> MediaResult:
        source = str(video_path)
        is_live_stream = "://" in source
        stem = media_source_stem(source)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video or stream: {source}")

        frames: list[FrameResult] = []
        interval_mode = self.config.video_segmentation.static_mask_refresh_seconds is not None
        self._video_segmentation_manager = VideoSegmentationManager(self.config.video_segmentation)
        try:
            ok, first_frame = capture.read()
            if not ok or first_frame is None:
                raise ValueError(f"Video or stream contains no readable frames: {source}")
            self.prepare_pallet(self._normalize_frame(first_frame))
            self._ensure_models(source)

            raw_frame_count_value = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            raw_frame_count = (
                int(raw_frame_count_value)
                if np.isfinite(raw_frame_count_value) and raw_frame_count_value > 0
                else 0
            )
            total_sampled_frames = (
                (raw_frame_count + self.config.frame_step - 1) // self.config.frame_step
                if raw_frame_count > 0
                else None
            )
            if total_sampled_frames is not None and self.config.max_frames is not None:
                total_sampled_frames = min(total_sampled_frames, self.config.max_frames)
            if interval_mode:
                # Interval results count SAM refreshes, not the lightweight
                # previews that reuse the preceding masks.
                total_sampled_frames = None

            frame_index = 0
            frame = first_frame
            ok = True
            stream_started = monotonic()
            last_interval_result: FrameResult | None = None
            while ok:
                if frame_index % self.config.frame_step == 0:
                    processing_frame = self._normalize_frame(frame)
                    timestamp_ms = _finite_float_or_none(capture.get(cv2.CAP_PROP_POS_MSEC))
                    scheduler_seconds = (
                        monotonic() - stream_started
                        if is_live_stream
                        else (timestamp_ms or 0.0) / 1000.0
                    )
                    artifact_dir = (
                        Path(self.config.output_dir)
                        / "frames"
                        / f"frame_{frame_index:06d}"
                    )
                    frame_path = artifact_dir / f"{stem}_frame_{frame_index:06d}.jpg"

                    def discover_current_frame() -> list[FruitInstance]:
                        artifact_dir.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(frame_path), processing_frame):
                            raise OSError(f"Cannot write sampled frame: {frame_path}")
                        return self._discover_instances(frame_path, artifact_dir)

                    # Preserve the legacy artifact contract. Interval mode only
                    # writes a frame when the manager actually requests SAM.
                    if not interval_mode:
                        artifact_dir.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(frame_path), processing_frame):
                            raise OSError(f"Cannot write sampled frame: {frame_path}")
                    full_image_instances, frame_timings = self._video_segmentation_manager.process(
                        processing_frame,
                        run_sam=(
                            discover_current_frame
                            if interval_mode
                            else lambda: self._discover_instances(frame_path, artifact_dir)
                        ),
                        timestamp_seconds=scheduler_seconds,
                    )
                    if interval_mode and not frame_timings.used_sam:
                        if last_interval_result is None:
                            raise RuntimeError("Static SAM result is unavailable before the first SAM run")
                        preview_result = replace(
                            last_interval_result,
                            frame_index=frame_index,
                            timestamp_ms=timestamp_ms,
                            sizing=replace(last_interval_result.sizing, debug_overlay=None),
                            used_sam=False,
                            sam_ms=0.0,
                            tracking_ms=0.0,
                        )
                        self._notify_frame(
                            preview_result,
                            self._render_interval_preview(
                                processing_frame,
                                last_interval_result,
                            ),
                            len(frames),
                            None,
                        )
                        ok, frame = capture.read()
                        frame_index += 1
                        continue
                    frame_result = self._process_frame(
                        processing_frame,
                        frame_path,
                        frame_index,
                        timestamp_ms,
                        artifact_dir,
                        full_image_instances=full_image_instances,
                        frame_timings=frame_timings,
                    )
                    if not interval_mode or frame_result.used_sam:
                        frames.append(frame_result)
                    if interval_mode:
                        last_interval_result = frame_result
                    self._notify_frame(
                        frame_result,
                        (
                            self._render_interval_preview(processing_frame, frame_result)
                            if interval_mode
                            else processing_frame
                        ),
                        len(frames),
                        total_sampled_frames,
                    )
                    if self.config.max_frames is not None and len(frames) >= self.config.max_frames:
                        break
                ok, frame = capture.read()
                frame_index += 1
        finally:
            capture.release()

        result = MediaResult(source, str(self.config.pallet_selection_path), frames)
        result.save(Path(self.config.output_dir) / f"{stem}_summary.json")
        return result

    @staticmethod
    def _render_interval_preview(
        current_frame: np.ndarray,
        sam_result: FrameResult,
    ) -> np.ndarray:
        """Render the latest SAM result over the current, changing video frame."""
        if sam_result.sizing.debug_overlay is not None:
            return draw_measurement_overlay(
                current_frame,
                sam_result.sizing.pallet_detection,
                sam_result.instances,
                sam_result.sizing.measurements,
            )
        return draw_overlays(current_frame, sam_result.instances)

    def _notify_frame(
        self,
        result: FrameResult,
        source_frame: np.ndarray,
        processed_frame_count: int,
        total_sampled_frames: int | None,
    ) -> None:
        if self._frame_processed is None:
            return
        preview = result.sizing.debug_overlay
        try:
            self._frame_processed(
                result,
                preview if preview is not None else source_frame,
                processed_frame_count,
                total_sampled_frames,
            )
        except Exception:
            logger.exception("Could not publish live preview for processed frame")

    def _normalize_frame(self, image_bgr: np.ndarray) -> np.ndarray:
        if not self.config.resize_to_calibration:
            return image_bgr
        if self._calibration_resolution is None:
            calibration = CalibrationStore(self.config.sizing.calibration_dir).load(
                self.config.sizing.camera_id,
                self.config.sizing.camera_group,
            )
            self._calibration_resolution = calibration.resolution
        normalized, applied_rotation = normalize_to_resolution(
            image_bgr,
            self._calibration_resolution,
            rotation=self.config.input_rotation,
            allow_aspect_mismatch=self.config.allow_unsafe_resize,
        )
        if normalized is not image_bgr:
            logger.warning(
                "Temporary input normalization: %dx%d -> %dx%d (rotation=%s)",
                image_bgr.shape[1],
                image_bgr.shape[0],
                normalized.shape[1],
                normalized.shape[0],
                applied_rotation,
            )
        return normalized

    def _ensure_models(self, image_path: str) -> None:
        if self.config.inference_mode == "sam_only":
            if self.sam_generator is None:
                model_config = replace(self.config.sam_only, image_path=image_path)
                self.sam_generator = self._sam_only_model_loader(model_config)
        elif self.detector is None or self.sam_predictor is None:
            model_config = replace(self.config.detection, image_path=image_path)
            self.detector, self.sam_predictor = self._model_loader(model_config)

    def _discover_instances(self, image_path: Path, artifact_dir: Path) -> list[FruitInstance]:
        """Run the configured backend (SAM-only or detector+SAM) on one image.

        This is the only place that actually calls SAM to *discover* new
        instances; video mode gates calls to it through
        ``VideoSegmentationManager`` so it does not run on every frame.
        """
        if self.config.inference_mode == "sam_only":
            inference_config = replace(
                self.config.sam_only,
                image_path=str(image_path),
                output_dir=str(artifact_dir),
            )
            return self._sam_only_runner(inference_config, generator=self.sam_generator)
        detection_config = replace(
            self.config.detection,
            image_path=str(image_path),
            output_dir=str(artifact_dir),
        )
        return self._detection_runner(
            detection_config,
            detector=self.detector,
            sam_predictor=self.sam_predictor,
        )

    def _process_frame(
        self,
        image_bgr: np.ndarray,
        image_path: Path,
        frame_index: int | None,
        timestamp_ms: float | None,
        artifact_dir: Path,
        *,
        full_image_instances: list[FruitInstance] | None = None,
        frame_timings: VideoFrameTimings | None = None,
    ) -> FrameResult:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if full_image_instances is None:
            full_image_instances = self._discover_instances(image_path, artifact_dir)
        pallet_detection = self.pallet_detector.detect(image_bgr)
        if pallet_detection is None:
            raise PalletGeometryError("No pallet detected while filtering fruit")
        instances = filter_instances_to_pallet(
            full_image_instances,
            pallet_detection.corners_px,
            min_overlap=self.config.min_pallet_overlap,
        )
        logger.info(
            "Pallet-region filter kept %d/%d fruit(s) (minimum mask overlap %.2f)",
            len(instances),
            len(full_image_instances),
            self.config.min_pallet_overlap,
        )
        if self._sizing_pipeline is None:
            raise RuntimeError("Pallet setup must complete before frame processing")
        sizing_result = self._sizing_pipeline.run(image_bgr, instances)
        sizing_result.save(artifact_dir, image_path.stem)
        frame_result = FrameResult(
            source_image=str(image_path),
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            instances=instances,
            sizing=sizing_result,
            artifact_dir=str(artifact_dir),
            full_image_num_fruits=len(full_image_instances),
            used_sam=frame_timings.used_sam if frame_timings is not None else True,
            sam_ms=frame_timings.sam_ms if frame_timings is not None else 0.0,
            tracking_ms=frame_timings.tracking_ms if frame_timings is not None else 0.0,
        )
        result_path = artifact_dir / f"{image_path.stem}_result.json"
        result_path.write_text(json.dumps(frame_result.to_dict(), indent=2) + "\n", encoding="utf-8")
        self._capture_frame_detections(frame_result, image_bgr, image_path)
        logger.info(
            "%s: detected %d fruit(s), measured %d",
            image_path.name,
            frame_result.num_fruits,
            len(sizing_result.measurements),
        )
        return frame_result

    def _capture_frame_detections(
        self,
        frame_result: FrameResult,
        image_bgr: np.ndarray,
        image_path: Path,
    ) -> None:
        """Best-effort per-detection crop/log capture for report diagnostics."""
        root = self.config.detection_crops_dir
        if root is None:
            return
        frame_label = (
            f"frame_{frame_result.frame_index:06d}"
            if frame_result.frame_index is not None
            else image_path.stem
        )
        model_info: dict[str, object] = {
            "inference_mode": self.config.inference_mode,
            "source_image": frame_result.source_image,
            "frame_index": frame_result.frame_index,
            "timestamp_ms": frame_result.timestamp_ms,
            "used_sam": frame_result.used_sam,
            "sam_ms": round(frame_result.sam_ms, 2),
            "tracking_ms": round(frame_result.tracking_ms, 2),
            "full_image_num_fruits": frame_result.full_image_num_fruits,
            "pallet_type": frame_result.sizing.pallet_detection.pallet_type,
            "pallet_confidence": frame_result.sizing.pallet_detection.confidence,
        }
        if self.config.sam_only is not None:
            model_info["sam_checkpoint"] = self.config.sam_only.sam_checkpoint
            model_info["sam_model_type"] = self.config.sam_only.sam_model_type
        elif self.config.detection is not None:
            model_info["detector_weights"] = self.config.detection.detector_weights
        measurements = {item.fruit_id: item for item in frame_result.sizing.measurements}
        try:
            capture_detections(
                root,
                self.config.sizing.camera_id,
                image_bgr,
                frame_result.instances,
                frame_info=model_info,
                measurements=measurements,
                frame_label=frame_label,
                timestamp=datetime.now(),
                jpeg_quality=self.config.detection_crops_jpeg_quality,
                max_crops=self.config.detection_crops_max_per_frame,
                save_masks=self.config.detection_crops_save_masks,
                keep_last=self.config.detection_crops_keep_last,
            )
        except Exception:
            logger.exception(
                "Could not capture detection crops for camera %s (frame %s)",
                self.config.sizing.camera_id,
                frame_label,
            )


def _finite_float_or_none(value: float) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def filter_instances_to_pallet(
    instances: list[FruitInstance],
    corners_px: np.ndarray,
    *,
    min_overlap: float = 0.5,
) -> list[FruitInstance]:
    """Keep fruit whose mask area lies sufficiently inside the pallet polygon."""
    if not 0.0 <= min_overlap <= 1.0:
        raise ValueError("min_overlap must be between 0 and 1")
    if not instances:
        return []
    image_shape = np.asarray(instances[0].mask).shape
    if len(image_shape) != 2:
        raise ValueError("Fruit masks must be two-dimensional")
    pallet_mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillConvexPoly(pallet_mask, np.round(corners_px).astype(np.int32), 1)
    pallet_region = pallet_mask.astype(bool)

    kept: list[FruitInstance] = []
    for instance in instances:
        mask = np.asarray(instance.mask, dtype=bool)
        if mask.shape != image_shape:
            raise ValueError("All fruit masks must have the same image shape")
        area = int(mask.sum())
        if area == 0:
            continue
        overlap = int(np.count_nonzero(mask & pallet_region)) / area
        if overlap >= min_overlap:
            kept.append(instance)
    return kept


def normalize_to_resolution(
    image_bgr: np.ndarray,
    target_resolution: tuple[int, int],
    *,
    rotation: str = "auto",
    aspect_tolerance: float = 0.01,
    allow_aspect_mismatch: bool = False,
) -> tuple[np.ndarray, str]:
    """Rotate and resize an image to a calibration resolution without stretching.

    ``target_resolution`` is ``(width, height)``. Auto rotation chooses a
    clockwise quarter-turn only when it makes the source aspect ratio closer
    to the target. Use an explicit direction when camera orientation metadata
    is unavailable or auto chooses the wrong physical orientation.
    """
    if rotation not in INPUT_ROTATIONS:
        raise ValueError(f"rotation must be one of {INPUT_ROTATIONS}")
    target_width, target_height = (int(value) for value in target_resolution)
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_resolution must contain positive dimensions")
    if image_bgr.ndim < 2:
        raise ValueError("image must have at least two dimensions")

    source_height, source_width = image_bgr.shape[:2]
    if (source_width, source_height) == (target_width, target_height) and rotation in {
        "auto",
        "none",
    }:
        return image_bgr, "none"

    applied_rotation = rotation
    if rotation == "auto":
        target_aspect = target_width / target_height
        direct_error = abs(source_width / source_height - target_aspect)
        rotated_error = abs(source_height / source_width - target_aspect)
        applied_rotation = "clockwise" if rotated_error < direct_error else "none"

    rotation_codes = {
        "clockwise": cv2.ROTATE_90_CLOCKWISE,
        "counterclockwise": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "180": cv2.ROTATE_180,
    }
    oriented = (
        cv2.rotate(image_bgr, rotation_codes[applied_rotation])
        if applied_rotation in rotation_codes
        else image_bgr
    )
    oriented_height, oriented_width = oriented.shape[:2]
    source_aspect = oriented_width / oriented_height
    target_aspect = target_width / target_height
    relative_aspect_error = abs(source_aspect - target_aspect) / target_aspect
    if relative_aspect_error > aspect_tolerance and not allow_aspect_mismatch:
        raise ValueError(
            f"Cannot safely resize {source_width}x{source_height} to calibration resolution "
            f"{target_width}x{target_height}: aspect ratios differ after rotation "
            f"'{applied_rotation}'. Cropping or stretching would invalidate measurements."
        )
    if relative_aspect_error > aspect_tolerance:
        logger.warning(
            "Unsafe testing resize is stretching aspect ratio from %.4f to %.4f; "
            "physical measurements are invalid",
            source_aspect,
            target_aspect,
        )
    if (oriented_width, oriented_height) == (target_width, target_height):
        return oriented, applied_rotation
    interpolation = (
        cv2.INTER_AREA
        if oriented_width > target_width or oriented_height > target_height
        else cv2.INTER_LINEAR
    )
    return (
        cv2.resize(oriented, (target_width, target_height), interpolation=interpolation),
        applied_rotation,
    )
