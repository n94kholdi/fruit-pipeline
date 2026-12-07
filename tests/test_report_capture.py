import json
from datetime import datetime

import cv2
import numpy as np

from fruit_pipeline.report_capture import capture_detections, safe_folder_name
from fruit_pipeline.segmentation.sam import FruitInstance


def _instance(instance_id: int, box, mask, score: float = 0.9) -> FruitInstance:
    return FruitInstance(
        instance_id=instance_id,
        box=box,
        detector_score=score,
        category_name="fruit",
        sam_score=0.8,
        mask=mask,
    )


def _image() -> np.ndarray:
    image = np.full((100, 120, 3), 40, np.uint8)
    image[20:50, 30:60] = 200
    return image


def test_capture_detections_writes_per_camera_frame_and_jsonl(tmp_path):
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:50, 30:60] = True
    instance = _instance(7, [30, 20, 60, 50], mask)

    class Measurement:
        def to_dict(self):
            return {"width_mm": 42.0}

    frame_dir = capture_detections(
        tmp_path / "captures",
        "cam-01",
        image,
        [instance],
        frame_info={"frame_index": 3, "inference_mode": "sam_only"},
        measurements={7: Measurement()},
        frame_label="frame_000003",
        timestamp=datetime(2026, 12, 6, 10, 5, 0, 123456),
    )

    assert frame_dir.is_dir()
    assert frame_dir.parent.name == "2026-12-06"
    assert frame_dir.name.endswith("_frame_000003")
    assert (frame_dir / "fruit_0001.jpg").is_file()

    payload = json.loads((frame_dir / "frame.json").read_text(encoding="utf-8"))
    assert payload["camera_id"] == "cam-01"
    assert payload["frame_index"] == 3
    assert payload["inference_mode"] == "sam_only"
    assert payload["num_detections"] == 1
    detection = payload["detections"][0]
    assert detection["fruit_id"] == 7
    assert detection["sam_score"] == 0.8
    assert detection["detector_score"] == 0.9
    assert detection["mask_area"] == 900
    assert detection["size"] == {"width_mm": 42.0}
    assert detection["crop_file"] == "fruit_0001.jpg"

    log_lines = (frame_dir.parent / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    logged = json.loads(log_lines[0])
    assert logged["camera_id"] == "cam-01"
    assert logged["num_detections"] == 1
    assert logged["detections"][0]["fruit_id"] == 7
    assert "detections" in logged


def test_capture_detections_respects_cap_and_optional_masks(tmp_path):
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:50, 30:60] = True
    instances = [_instance(index, [30, 20, 60, 50], mask) for index in range(1, 4)]

    frame_dir = capture_detections(
        tmp_path / "captures",
        "cam-01",
        image,
        instances,
        frame_info={"frame_index": 0},
        max_crops=2,
        save_masks=True,
    )

    payload = json.loads((frame_dir / "frame.json").read_text(encoding="utf-8"))
    assert payload["num_detections"] == 2
    assert (frame_dir / "fruit_0001_mask.png").is_file()
    assert not (frame_dir / "fruit_0003.jpg").exists()
    saved = cv2.imread(str(frame_dir / "fruit_0001.jpg"))
    assert saved is not None


def test_capture_keeps_only_the_last_n_frames_per_camera(tmp_path):
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:50, 30:60] = True
    instance = _instance(1, [30, 20, 60, 50], mask)
    root = tmp_path / "captures"

    for index in range(7):
        capture_detections(
            root,
            "cam-01",
            image,
            [instance],
            frame_info={"frame_index": index},
            frame_label=f"frame_{index:06d}",
            timestamp=datetime(2026, 12, 6, 10, 5, index, 0),
            keep_last=5,
        )

    camera_root = root / "cam-01"
    frame_dirs = sorted(path.parent for path in camera_root.rglob("frame.json"))
    assert len(frame_dirs) == 5
    assert [path.name[-6:] for path in frame_dirs] == [
        "000002",
        "000003",
        "000004",
        "000005",
        "000006",
    ]
    log_path = camera_root / "2026-12-06" / "detections.jsonl"
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 5


def test_capture_removes_empty_date_folders_after_retention(tmp_path):
    image = _image()
    instance = _instance(1, [30, 20, 60, 50], np.zeros(image.shape[:2], dtype=bool))
    root = tmp_path / "captures"

    for day in (5, 6):
        capture_detections(
            root,
            "cam-01",
            image,
            [instance],
            frame_info={"frame_index": day},
            timestamp=datetime(2026, 12, day, 10, 0, 0),
            keep_last=1,
        )

    camera_root = root / "cam-01"
    assert sorted(path.name for path in camera_root.iterdir()) == ["2026-12-06"]
    assert not (camera_root / "2026-12-05").exists()


def test_capture_rejects_invalid_retention_limit(tmp_path):
    image = _image()
    try:
        capture_detections(
            tmp_path / "captures",
            "cam-01",
            image,
            [],
            frame_info={"frame_index": 0},
            keep_last=0,
        )
    except ValueError as exc:
        assert "keep_last" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("keep_last=0 must be rejected")


def test_safe_folder_name_keeps_plain_names_and_sanitizes_paths():
    assert safe_folder_name("cam_01-A") == "cam_01-A"
    assert safe_folder_name("../cam/01") == "cam_01"
    assert safe_folder_name("") == "unknown"
