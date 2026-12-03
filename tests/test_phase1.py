"""Phase 1 unit tests: OpenCV affine bbox/mask geometry, dedup, and COCO validation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from collect_and_annotate import (
    compute_dhash,
    compute_sha256,
    hamming_distance,
    map_label_to_category_id,
    validate_coco_json,
)
from dataset import (
    GeometryTransformPipeline,
    TransformConfig,
    build_affine_matrix,
    build_letterbox_matrix,
    transform_bboxes_affine,
    transform_masks_affine,
)


def test_horizontal_flip_bbox_exact() -> None:
    """Horizontal flip across W=200 must map [20, 30, 50, 40] -> [130, 30, 50, 40]."""
    mat = build_affine_matrix(width=200, height=100, hflip=True)
    boxes, labels, _ = transform_bboxes_affine(
        bboxes=[[20.0, 30.0, 50.0, 40.0]],
        matrix_3x3=mat,
        out_w=200,
        out_h=100,
        labels=[1],
    )
    assert len(boxes) == 1
    assert labels == [1]
    assert np.allclose(boxes[0], [130.0, 30.0, 50.0, 40.0], atol=1e-4)


def test_rotation_90_bbox_and_mask_alignment() -> None:
    """90-degree rotation around center of 100x100 image keeps mask & bbox aligned."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Box [10, 20, 30, 10] -> x in [10..40), y in [20..30)
    mask[20:30, 10:40] = 1
    bbox = [10.0, 20.0, 30.0, 10.0]

    mat = build_affine_matrix(width=100, height=100, angle_deg=90.0)
    boxes, _, _ = transform_bboxes_affine(
        bboxes=[bbox],
        matrix_3x3=mat,
        out_w=100,
        out_h=100,
        labels=[0],
    )
    warped_masks = transform_masks_affine([mask], mat, out_w=100, out_h=100)

    assert len(boxes) == 1
    bx, by, bw, bh = boxes[0]
    ys, xs = np.where(warped_masks[0] > 0)
    assert len(xs) > 0
    # Every active mask pixel must fall within the transformed bounding box (1px tolerance)
    assert xs.min() >= bx - 1.5
    assert xs.max() <= bx + bw + 1.5
    assert ys.min() >= by - 1.5
    assert ys.max() <= by + bh + 1.5


def test_letterbox_bbox_scaling() -> None:
    """Letterboxing 400x200 -> 200x200 scales by 0.5 and pads y by 50."""
    mat = build_letterbox_matrix(src_w=400, src_h=200, dst_w=200, dst_h=200)
    boxes, _, _ = transform_bboxes_affine(
        bboxes=[[40.0, 20.0, 100.0, 80.0]],
        matrix_3x3=mat,
        out_w=200,
        out_h=200,
    )
    assert np.allclose(boxes[0], [20.0, 60.0, 50.0, 40.0], atol=1e-4)


def test_pipeline_keeps_boxes_within_bounds() -> None:
    """Random affine pipeline must keep all output boxes strictly inside image bounds."""
    img = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    pipeline = GeometryTransformPipeline(
        TransformConfig(output_size=(512, 512), letterbox=True, augment=True)
    )
    out = pipeline(
        img,
        bboxes=[[100.0, 80.0, 220.0, 180.0], [5.0, 5.0, 40.0, 40.0]],
        labels=[0, 1],
    )
    assert out["image"].shape == (512, 512, 3)
    for x, y, w, h in out["bboxes"]:
        assert 0.0 <= x <= 512.0
        assert 0.0 <= y <= 512.0
        assert w > 0.0 and h > 0.0
        assert x + w <= 512.0 + 1e-4
        assert y + h <= 512.0 + 1e-4


def test_dedup_hashing() -> None:
    """SHA-256 distinguishes byte edits; dHash matches identical/slightly blurred images."""
    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(img1, (10, 10), (70, 80), (255, 255, 255), -1)
    img2 = cv2.GaussianBlur(img1, (3, 3), 0)

    assert compute_sha256(img1.tobytes()) != compute_sha256(img2.tobytes())
    h1 = compute_dhash(img1)
    h2 = compute_dhash(img2)
    assert hamming_distance(h1, h2) <= 5


def test_label_mapping() -> None:
    """Canonical category mapping handles Grounding DINO phrases cleanly."""
    assert map_label_to_category_id("industrial robotic arm") == 1
    assert map_label_to_category_id("robotic gripper") == 2
    assert map_label_to_category_id("conveyor belt") == 3
    assert map_label_to_category_id("unrelated sky") is None


def test_coco_validation_passes_and_catches_bad_bbox(tmp_path: Path) -> None:
    """validate_coco_json accepts valid schema and rejects out-of-bounds boxes."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    img_path = images_dir / "sample.jpg"
    img = np.full((200, 300, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)

    valid_coco = {
        "info": {"description": "test"},
        "licenses": [{"id": 1, "name": "CC0", "url": ""}],
        "categories": [{"id": 1, "name": "industrial robotic arm", "supercategory": "robotics"}],
        "images": [{"id": 1, "file_name": "sample.jpg", "width": 300, "height": 200}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 20.0, 100.0, 80.0],
                "area": 8000.0,
                "iscrowd": 0,
                "segmentation": [],
            }
        ],
    }
    coco_path = tmp_path / "instances.json"
    coco_path.write_text(json.dumps(valid_coco), encoding="utf-8")

    report = validate_coco_json(coco_path, images_dir)
    assert report["valid"] is True
    assert report["num_annotations"] == 1

    # Corrupt bbox out of bounds
    valid_coco["annotations"][0]["bbox"] = [250.0, 20.0, 100.0, 80.0]
    coco_path.write_text(json.dumps(valid_coco), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds image bounds"):
        validate_coco_json(coco_path, images_dir)
