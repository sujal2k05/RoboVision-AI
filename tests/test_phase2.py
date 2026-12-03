"""Phase 2 unit tests: Dataset/DataLoader, Custom CNN, Loss, Training & TensorBoard."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import create_dataloaders, split_coco_image_ids
from train import (
    EarlyStopping,
    FocalClassBalancedLoss,
    RoboVisionCNN,
    train_model,
)


def _create_synthetic_coco(tmp_path: Path, num_images: int = 8) -> tuple[Path, Path]:
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    categories = [
        {"id": 1, "name": "industrial robotic arm", "supercategory": "robotics"},
        {"id": 2, "name": "robotic gripper", "supercategory": "robotics"},
        {"id": 3, "name": "conveyor belt", "supercategory": "industrial_equipment"},
    ]
    images = []
    annotations = []
    ann_id = 1
    for i in range(1, num_images + 1):
        fname = f"syn_{i:03d}.jpg"
        canvas = np.random.randint(30, 220, size=(240, 320, 3), dtype=np.uint8)
        cv2.imwrite(str(images_dir / fname), canvas)
        images.append({"id": i, "file_name": fname, "width": 320, "height": 240})
        for c_id in (1, 2, 3):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": i,
                    "category_id": c_id,
                    "bbox": [20.0 * c_id, 25.0, 80.0, 70.0],
                    "area": 5600.0,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

    coco_path = tmp_path / "instances.json"
    coco_path.write_text(
        json.dumps(
            {
                "info": {},
                "licenses": [],
                "categories": categories,
                "images": images,
                "annotations": annotations,
            }
        ),
        encoding="utf-8",
    )
    return coco_path, images_dir


def test_image_level_split_no_leakage(tmp_path: Path) -> None:
    """Train and validation image IDs must be strictly disjoint."""
    coco_path, _ = _create_synthetic_coco(tmp_path, num_images=10)
    train_ids, val_ids = split_coco_image_ids(coco_path, val_ratio=0.2, seed=42)
    assert len(train_ids) == 8
    assert len(val_ids) == 2
    assert set(train_ids).isdisjoint(set(val_ids))


def test_cnn_forward_and_backprop() -> None:
    """RoboVisionCNN forward pass and FocalClassBalancedLoss backprop succeed."""
    model = RoboVisionCNN(num_classes=3)
    criterion = FocalClassBalancedLoss(
        class_weights=torch.tensor([1.2, 0.8, 1.0]), gamma=2.0
    )
    x = torch.randn(4, 3, 128, 128)
    y = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    logits = model(x)
    assert logits.shape == (4, 3)

    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum().item() > 0.0 for g in grads)


def test_early_stopping_logic() -> None:
    """EarlyStopping tracks improvement and stops after patience epochs."""
    es = EarlyStopping(patience=2, min_delta=1e-3)
    assert es.step(1.0) is True
    assert es.should_stop is False
    assert es.step(1.0) is False
    assert es.should_stop is False
    assert es.step(1.0) is False
    assert es.should_stop is True


def test_dataloader_and_mini_training_run(tmp_path: Path) -> None:
    """End-to-end 2-epoch training produces checkpoints, metrics JSON, and TB logs."""
    coco_path, images_dir = _create_synthetic_coco(tmp_path, num_images=8)
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=coco_path,
        images_dir=images_dir,
        batch_size=4,
        val_ratio=0.25,
        crop_size=(128, 128),
        seed=42,
    )
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape[1:] == (3, 128, 128)
    assert batch_y.dtype == torch.long
    assert len(train_ds) > 0 and len(val_ds) > 0

    summary = train_model(
        coco_json_path=coco_path,
        images_dir=images_dir,
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
        epochs=2,
        batch_size=4,
        patience=5,
        seed=42,
    )
    assert summary["epochs_completed"] == 2
    assert (tmp_path / "models" / "best_robovision_cnn.pt").exists()
    assert (tmp_path / "models" / "last_robovision_cnn.pt").exists()
    assert (tmp_path / "outputs" / "training_metrics.json").exists()
    tb_events = list((tmp_path / "runs").rglob("events.out.tfevents.*"))
    assert len(tb_events) >= 1
