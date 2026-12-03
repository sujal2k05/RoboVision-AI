"""Phase 2: Custom CNN Architecture, Manual PyTorch Training Loop & TensorBoard Tracking.

Defines ``RoboVisionCNN`` completely from scratch (no pretrained backbones),
``FocalClassBalancedLoss`` to handle COCO annotation class imbalance, an
``EarlyStopping`` monitor, and a manual training/validation loop with
``CosineAnnealingLR`` scheduling, checkpointing, and TensorBoard scalar +
augmented image logging.

Task Scope Note:
    ``RoboVisionCNN`` is a **bounding-box crop classifier** trained on object
    crops extracted from Grounding DINO COCO annotations (``industrial robotic arm``,
    ``robotic gripper``, ``conveyor belt``). It does not predict bounding boxes
    directly and is not an object detector.

Usage:
    python train.py --epochs 25 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from dataset import (
    RoboVisionCOCODataset,
    create_dataloaders,
    draw_bboxes_on_image,
    unnormalize_image,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidualConvBlock(nn.Module):
    """Custom 2-layer residual convolutional block with optional projection skip.

    Uses two 3x3 convolutions with BatchNorm and ReLU activations, plus an
    identity or 1x1 projection shortcut to preserve gradient flow across depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity, inplace=True)
        return out


class RoboVisionCNN(nn.Module):
    """Custom Residual CNN built from scratch for industrial robotics crop classification.

    Architecture (Input: 3 x 128 x 128):
        - Stem: 3x3 Conv(3->32) + BN + ReLU + MaxPool2d(2) -> (32 x 64 x 64)
        - Stage 1: ResidualConvBlock(32->64, stride=2)     -> (64 x 32 x 32)
        - Stage 2: ResidualConvBlock(64->128, stride=2)    -> (128 x 16 x 16)
        - Stage 3: ResidualConvBlock(128->256, stride=2)   -> (256 x 8 x 8)
        - Stage 4: ResidualConvBlock(256->256, stride=1)   -> (256 x 8 x 8)
        - Global Average Pooling                           -> (256)
        - Head: Dropout(0.35) -> Linear(256, 128) -> ReLU -> Dropout(0.20) -> Linear(128, C)
    """

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage1 = ResidualConvBlock(32, 64, stride=2, dropout_p=0.05)
        self.stage2 = ResidualConvBlock(64, 128, stride=2, dropout_p=0.05)
        self.stage3 = ResidualConvBlock(128, 256, stride=2, dropout_p=0.10)
        self.stage4 = ResidualConvBlock(256, 256, stride=1, dropout_p=0.10)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x)
        return self.classifier(x)


class FocalClassBalancedLoss(nn.Module):
    """Custom class-weighted Focal Loss with optional label smoothing.

    Combines inverse-frequency class weights (to mitigate COCO category
    imbalance) with focal modulating factor ``(1 - p_t)^gamma`` to emphasize
    hard-to-classify industrial component crops.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / max(num_classes - 1, 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # Cross-entropy per sample using smoothed targets
        ce = -(smooth_targets * log_probs)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_factor = (1.0 - p_t) ** self.gamma

        if self.class_weights is not None:
            alpha = self.class_weights.to(logits.device)[targets]
            loss = alpha * focal_factor * ce.sum(dim=1)
        else:
            loss = focal_factor * ce.sum(dim=1)

        return loss.mean()


class EarlyStopping:
    """Stop training when validation loss fails to improve after ``patience`` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with latest validation loss; return True if improved."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def compute_classification_metrics(
    preds: Sequence[int],
    targets: Sequence[int],
    num_classes: int,
) -> Dict[str, Any]:
    """Compute accuracy, macro-F1, and per-class precision/recall/F1."""
    preds_arr = np.asarray(preds, dtype=np.int64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    accuracy = float((preds_arr == targets_arr).mean()) if len(targets_arr) > 0 else 0.0

    per_class: Dict[int, Dict[str, float]] = {}
    f1_scores: List[float] = []
    for c in range(num_classes):
        tp = int(((preds_arr == c) & (targets_arr == c)).sum())
        fp = int(((preds_arr == c) & (targets_arr != c)).sum())
        fn = int(((preds_arr != c) & (targets_arr == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int((targets_arr == c).sum()),
        }
        f1_scores.append(f1)

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def compute_inverse_freq_weights(counts: Sequence[int]) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights from sample counts."""
    counts_arr = np.asarray(counts, dtype=np.float32)
    counts_arr = np.maximum(counts_arr, 1.0)
    inv = counts_arr.sum() / (len(counts_arr) * counts_arr)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


def log_augmented_samples_to_tensorboard(
    writer: SummaryWriter,
    train_ds: RoboVisionCOCODataset,
    sample_batch: torch.Tensor,
    epoch: int,
    max_full_images: int = 4,
) -> None:
    """Log both crop grids and full-scene affine+bbox previews to TensorBoard."""
    # 1. Augmented crop tensor grid passed to CNN
    crops = []
    for idx in range(min(8, sample_batch.size(0))):
        img_u8 = unnormalize_image(sample_batch[idx])
        crops.append(torch.from_numpy(img_u8.transpose(2, 0, 1)).float() / 255.0)
    if crops:
        crop_grid = make_grid(crops, nrow=4, padding=4)
        writer.add_image("Samples/augmented_cnn_crops", crop_grid, global_step=epoch)

    # 2. Full images after OpenCV affine transform + synchronized bounding boxes
    full_tensors: List[torch.Tensor] = []
    for img_id in train_ds.image_ids[:max_full_images]:
        out = train_ds.get_transformed_full_image(img_id, seed_offset=epoch * 100 + img_id)
        drawn = draw_bboxes_on_image(out["image"], out["bboxes"], out["label_names"])
        full_tensors.append(torch.from_numpy(drawn.transpose(2, 0, 1)).float() / 255.0)
    if full_tensors:
        scene_grid = make_grid(full_tensors, nrow=2, padding=6)
        writer.add_image(
            "Samples/affine_transformed_scenes_with_bboxes",
            scene_grid,
            global_step=epoch,
        )


def train_model(
    coco_json_path: Path = Path("data/annotations/instances.json"),
    images_dir: Path = Path("data/images"),
    models_dir: Path = Path("models"),
    outputs_dir: Path = Path("outputs"),
    runs_dir: Path = Path("runs"),
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    val_ratio: float = 0.2,
    crop_size: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full manual PyTorch training, validation, and TensorBoard logging."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training RoboVisionCNN on device: %s", device)

    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"robovision_cnn_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    tb_dir = runs_dir / run_name
    tb_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        batch_size=batch_size,
        val_ratio=val_ratio,
        crop_size=(crop_size, crop_size),
        num_workers=0,
        seed=seed,
    )

    class_counts = train_ds.get_class_counts()
    class_weights = compute_inverse_freq_weights(class_counts)
    logger.info(
        "Dataset split | Train crops: %d (%d imgs) | Val crops: %d (%d imgs)",
        len(train_ds),
        len(train_ds.image_ids),
        len(val_ds),
        len(val_ds.image_ids),
    )
    logger.info(
        "Train class mapping: %s | counts: %s | weights: %s",
        train_ds.idx_to_name,
        class_counts,
        [round(float(w), 3) for w in class_weights],
    )

    model = RoboVisionCNN(num_classes=train_ds.num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model parameters: %d total (%d trainable)", total_params, trainable_params)

    criterion = FocalClassBalancedLoss(
        class_weights=class_weights,
        gamma=2.0,
        label_smoothing=0.05,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-5
    )
    early_stopper = EarlyStopping(patience=patience, min_delta=1e-4)
    writer = SummaryWriter(log_dir=str(tb_dir))

    history: List[Dict[str, Any]] = []
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_per_class: Dict[str, Any] = {}
    best_ckpt_path = models_dir / "best_robovision_cnn.pt"
    last_ckpt_path = models_dir / "last_robovision_cnn.pt"
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        train_preds: List[int] = []
        train_targets: List[int] = []
        first_batch_imgs: Optional[torch.Tensor] = None

        for batch_idx, (images, labels) in enumerate(train_loader):
            if first_batch_imgs is None:
                first_batch_imgs = images.detach().cpu()

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_train_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.detach().cpu().tolist())
            train_targets.extend(labels.detach().cpu().tolist())

        train_loss = running_train_loss / max(len(train_ds), 1)
        train_metrics = compute_classification_metrics(
            train_preds, train_targets, train_ds.num_classes
        )

        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        val_preds: List[int] = []
        val_targets: List[int] = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                loss = criterion(logits, labels)
                running_val_loss += float(loss.item()) * images.size(0)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.detach().cpu().tolist())
                val_targets.extend(labels.detach().cpu().tolist())

        val_loss = running_val_loss / max(len(val_ds), 1)
        val_metrics = compute_classification_metrics(
            val_preds, val_targets, train_ds.num_classes
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        # TensorBoard Scalar & Sample Image Logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("Metrics/val_macro_f1", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Hyperparams/learning_rate", current_lr, epoch)

        if first_batch_imgs is not None:
            log_augmented_samples_to_tensorboard(writer, train_ds, first_batch_imgs, epoch)

        improved = early_stopper.step(val_loss)
        if improved:
            best_epoch = epoch
            best_val_acc = val_metrics["accuracy"]
            best_val_f1 = val_metrics["macro_f1"]
            best_per_class = {
                train_ds.idx_to_name[c]: vals
                for c, vals in val_metrics["per_class"].items()
            }
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "idx_to_name": train_ds.idx_to_name,
                    "val_loss": val_loss,
                    "val_accuracy": best_val_acc,
                    "val_macro_f1": best_val_f1,
                    "crop_size": crop_size,
                    "seed": seed,
                },
                best_ckpt_path,
            )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": round(current_lr, 6),
            "improved": improved,
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | lr=%.6f | train_loss=%.4f acc=%.3f | "
            "val_loss=%.4f acc=%.3f f1=%.3f%s",
            epoch,
            epochs,
            current_lr,
            train_loss,
            train_metrics["accuracy"],
            val_loss,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            " [BEST]" if improved else "",
        )

        if early_stopper.should_stop:
            logger.info(
                "Early stopping triggered at epoch %d (best val_loss=%.4f at epoch %d).",
                epoch,
                early_stopper.best_loss,
                best_epoch,
            )
            break

    torch.save(
        {
            "epoch": len(history),
            "model_state_dict": model.state_dict(),
            "idx_to_name": train_ds.idx_to_name,
        },
        last_ckpt_path,
    )
    writer.close()

    elapsed_sec = round(time.time() - t_start, 2)
    summary: Dict[str, Any] = {
        "model_architecture": "RoboVisionCNN (custom 4-stage residual CNN from scratch)",
        "task_type": "Bounding-box crop classification (not an object detector)",
        "loss_function": "FocalClassBalancedLoss (gamma=2.0, label_smoothing=0.05)",
        "optimizer": f"AdamW (lr={lr}, weight_decay={weight_decay})",
        "scheduler": "CosineAnnealingLR",
        "device": str(device),
        "seed": seed,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_images": len(train_ds.image_ids),
        "val_images": len(val_ds.image_ids),
        "class_mapping": {str(k): v for k, v in train_ds.idx_to_name.items()},
        "epochs_completed": len(history),
        "early_stopped": early_stopper.should_stop,
        "best_epoch": best_epoch,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "best_val_accuracy": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "best_per_class_metrics": best_per_class,
        "elapsed_seconds": elapsed_sec,
        "tensorboard_log_dir": str(tb_dir),
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }

    metrics_path = outputs_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Training complete in %.2fs. Metrics saved to %s", elapsed_sec, metrics_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoboVision AI Phase 2: Custom CNN Training")
    parser.add_argument("--coco-path", type=Path, default=Path("data/annotations/instances.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    train_model(
        coco_json_path=cli_args.coco_path,
        images_dir=cli_args.images_dir,
        models_dir=cli_args.models_dir,
        outputs_dir=cli_args.outputs_dir,
        runs_dir=cli_args.runs_dir,
        epochs=cli_args.epochs,
        batch_size=cli_args.batch_size,
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        patience=cli_args.patience,
        val_ratio=cli_args.val_ratio,
        crop_size=cli_args.crop_size,
        seed=cli_args.seed,
    )
