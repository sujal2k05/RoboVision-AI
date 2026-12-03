"""Custom PyTorch Dataset and OpenCV geometric preprocessing pipeline.

Provides mathematically exact affine transformations (resizing, letterbox
padding, rotation, scaling, translation, shear, and horizontal flip) that keep
COCO bounding boxes [x, y, width, height] and optional binary segmentation
masks synchronized under every transformation.

Also implements ``RoboVisionCOCODataset`` and ``create_dataloaders`` to parse
COCO JSON annotations and yield normalized RGB crop tensors and class labels
with an image-level train/validation split (preventing data leakage).
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class TransformConfig:
    """Configuration for OpenCV geometric and photometric transformations."""

    output_size: Tuple[int, int] = (512, 512)  # (width, height)
    crop_size: Tuple[int, int] = (128, 128)  # (width, height) for CNN input
    letterbox: bool = True
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    augment: bool = True
    hflip_prob: float = 0.5
    max_rotation_deg: float = 15.0
    scale_range: Tuple[float, float] = (0.85, 1.15)
    translate_frac: float = 0.06
    max_shear_deg: float = 6.0
    brightness_jitter: float = 0.15
    contrast_jitter: float = 0.15
    min_box_size: float = 4.0
    min_visibility: float = 0.20
    crop_context_pad: float = 0.08


def build_letterbox_matrix(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Return a 3x3 homogeneous matrix for aspect-preserving resize + center pad."""
    scale = min(dst_w / max(src_w, 1), dst_h / max(src_h, 1))
    new_w = src_w * scale
    new_h = src_h * scale
    pad_x = (dst_w - new_w) / 2.0
    pad_y = (dst_h - new_h) / 2.0
    return np.array(
        [
            [scale, 0.0, pad_x],
            [0.0, scale, pad_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_resize_matrix(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Return a 3x3 homogeneous matrix for direct anisotropic resizing."""
    sx = dst_w / max(src_w, 1)
    sy = dst_h / max(src_h, 1)
    return np.array(
        [
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    shear_deg: float = 0.0,
    hflip: bool = False,
) -> np.ndarray:
    """Compose a 3x3 homogeneous affine matrix around the image center.

    Order of operations in image space:
    1. Optional horizontal flip across x = width / 2.
    2. Center-anchored scale, rotation, and x-shear.
    3. Translation (tx, ty) in pixels.
    """
    cx, cy = width / 2.0, height / 2.0

    # Shift to origin -> transform -> shift back
    to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    from_origin = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])

    theta = np.deg2rad(angle_deg)
    cos_a = np.cos(theta) * scale
    sin_a = np.sin(theta) * scale
    rot_scale = np.array(
        [
            [cos_a, -sin_a, 0.0],
            [sin_a, cos_a, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    shear_rad = np.deg2rad(shear_deg)
    shear_mat = np.array(
        [
            [1.0, np.tan(shear_rad), 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    trans_mat = np.array(
        [
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    flip_mat = np.eye(3, dtype=np.float64)
    if hflip:
        flip_mat = np.array(
            [
                [-1.0, 0.0, float(width)],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    return trans_mat @ from_origin @ shear_mat @ rot_scale @ to_origin @ flip_mat


def transform_bboxes_affine(
    bboxes: Sequence[Sequence[float]],
    matrix_3x3: np.ndarray,
    out_w: int,
    out_h: int,
    labels: Optional[Sequence[int]] = None,
    min_box_size: float = 4.0,
    min_visibility: float = 0.20,
) -> Tuple[List[List[float]], List[int], List[int]]:
    """Transform COCO [x, y, w, h] bounding boxes using a 3x3 affine matrix.

    Projects all 4 corners of each box, computes the axis-aligned enclosing box,
    clips to [0, out_w] x [0, out_h], and filters degenerate/occluded boxes.

    Returns:
        (transformed_bboxes, kept_labels, kept_indices)
    """
    if len(bboxes) == 0:
        return [], [], []

    kept_bboxes: List[List[float]] = []
    kept_labels: List[int] = []
    kept_indices: List[int] = []

    mat_2x3 = matrix_3x3[:2, :]
    det = float(np.linalg.det(matrix_3x3[:2, :2]))
    area_scale = abs(det) if abs(det) > 1e-8 else 1.0

    for idx, box in enumerate(bboxes):
        x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if w <= 0.0 or h <= 0.0:
            continue

        corners = np.array(
            [
                [x, y, 1.0],
                [x + w, y, 1.0],
                [x, y + h, 1.0],
                [x + w, y + h, 1.0],
            ],
            dtype=np.float64,
        )
        transformed = (mat_2x3 @ corners.T).T  # shape (4, 2)

        x_min = float(np.clip(np.min(transformed[:, 0]), 0.0, float(out_w)))
        y_min = float(np.clip(np.min(transformed[:, 1]), 0.0, float(out_h)))
        x_max = float(np.clip(np.max(transformed[:, 0]), 0.0, float(out_w)))
        y_max = float(np.clip(np.max(transformed[:, 1]), 0.0, float(out_h)))

        new_w = x_max - x_min
        new_h = y_max - y_min
        if new_w < min_box_size or new_h < min_box_size:
            continue

        # Visibility check against expected transformed area before clipping
        expected_area = max(w * h * area_scale, 1e-6)
        clipped_area = new_w * new_h
        if (clipped_area / expected_area) < min_visibility:
            continue

        kept_bboxes.append([x_min, y_min, new_w, new_h])
        kept_indices.append(idx)
        if labels is not None:
            kept_labels.append(int(labels[idx]))

    return kept_bboxes, kept_labels, kept_indices


def transform_masks_affine(
    masks: Sequence[np.ndarray],
    matrix_3x3: np.ndarray,
    out_w: int,
    out_h: int,
) -> List[np.ndarray]:
    """Warp binary segmentation masks identically using nearest-neighbor."""
    transformed_masks: List[np.ndarray] = []
    mat_2x3 = matrix_3x3[:2, :]
    for mask in masks:
        warped = cv2.warpAffine(
            mask.astype(np.uint8),
            mat_2x3,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        transformed_masks.append(warped)
    return transformed_masks


def normalize_image(
    image_rgb: np.ndarray,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert uint8 RGB image [0, 255] to float32 normalized array."""
    img_float = image_rgb.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return (img_float - mean_arr) / std_arr


def unnormalize_image(
    tensor_chw: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized CHW tensor back to uint8 RGB HWC image for logging."""
    arr = tensor_chw.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    restored = np.clip((arr * std_arr + mean_arr) * 255.0, 0.0, 255.0)
    return restored.astype(np.uint8)


def draw_bboxes_on_image(
    image_rgb: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    labels: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Draw COCO [x, y, w, h] bounding boxes onto an RGB image copy."""
    canvas = image_rgb.copy()
    palette = [
        (0, 210, 120),
        (56, 189, 248),
        (251, 146, 60),
        (244, 114, 182),
    ]
    for i, box in enumerate(bboxes):
        x, y, w, h = [int(round(v)) for v in box]
        color = palette[i % len(palette)]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        if labels is not None and i < len(labels):
            text = str(labels[i])
            cv2.putText(
                canvas,
                text,
                (x, max(y - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


class GeometryTransformPipeline:
    """Unified OpenCV preprocessing and geometric augmentation pipeline.

    Applies resizing/letterboxing + optional random affine augmentation in a
    single ``cv2.warpAffine`` pass, keeping bounding boxes and optional masks
    mathematically synchronized.
    """

    def __init__(self, config: Optional[TransformConfig] = None) -> None:
        self.cfg = config or TransformConfig()

    def _sample_affine(
        self, width: int, height: int, rng: random.Random
    ) -> np.ndarray:
        if not self.cfg.augment:
            return np.eye(3, dtype=np.float64)

        angle = rng.uniform(-self.cfg.max_rotation_deg, self.cfg.max_rotation_deg)
        scale = rng.uniform(self.cfg.scale_range[0], self.cfg.scale_range[1])
        tx = rng.uniform(-self.cfg.translate_frac, self.cfg.translate_frac) * width
        ty = rng.uniform(-self.cfg.translate_frac, self.cfg.translate_frac) * height
        shear = rng.uniform(-self.cfg.max_shear_deg, self.cfg.max_shear_deg)
        hflip = rng.random() < self.cfg.hflip_prob
        return build_affine_matrix(
            width=width,
            height=height,
            angle_deg=angle,
            scale=scale,
            tx=tx,
            ty=ty,
            shear_deg=shear,
            hflip=hflip,
        )

    def _apply_photometric(self, image_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
        if not self.cfg.augment:
            return image_rgb
        alpha = 1.0 + rng.uniform(-self.cfg.contrast_jitter, self.cfg.contrast_jitter)
        beta = rng.uniform(-self.cfg.brightness_jitter, self.cfg.brightness_jitter) * 255.0
        adjusted = np.clip(image_rgb.astype(np.float32) * alpha + beta, 0.0, 255.0)
        return adjusted.astype(np.uint8)

    def __call__(
        self,
        image_rgb: np.ndarray,
        bboxes: Sequence[Sequence[float]],
        labels: Sequence[int],
        masks: Optional[Sequence[np.ndarray]] = None,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """Transform image, bounding boxes, and optional masks together."""
        local_rng = rng or random.Random()
        src_h, src_w = image_rgb.shape[:2]
        dst_w, dst_h = self.cfg.output_size

        if self.cfg.letterbox:
            resize_mat = build_letterbox_matrix(src_w, src_h, dst_w, dst_h)
        else:
            resize_mat = build_resize_matrix(src_w, src_h, dst_w, dst_h)

        aug_mat = self._sample_affine(dst_w, dst_h, local_rng)
        total_mat = aug_mat @ resize_mat

        warped_img = cv2.warpAffine(
            image_rgb,
            total_mat[:2, :],
            (dst_w, dst_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        warped_img = self._apply_photometric(warped_img, local_rng)

        new_bboxes, new_labels, kept_indices = transform_bboxes_affine(
            bboxes=bboxes,
            matrix_3x3=total_mat,
            out_w=dst_w,
            out_h=dst_h,
            labels=labels,
            min_box_size=self.cfg.min_box_size,
            min_visibility=self.cfg.min_visibility,
        )

        new_masks: Optional[List[np.ndarray]] = None
        if masks is not None:
            filtered_masks = [masks[i] for i in kept_indices]
            new_masks = transform_masks_affine(filtered_masks, total_mat, dst_w, dst_h)

        return {
            "image": warped_img,
            "bboxes": new_bboxes,
            "labels": new_labels,
            "masks": new_masks,
            "matrix": total_mat,
            "kept_indices": kept_indices,
        }


def extract_crop_tensor(
    image_rgb: np.ndarray,
    bbox: Sequence[float],
    crop_size: Tuple[int, int] = (128, 128),
    context_pad: float = 0.08,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Crop a transformed bounding box with context padding, resize, and normalize."""
    img_h, img_w = image_rgb.shape[:2]
    x, y, w, h = [float(v) for v in bbox]
    pad_x = w * context_pad
    pad_y = h * context_pad

    x1 = max(0, int(np.floor(x - pad_x)))
    y1 = max(0, int(np.floor(y - pad_y)))
    x2 = min(img_w, int(np.ceil(x + w + pad_x)))
    y2 = min(img_h, int(np.ceil(y + h + pad_y)))

    if x2 <= x1 or y2 <= y1:
        crop = image_rgb
    else:
        crop = image_rgb[y1:y2, x1:x2]

    resized = cv2.resize(crop, crop_size, interpolation=cv2.INTER_LINEAR)
    norm = normalize_image(resized, mean=mean, std=std)
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).float()
    return tensor


class RoboVisionCOCODataset(Dataset):
    """Custom PyTorch Dataset parsing COCO JSON and applying OpenCV transforms.

    For each valid COCO annotation, loads the source image, applies full-image
    OpenCV resizing + affine augmentation with exact bounding-box tracking, and
    returns the normalized RGB crop tensor ``(3, crop_h, crop_w)`` paired with
    its zero-indexed integer category label.

    Note: Because this dataset yields object-crop tensors and class labels, any
    CNN trained on it performs **bounding-box crop classification**, not full
    end-to-end object detection.
    """

    def __init__(
        self,
        coco_json_path: Path | str,
        images_dir: Path | str,
        transform_config: Optional[TransformConfig] = None,
        allowed_image_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.cfg = transform_config or TransformConfig()
        self.pipeline = GeometryTransformPipeline(self.cfg)
        self.rng = random.Random(seed)

        if not self.coco_json_path.exists():
            raise FileNotFoundError(f"COCO JSON not found: {self.coco_json_path}")

        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
        if not categories:
            raise ValueError("COCO JSON contains no categories.")

        self.cat_id_to_idx: Dict[int, int] = {
            int(cat["id"]): idx for idx, cat in enumerate(categories)
        }
        self.idx_to_name: Dict[int, str] = {
            idx: str(cat["name"]) for idx, cat in enumerate(categories)
        }
        self.num_classes: int = len(categories)

        self.images_by_id: Dict[int, Dict[str, Any]] = {
            int(img["id"]): img for img in coco.get("images", [])
        }
        allowed_set = set(int(i) for i in allowed_image_ids) if allowed_image_ids is not None else None

        self.anns_by_image: Dict[int, List[Dict[str, Any]]] = {}
        self.samples: List[Tuple[int, int]] = []  # (image_id, annotation_index_in_image)

        for ann in coco.get("annotations", []):
            img_id = int(ann["image_id"])
            cat_id = int(ann["category_id"])
            if allowed_set is not None and img_id not in allowed_set:
                continue
            if img_id not in self.images_by_id or cat_id not in self.cat_id_to_idx:
                continue
            x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
            if w <= 1.0 or h <= 1.0:
                continue
            img_list = self.anns_by_image.setdefault(img_id, [])
            ann_pos = len(img_list)
            img_list.append(ann)
            self.samples.append((img_id, ann_pos))

        if not self.samples:
            raise ValueError(
                f"No valid samples found in {self.coco_json_path} for the selected split."
            )

        self.image_ids: List[int] = sorted(self.anns_by_image.keys())

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb_image(self, image_id: int) -> np.ndarray:
        img_info = self.images_by_id[image_id]
        img_path = self.images_dir / str(img_info["file_name"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise IOError(f"Failed to read image with OpenCV: {img_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_class_counts(self) -> List[int]:
        """Return sample counts ordered by class index 0..num_classes-1."""
        counts = [0] * self.num_classes
        for img_id, ann_pos in self.samples:
            cat_id = int(self.anns_by_image[img_id][ann_pos]["category_id"])
            counts[self.cat_id_to_idx[cat_id]] += 1
        return counts

    def get_transformed_full_image(
        self, image_id: int, seed_offset: Optional[int] = None
    ) -> Dict[str, Any]:
        """Return transformed full image + mathematically updated boxes + names."""
        img_rgb = self._load_rgb_image(image_id)
        anns = self.anns_by_image[image_id]
        bboxes = [ann["bbox"] for ann in anns]
        labels = [self.cat_id_to_idx[int(ann["category_id"])] for ann in anns]
        local_rng = random.Random(seed_offset) if seed_offset is not None else self.rng
        result = self.pipeline(img_rgb, bboxes, labels, rng=local_rng)
        result["label_names"] = [self.idx_to_name[lbl] for lbl in result["labels"]]
        return result

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id, ann_pos = self.samples[index]
        img_rgb = self._load_rgb_image(img_id)
        anns = self.anns_by_image[img_id]

        target_ann = anns[ann_pos]
        target_bbox = target_ann["bbox"]
        target_label = self.cat_id_to_idx[int(target_ann["category_id"])]

        # Transform target box (and fallback to deterministic resize if heavy aug clips it out)
        transformed = self.pipeline(
            img_rgb,
            bboxes=[target_bbox],
            labels=[target_label],
            rng=self.rng,
        )

        if transformed["bboxes"]:
            final_img = transformed["image"]
            final_bbox = transformed["bboxes"][0]
        else:
            det_cfg = TransformConfig(
                output_size=self.cfg.output_size,
                crop_size=self.cfg.crop_size,
                letterbox=self.cfg.letterbox,
                mean=self.cfg.mean,
                std=self.cfg.std,
                augment=False,
                min_box_size=1.0,
                min_visibility=0.0,
            )
            det_pipe = GeometryTransformPipeline(det_cfg)
            det_out = det_pipe(img_rgb, [target_bbox], [target_label])
            final_img = det_out["image"]
            final_bbox = det_out["bboxes"][0] if det_out["bboxes"] else [
                0.0,
                0.0,
                float(final_img.shape[1]),
                float(final_img.shape[0]),
            ]

        crop_tensor = extract_crop_tensor(
            final_img,
            final_bbox,
            crop_size=self.cfg.crop_size,
            context_pad=self.cfg.crop_context_pad,
            mean=self.cfg.mean,
            std=self.cfg.std,
        )
        label_tensor = torch.tensor(target_label, dtype=torch.long)
        return crop_tensor, label_tensor


def split_coco_image_ids(
    coco_json_path: Path | str,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split annotated image IDs deterministically into train and val sets.

    Splitting by image ID rather than by annotation prevents crops from the
    same image from leaking across training and validation sets.
    """
    with Path(coco_json_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)

    annotated_ids = sorted({int(ann["image_id"]) for ann in coco.get("annotations", [])})
    if len(annotated_ids) < 2:
        raise ValueError("Need at least 2 annotated images to create train/val splits.")

    rng = random.Random(seed)
    shuffled = annotated_ids.copy()
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    val_ids = sorted(shuffled[:val_count])
    train_ids = sorted(shuffled[val_count:])
    return train_ids, val_ids


def create_dataloaders(
    coco_json_path: Path | str,
    images_dir: Path | str,
    batch_size: int = 16,
    val_ratio: float = 0.2,
    crop_size: Tuple[int, int] = (128, 128),
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, RoboVisionCOCODataset, RoboVisionCOCODataset]:
    """Create reproducible PyTorch train and validation DataLoaders."""
    train_ids, val_ids = split_coco_image_ids(
        coco_json_path=coco_json_path,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_cfg = TransformConfig(
        output_size=(512, 512),
        crop_size=crop_size,
        letterbox=True,
        augment=True,
    )
    val_cfg = TransformConfig(
        output_size=(512, 512),
        crop_size=crop_size,
        letterbox=True,
        augment=False,
    )

    train_ds = RoboVisionCOCODataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        transform_config=train_cfg,
        allowed_image_ids=train_ids,
        seed=seed,
    )
    val_ds = RoboVisionCOCODataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        transform_config=val_cfg,
        allowed_image_ids=val_ids,
        seed=seed + 1,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, train_ds, val_ds
