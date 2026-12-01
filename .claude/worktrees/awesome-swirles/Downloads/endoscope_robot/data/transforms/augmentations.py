"""
Endoscopy Augmentation Transforms
==================================
Specialized augmentations for endoscopic imagery:
  - CLAHE contrast enhancement
  - Synthetic specular highlight removal
  - Synthetic nerve overlay (for data-scarce nerve training)
  - Color jitter tuned for GI tract tissue hues
  - Elastic deformation (mimics tissue deformation)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    A = None


def build_train_transforms(
    image_size: tuple[int, int] = (512, 512),
    brightness_limit: float = 0.3,
    contrast_limit: float = 0.3,
    hue_shift_limit: int = 20,
    elastic_p: float = 0.3,
    clahe_p: float = 0.5,
) -> Optional[A.Compose]:
    """Build training augmentation pipeline using albumentations."""
    if A is None:
        return None

    return A.Compose(
        [
            A.RandomResizedCrop(
                size=image_size,
                scale=(0.7, 1.0),
                ratio=(0.8, 1.2),
                p=0.5,
            ),
            A.Resize(*image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.15,
                rotate_limit=30,
                border_mode=cv2.BORDER_REFLECT_101 if cv2 else 0,
                p=0.5,
            ),
            # Color augmentations tuned for endoscopy
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=brightness_limit,
                        contrast_limit=contrast_limit,
                        p=1.0,
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=hue_shift_limit,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=1.0,
                    ),
                    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
                ],
                p=0.7,
            ),
            # Simulates endoscopic lighting artifacts
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=7, p=1.0),
                    A.GaussNoise(var_limit=(10, 50), p=1.0),
                ],
                p=0.3,
            ),
            # Elastic deformation (tissue flexibility)
            A.ElasticTransform(
                alpha=80,
                sigma=8,
                p=elastic_p,
            ),
            # Simulate partial occlusion (instruments, bubbles)
            A.CoarseDropout(
                max_holes=3,
                max_height=50,
                max_width=50,
                fill_value=0,
                p=0.2,
            ),
        ],
        additional_targets={"mask": "mask"},
    )


def build_val_transforms(
    image_size: tuple[int, int] = (512, 512),
) -> Optional[A.Compose]:
    """Build validation transforms (resize only)."""
    if A is None:
        return None

    return A.Compose(
        [A.Resize(*image_size)],
        additional_targets={"mask": "mask"},
    )


class SyntheticNerveOverlay:
    """Paste synthetic nerve-like structures onto training images.

    Used to augment the scarce nerve annotation data.
    Generates random tubular structures with branching patterns
    that mimic the appearance of peripheral nerves.
    """

    def __init__(self, probability: float = 0.2, max_nerves: int = 3):
        self.probability = probability
        self.max_nerves = max_nerves

    def __call__(
        self, image: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if np.random.random() > self.probability:
            return image, mask

        h, w = image.shape[:2]
        nerve_mask = np.zeros((h, w), dtype=np.uint8)
        num_nerves = np.random.randint(1, self.max_nerves + 1)

        if cv2 is None:
            return image, mask

        for _ in range(num_nerves):
            # Generate a random curved path (nerve-like)
            num_points = np.random.randint(3, 8)
            points = []
            x = np.random.randint(w // 4, 3 * w // 4)
            y = np.random.randint(h // 4, 3 * h // 4)

            for _ in range(num_points):
                points.append([x, y])
                x += np.random.randint(-60, 60)
                y += np.random.randint(-60, 60)
                x = np.clip(x, 0, w - 1)
                y = np.clip(y, 0, h - 1)

            points = np.array(points, dtype=np.int32)
            thickness = np.random.randint(1, 4)

            # Draw on nerve mask
            cv2.polylines(nerve_mask, [points], False, 1, thickness)

            # Draw on image (whitish/yellowish nerve appearance)
            nerve_color = (
                180 + np.random.randint(-20, 20),
                170 + np.random.randint(-20, 20),
                150 + np.random.randint(-20, 20),
            )
            cv2.polylines(image, [points], False, nerve_color, thickness)

        # Update mask: class 1 = nerve
        mask[nerve_mask > 0] = 1

        return image, mask
