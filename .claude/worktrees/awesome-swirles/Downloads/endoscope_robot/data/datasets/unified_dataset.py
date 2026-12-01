"""
Unified Endoscopy Dataset
=========================
Wraps all source datasets (PolypGen, CVC-HDClassif, Peng spinal nerve,
SCARED, EndoSLAM, etc.) into a common format for multi-task training.

Each sample returns:
    image:           [3, H, W] RGB tensor
    detection_boxes: [N, 4] polyp bounding boxes (x1, y1, x2, y2) or empty
    detection_labels:[N] class indices (0=bg, 1=benign, 2=malignant) or empty
    detection_sizes: [N] polyp diameter in mm or empty
    nerve_mask:      [H, W] class indices (0-7) or None
    nerve_present:   bool
    depth_map:       [1, H, W] depth in mm or None
    depth_valid:     [1, H, W] validity mask or None
    pose_translation:[3] or None
    pose_rotation:   [3] or None
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image
except ImportError:
    Image = None


class UnifiedEndoscopyDataset(Dataset):
    """Multi-task dataset combining polyp detection, nerve segmentation, and depth.

    Not every sample has labels for every task — missing labels are set to None.
    The loss function handles missing labels by skipping the corresponding term.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        transform: Optional[Callable] = None,
        tasks: Optional[list[str]] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.transform = transform
        self.tasks = tasks or ["detection", "nerve", "depth"]

        self.samples: list[dict] = []
        self._load_manifest()

    def _load_manifest(self):
        """Load dataset manifest listing all samples and their available labels."""
        manifest_path = self.root / f"{self.split}_manifest.json"
        if manifest_path.exists():
            import json
            with open(manifest_path) as f:
                self.samples = json.load(f)
        else:
            # Auto-discover: scan for images and match with label files
            self._auto_discover()

    def _auto_discover(self):
        """Scan directories to build sample list from file conventions."""
        image_dir = self.root / "images" / self.split
        if not image_dir.exists():
            image_dir = self.root / "images"

        if not image_dir.exists():
            return

        for img_path in sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg")):
            sample = {
                "image_path": str(img_path),
                "detection_path": None,
                "nerve_mask_path": None,
                "depth_path": None,
                "source_dataset": "unknown",
            }

            stem = img_path.stem

            # Check for detection annotations (COCO-style JSON or per-image txt)
            det_path = self.root / "labels" / "detection" / f"{stem}.txt"
            if det_path.exists():
                sample["detection_path"] = str(det_path)

            # Check for nerve segmentation mask
            nerve_path = self.root / "labels" / "nerve_masks" / f"{stem}.png"
            if nerve_path.exists():
                sample["nerve_mask_path"] = str(nerve_path)

            # Check for depth map
            depth_path = self.root / "labels" / "depth" / f"{stem}.npy"
            if not depth_path.exists():
                depth_path = self.root / "labels" / "depth" / f"{stem}.png"
            if depth_path.exists():
                sample["depth_path"] = str(depth_path)

            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample_info = self.samples[idx]

        # Load image
        image = self._load_image(sample_info["image_path"])

        result = {
            "image": image,
            "detection_boxes": torch.empty(0, 4, dtype=torch.float32),
            "detection_labels": torch.empty(0, dtype=torch.long),
            "detection_sizes": torch.empty(0, dtype=torch.float32),
            "nerve_mask": None,
            "nerve_present": torch.tensor(False),
            "depth_map": None,
            "depth_valid": None,
            "pose_translation": None,
            "pose_rotation": None,
        }

        # Load detection labels
        if sample_info.get("detection_path") and "detection" in self.tasks:
            boxes, labels, sizes = self._load_detection(sample_info["detection_path"])
            result["detection_boxes"] = boxes
            result["detection_labels"] = labels
            result["detection_sizes"] = sizes

        # Load nerve mask
        if sample_info.get("nerve_mask_path") and "nerve" in self.tasks:
            nerve_mask = self._load_mask(sample_info["nerve_mask_path"])
            result["nerve_mask"] = nerve_mask
            result["nerve_present"] = torch.tensor((nerve_mask > 0).any().item())

        # Load depth
        if sample_info.get("depth_path") and "depth" in self.tasks:
            depth, valid = self._load_depth(sample_info["depth_path"])
            result["depth_map"] = depth
            result["depth_valid"] = valid

        # Apply transforms
        if self.transform is not None:
            result = self.transform(result)

        return result

    def _load_image(self, path: str) -> torch.Tensor:
        """Load and resize an RGB image to tensor [3, H, W]."""
        if cv2 is not None:
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((*self.image_size, 3), dtype=np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
        elif Image is not None:
            pil_img = Image.open(path).convert("RGB")
            pil_img = pil_img.resize((self.image_size[1], self.image_size[0]))
            img = np.array(pil_img)
        else:
            img = np.zeros((*self.image_size, 3), dtype=np.uint8)

        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return tensor

    def _load_detection(
        self, path: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load detection labels from text file.

        Format per line: class_id x1 y1 x2 y2 [size_mm]
        Coordinates are absolute pixels (will be scaled to image_size).
        """
        boxes, labels, sizes = [], [], []
        try:
            with open(path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        label = int(parts[0])
                        x1, y1, x2, y2 = [float(v) for v in parts[1:5]]
                        size = float(parts[5]) if len(parts) > 5 else 0.0
                        boxes.append([x1, y1, x2, y2])
                        labels.append(label)
                        sizes.append(size)
        except (IOError, ValueError):
            pass

        if boxes:
            return (
                torch.tensor(boxes, dtype=torch.float32),
                torch.tensor(labels, dtype=torch.long),
                torch.tensor(sizes, dtype=torch.float32),
            )
        return (
            torch.empty(0, 4, dtype=torch.float32),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.float32),
        )

    def _load_mask(self, path: str) -> torch.Tensor:
        """Load segmentation mask as [H, W] long tensor with class indices."""
        if cv2 is not None:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros(self.image_size, dtype=np.uint8)
            mask = cv2.resize(mask, (self.image_size[1], self.image_size[0]),
                              interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.zeros(self.image_size, dtype=np.uint8)
        return torch.from_numpy(mask).long()

    def _load_depth(self, path: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Load depth map as [1, H, W] float tensor in mm."""
        if path.endswith(".npy"):
            depth = np.load(path).astype(np.float32)
        elif cv2 is not None:
            depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if depth is None:
                depth = np.zeros(self.image_size, dtype=np.float32)
            depth = depth.astype(np.float32)
            # Common convention: 16-bit PNG → depth in mm / 256
            if depth.max() > 1000:
                depth = depth / 256.0
        else:
            depth = np.zeros(self.image_size, dtype=np.float32)

        if cv2 is not None and depth.shape[:2] != self.image_size:
            depth = cv2.resize(depth, (self.image_size[1], self.image_size[0]),
                               interpolation=cv2.INTER_LINEAR)

        valid = (depth > 0).astype(np.float32)
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()
        valid_tensor = torch.from_numpy(valid).unsqueeze(0).float()
        return depth_tensor, valid_tensor


class PolypGenAdapter(UnifiedEndoscopyDataset):
    """Adapter for the PolypGen multi-centre dataset."""

    def _auto_discover(self):
        """PolypGen structure: positive_images/ negative_images/ + annotations/"""
        for subdir in ["positive_images", "single_frame"]:
            img_dir = self.root / subdir
            if not img_dir.exists():
                continue
            for img_path in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
                mask_path = self.root / "masks" / img_path.name
                sample = {
                    "image_path": str(img_path),
                    "detection_path": None,
                    "nerve_mask_path": None,
                    "depth_path": None,
                    "source_dataset": "polypgen",
                }
                if mask_path.exists():
                    sample["detection_path"] = str(mask_path)  # will need custom loading
                self.samples.append(sample)


class SpinalNerveAdapter(UnifiedEndoscopyDataset):
    """Adapter for the Peng et al. spinal nerve segmentation dataset."""

    def _auto_discover(self):
        img_dir = self.root / "images"
        mask_dir = self.root / "masks"
        if not img_dir.exists():
            return
        for img_path in sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg")):
            sample = {
                "image_path": str(img_path),
                "detection_path": None,
                "nerve_mask_path": None,
                "depth_path": None,
                "source_dataset": "spinal_nerve",
            }
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                sample["nerve_mask_path"] = str(mask_path)
            self.samples.append(sample)


class SCAREDAdapter(UnifiedEndoscopyDataset):
    """Adapter for the SCARED stereo depth dataset."""

    def _auto_discover(self):
        for dataset_dir in sorted(self.root.glob("dataset_*")):
            left_dir = dataset_dir / "data" / "left"
            depth_dir = dataset_dir / "data" / "depth"
            if not left_dir.exists():
                continue
            for img_path in sorted(left_dir.glob("*.png")):
                sample = {
                    "image_path": str(img_path),
                    "detection_path": None,
                    "nerve_mask_path": None,
                    "depth_path": None,
                    "source_dataset": "scared",
                }
                depth_path = depth_dir / img_path.name
                npy_path = depth_dir / f"{img_path.stem}.npy"
                if npy_path.exists():
                    sample["depth_path"] = str(npy_path)
                elif depth_path.exists():
                    sample["depth_path"] = str(depth_path)
                self.samples.append(sample)
