"""
Multi-Task DataLoader
=====================
Custom collation function that handles variable-size detection boxes
and optional labels (not every sample has nerve masks or depth).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader, ConcatDataset


def multitask_collate(batch: list[dict]) -> dict:
    """Custom collate for multi-task samples with variable-size tensors.

    Handles:
    - Fixed-size tensors (images, masks): stacked normally
    - Variable-size tensors (detection boxes): padded and batched
    - Optional labels (None): collected as lists
    """
    result = {}

    # Images: always present, fixed size → stack
    result["image"] = torch.stack([s["image"] for s in batch])

    # Detection: variable number of boxes per image
    all_boxes = []
    all_labels = []
    all_sizes = []
    for batch_idx, s in enumerate(batch):
        boxes = s.get("detection_boxes")
        if boxes is not None and len(boxes) > 0:
            # Prepend batch index
            bi = torch.full((len(boxes), 1), batch_idx, dtype=torch.float32)
            all_boxes.append(torch.cat([bi, boxes], dim=1))
            all_labels.append(s["detection_labels"])
            sizes = s.get("detection_sizes")
            if sizes is not None and len(sizes) > 0:
                all_sizes.append(sizes)

    result["detection_boxes"] = (
        torch.cat(all_boxes, dim=0) if all_boxes else torch.empty(0, 5, dtype=torch.float32)
    )
    result["detection_labels"] = (
        torch.cat(all_labels, dim=0) if all_labels else torch.empty(0, dtype=torch.long)
    )
    result["detection_sizes"] = (
        torch.cat(all_sizes, dim=0) if all_sizes else torch.empty(0, dtype=torch.float32)
    )

    # Nerve masks: optional, stack only if present
    nerve_masks = [s["nerve_mask"] for s in batch if s.get("nerve_mask") is not None]
    if nerve_masks and len(nerve_masks) == len(batch):
        result["nerve_masks"] = torch.stack(nerve_masks)
    else:
        result["nerve_masks"] = None

    result["nerve_present"] = torch.stack([
        s.get("nerve_present", torch.tensor(False)) for s in batch
    ])

    # Depth: optional
    depths = [s["depth_map"] for s in batch if s.get("depth_map") is not None]
    valids = [s["depth_valid"] for s in batch if s.get("depth_valid") is not None]
    if depths and len(depths) == len(batch):
        result["depth_maps"] = torch.stack(depths)
        result["depth_valid"] = torch.stack(valids) if valids else None
    else:
        result["depth_maps"] = None
        result["depth_valid"] = None

    # Pose: optional
    poses_t = [s["pose_translation"] for s in batch if s.get("pose_translation") is not None]
    poses_r = [s["pose_rotation"] for s in batch if s.get("pose_rotation") is not None]
    if poses_t and len(poses_t) == len(batch):
        result["pose_translation"] = torch.stack(poses_t)
        result["pose_rotation"] = torch.stack(poses_r)
    else:
        result["pose_translation"] = None
        result["pose_rotation"] = None

    return result


def build_dataloader(
    dataset,
    batch_size: int = 4,
    num_workers: int = 8,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    """Build a DataLoader with multi-task collation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=multitask_collate,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )


def build_phase_dataloader(
    phase: int,
    data_roots: dict,
    image_size: tuple[int, int] = (512, 512),
    batch_size: int = 4,
    num_workers: int = 8,
    transform=None,
) -> Optional[DataLoader]:
    """Build the appropriate dataloader for each training phase.

    Phase 1: Combined endoscopic imagery (pretrain encoder)
    Phase 2: Detection datasets (PolypGen + CVC-HDClassif + Polyp-Size)
    Phase 3: Nerve datasets (CholecSeg8k + Peng + BESS)
    Phase 4: Navigation datasets (SCARED + EndoSLAM + Hamlyn)
    Phase 5: All datasets combined (end-to-end)
    """
    from data.datasets.unified_dataset import (
        UnifiedEndoscopyDataset,
        PolypGenAdapter,
        SpinalNerveAdapter,
        SCAREDAdapter,
    )

    datasets = []

    if phase in (1, 5):
        # All available data
        for name, root in data_roots.items():
            ds = UnifiedEndoscopyDataset(root, split="train", image_size=image_size, transform=transform)
            if len(ds) > 0:
                datasets.append(ds)

    elif phase == 2:
        # Detection-focused
        for name in ["polypgen", "cvc_hdclassif", "polyp_size", "colon"]:
            root = data_roots.get(name)
            if root:
                adapter = PolypGenAdapter if name == "polypgen" else UnifiedEndoscopyDataset
                ds = adapter(root, split="train", image_size=image_size,
                             transform=transform, tasks=["detection"])
                if len(ds) > 0:
                    datasets.append(ds)

    elif phase == 3:
        # Nerve-focused
        for name in ["cholecseg8k", "spinal_nerve", "bess_neural"]:
            root = data_roots.get(name)
            if root:
                adapter = SpinalNerveAdapter if name == "spinal_nerve" else UnifiedEndoscopyDataset
                ds = adapter(root, split="train", image_size=image_size,
                             transform=transform, tasks=["nerve"])
                if len(ds) > 0:
                    datasets.append(ds)

    elif phase == 4:
        # Navigation-focused
        for name in ["scared", "endoslam", "hamlyn"]:
            root = data_roots.get(name)
            if root:
                adapter = SCAREDAdapter if name == "scared" else UnifiedEndoscopyDataset
                ds = adapter(root, split="train", image_size=image_size,
                             transform=transform, tasks=["depth"])
                if len(ds) > 0:
                    datasets.append(ds)

    if not datasets:
        return None

    combined = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    return build_dataloader(combined, batch_size=batch_size, num_workers=num_workers)
