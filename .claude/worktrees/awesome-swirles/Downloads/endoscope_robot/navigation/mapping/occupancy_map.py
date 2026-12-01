"""
3D Occupancy Map
================
Voxel-based 3D representation of the endoscopic workspace.

Maintains three layers:
  1. Geometry: occupied / free / unknown voxels (from depth)
  2. Nerve annotations: which voxels contain nerve tissue
  3. Polyp annotations: which voxels contain polyps + malignancy risk

The map is incrementally updated as new frames are processed by SLAM,
and consumed by the path planner for obstacle avoidance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class VoxelInfo:
    """Metadata for a single voxel."""
    occupied: bool = False
    observed: bool = False
    nerve_probability: float = 0.0
    polyp_probability: float = 0.0
    malignancy_risk: float = 0.0
    observation_count: int = 0
    last_updated: float = 0.0


class OccupancyMap:
    """Voxelized 3D map of the endoscopic workspace.

    Uses a dense numpy array for the core workspace volume,
    with separate annotation layers for nerve and polyp data.

    Coordinate system:
      - Origin at first keyframe position
      - Units: millimeters
      - X: right, Y: down, Z: forward (camera convention)
    """

    # Voxel states
    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2
    NERVE = 3
    POLYP = 4

    def __init__(
        self,
        bounds_min_mm: np.ndarray = None,
        bounds_max_mm: np.ndarray = None,
        voxel_size_mm: float = 2.0,
    ):
        if bounds_min_mm is None:
            bounds_min_mm = np.array([-100.0, -100.0, 0.0])
        if bounds_max_mm is None:
            bounds_max_mm = np.array([100.0, 100.0, 300.0])

        self.bounds_min = bounds_min_mm.astype(np.float64)
        self.bounds_max = bounds_max_mm.astype(np.float64)
        self.voxel_size = voxel_size_mm

        # Grid dimensions
        self.dims = np.ceil((self.bounds_max - self.bounds_min) / self.voxel_size).astype(int)

        # Core voxel grid: 0=unknown, 1=free, 2=occupied
        self.grid = np.zeros(self.dims, dtype=np.uint8)

        # Annotation layers (float probabilities)
        self.nerve_map = np.zeros(self.dims, dtype=np.float32)
        self.polyp_map = np.zeros(self.dims, dtype=np.float32)
        self.risk_map = np.zeros(self.dims, dtype=np.float32)

        # Observation count per voxel
        self.obs_count = np.zeros(self.dims, dtype=np.uint16)

        # Statistics
        self._total_updates = 0

    def world_to_voxel(self, point_mm: np.ndarray) -> Optional[np.ndarray]:
        """Convert world coordinates (mm) to voxel indices."""
        idx = ((point_mm - self.bounds_min) / self.voxel_size).astype(int)
        if np.all(idx >= 0) and np.all(idx < self.dims):
            return idx
        return None

    def voxel_to_world(self, voxel_idx: np.ndarray) -> np.ndarray:
        """Convert voxel indices to world coordinates (center of voxel)."""
        return self.bounds_min + (voxel_idx + 0.5) * self.voxel_size

    def integrate_depth(
        self,
        depth_mm: np.ndarray,
        camera_pose: np.ndarray,
        camera_matrix: np.ndarray,
        nerve_mask: Optional[np.ndarray] = None,
        polyp_mask: Optional[np.ndarray] = None,
        risk_scores: Optional[np.ndarray] = None,
        max_range_mm: float = 200.0,
    ):
        """Integrate a depth frame into the 3D map.

        Projects each depth pixel into 3D, transforms to world frame,
        and updates the voxel grid + annotation layers.

        Args:
            depth_mm: [H, W] depth in mm
            camera_pose: 4x4 camera-to-world transform
            camera_matrix: 3x3 intrinsic matrix
            nerve_mask: [H, W] nerve probability (0-1)
            polyp_mask: [H, W] polyp probability (0-1)
            risk_scores: [H, W] malignancy risk (0-1)
            max_range_mm: ignore depth beyond this range
        """
        h, w = depth_mm.shape
        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]

        # Subsample for performance (every 4th pixel)
        stride = 4
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        depths = depth_mm[ys, xs]

        valid = (depths > 0) & (depths < max_range_mm)
        xs_valid = xs[valid].astype(np.float64)
        ys_valid = ys[valid].astype(np.float64)
        ds_valid = depths[valid].astype(np.float64)

        if len(ds_valid) == 0:
            return

        # Back-project to camera frame
        x_cam = (xs_valid - cx) * ds_valid / fx
        y_cam = (ys_valid - cy) * ds_valid / fy
        z_cam = ds_valid
        ones = np.ones_like(z_cam)
        pts_cam = np.stack([x_cam, y_cam, z_cam, ones], axis=1)  # Nx4

        # Transform to world frame
        pts_world = (camera_pose @ pts_cam.T).T[:, :3]  # Nx3

        # Get annotation values at valid pixels
        nerve_vals = nerve_mask[ys[valid], xs[valid]] if nerve_mask is not None else None
        polyp_vals = polyp_mask[ys[valid], xs[valid]] if polyp_mask is not None else None
        risk_vals = risk_scores[ys[valid], xs[valid]] if risk_scores is not None else None

        # Update voxels
        for i in range(len(pts_world)):
            voxel_idx = self.world_to_voxel(pts_world[i])
            if voxel_idx is None:
                continue

            vi, vj, vk = voxel_idx
            self.grid[vi, vj, vk] = self.OCCUPIED
            self.obs_count[vi, vj, vk] += 1
            n = self.obs_count[vi, vj, vk]

            # Incremental mean update for annotation layers
            if nerve_vals is not None:
                old = self.nerve_map[vi, vj, vk]
                self.nerve_map[vi, vj, vk] = old + (nerve_vals[i] - old) / n

            if polyp_vals is not None:
                old = self.polyp_map[vi, vj, vk]
                self.polyp_map[vi, vj, vk] = old + (polyp_vals[i] - old) / n

            if risk_vals is not None:
                old = self.risk_map[vi, vj, vk]
                self.risk_map[vi, vj, vk] = old + (risk_vals[i] - old) / n

        # Ray-carve free space between camera and occupied voxels
        cam_pos = camera_pose[:3, 3]
        cam_voxel = self.world_to_voxel(cam_pos)
        if cam_voxel is not None:
            # Mark camera position as free
            self.grid[cam_voxel[0], cam_voxel[1], cam_voxel[2]] = self.FREE

        self._total_updates += 1

    def get_nerve_points_3d(self, threshold: float = 0.5) -> np.ndarray:
        """Extract 3D positions of voxels classified as nerve.

        Returns:
            Nx3 array of nerve positions in world coordinates (mm).
        """
        nerve_voxels = np.argwhere(self.nerve_map > threshold)
        if len(nerve_voxels) == 0:
            return np.zeros((0, 3))
        return np.array([self.voxel_to_world(v) for v in nerve_voxels])

    def get_polyp_points_3d(self, threshold: float = 0.5) -> np.ndarray:
        """Extract 3D positions of voxels classified as polyp."""
        polyp_voxels = np.argwhere(self.polyp_map > threshold)
        if len(polyp_voxels) == 0:
            return np.zeros((0, 3))
        return np.array([self.voxel_to_world(v) for v in polyp_voxels])

    def get_occupied_points(self) -> np.ndarray:
        """Get all occupied voxel centers."""
        occ = np.argwhere(self.grid == self.OCCUPIED)
        if len(occ) == 0:
            return np.zeros((0, 3))
        return np.array([self.voxel_to_world(v) for v in occ])

    def is_free(self, point_mm: np.ndarray) -> bool:
        """Check if a world point is in known free space."""
        v = self.world_to_voxel(point_mm)
        if v is None:
            return False  # out of bounds = unknown = not safe
        return self.grid[v[0], v[1], v[2]] == self.FREE

    def nerve_distance(self, point_mm: np.ndarray) -> float:
        """Distance from point to nearest nerve voxel (mm)."""
        nerve_pts = self.get_nerve_points_3d()
        if len(nerve_pts) == 0:
            return float("inf")
        distances = np.linalg.norm(nerve_pts - point_mm, axis=1)
        return float(distances.min())

    def get_statistics(self) -> dict:
        """Get map statistics."""
        total_voxels = np.prod(self.dims)
        return {
            "total_voxels": int(total_voxels),
            "occupied": int((self.grid == self.OCCUPIED).sum()),
            "free": int((self.grid == self.FREE).sum()),
            "unknown": int((self.grid == self.UNKNOWN).sum()),
            "nerve_voxels": int((self.nerve_map > 0.5).sum()),
            "polyp_voxels": int((self.polyp_map > 0.5).sum()),
            "total_updates": self._total_updates,
            "voxel_size_mm": self.voxel_size,
            "grid_dims": self.dims.tolist(),
            "memory_mb": (
                self.grid.nbytes + self.nerve_map.nbytes +
                self.polyp_map.nbytes + self.risk_map.nbytes +
                self.obs_count.nbytes
            ) / 1e6,
        }

    def clear(self):
        """Reset the map."""
        self.grid[:] = self.UNKNOWN
        self.nerve_map[:] = 0.0
        self.polyp_map[:] = 0.0
        self.risk_map[:] = 0.0
        self.obs_count[:] = 0
        self._total_updates = 0
