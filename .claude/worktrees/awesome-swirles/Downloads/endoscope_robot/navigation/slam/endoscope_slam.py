"""
Endoscopic Visual SLAM
======================
Lightweight SLAM system for real-time endoscope localization and 3D mapping.

Pipeline:
  1. Feature extraction (ORB or learned features from backbone)
  2. Frame-to-frame tracking (PnP with RANSAC)
  3. Local mapping (triangulate new 3D points)
  4. Loop closure detection (bag of words)
  5. Pose graph optimization (Levenberg-Marquardt)

Challenges specific to endoscopy:
  - Textureless surfaces → use depth from stereo/ML to bootstrap
  - Deformable tissue → short-baseline tracking, frequent re-init
  - Specular highlights → mask before feature extraction
  - Narrow FOV with sudden rotations → aggressive keyframe selection

Based on approaches from EndoSLAM and Endo-Depth-and-Motion.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class Keyframe:
    """A selected frame used as a reference in the map."""
    frame_id: int
    timestamp: float
    pose: np.ndarray                # 4x4 world-to-camera transform
    image: Optional[np.ndarray]     # grayscale
    depth: Optional[np.ndarray]     # dense depth in mm
    keypoints: Optional[np.ndarray] # Nx2 pixel coordinates
    descriptors: Optional[np.ndarray]
    point_ids: list[int] = field(default_factory=list)  # associated 3D point indices


@dataclass
class MapPoint:
    """A 3D point in the world map."""
    point_id: int
    position: np.ndarray        # [3] world coordinates (mm)
    normal: np.ndarray          # [3] viewing direction
    descriptor: np.ndarray      # best descriptor
    observations: int = 0       # number of keyframes observing this point
    is_nerve: bool = False      # flagged if near nerve segmentation
    is_polyp: bool = False      # flagged if near polyp detection
    confidence: float = 1.0


@dataclass
class SLAMState:
    """Current SLAM system state."""
    tracking_ok: bool = True
    num_keyframes: int = 0
    num_map_points: int = 0
    current_pose: Optional[np.ndarray] = None
    velocity: Optional[np.ndarray] = None    # for motion model prediction
    scale_factor: float = 1.0                # metric scale from depth
    frames_since_keyframe: int = 0


class EndoscopeSLAM:
    """Visual SLAM system tailored for endoscopic navigation.

    Uses depth predictions from the navigation head to resolve
    monocular scale ambiguity and bootstrap 3D point triangulation.
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        min_keyframe_interval: int = 5,
        max_keyframe_interval: int = 30,
        min_tracked_points: int = 30,
        keyframe_rotation_threshold_deg: float = 15.0,
        keyframe_translation_threshold_mm: float = 10.0,
        max_keyframes: int = 200,
        max_map_points: int = 50000,
        feature_type: str = "orb",
        num_features: int = 1000,
    ):
        self.K = camera_matrix
        self.min_kf_interval = min_keyframe_interval
        self.max_kf_interval = max_keyframe_interval
        self.min_tracked = min_tracked_points
        self.kf_rot_threshold = np.radians(keyframe_rotation_threshold_deg)
        self.kf_trans_threshold = keyframe_translation_threshold_mm
        self.max_keyframes = max_keyframes
        self.max_map_points = max_map_points

        # Feature detector
        self._detector = None
        self._matcher = None
        if cv2 is not None:
            if feature_type == "orb":
                self._detector = cv2.ORB_create(nfeatures=num_features)
                self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            elif feature_type == "sift":
                self._detector = cv2.SIFT_create(nfeatures=num_features)
                self._matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        # Map storage
        self.keyframes: list[Keyframe] = []
        self.map_points: list[MapPoint] = []
        self._next_point_id = 0

        # State
        self.state = SLAMState()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_keypoints = None
        self._prev_descriptors = None
        self._frame_count = 0

        # Pose history for trajectory
        self.trajectory: list[np.ndarray] = []

    def process_frame(
        self,
        image: np.ndarray,
        depth: Optional[np.ndarray] = None,
        nerve_mask: Optional[np.ndarray] = None,
        polyp_mask: Optional[np.ndarray] = None,
    ) -> SLAMState:
        """Process a new frame through the SLAM pipeline.

        Args:
            image: BGR or grayscale frame
            depth: dense depth map in mm (from navigation head)
            nerve_mask: binary nerve mask (to flag map points)
            polyp_mask: binary polyp mask (to flag map points)

        Returns:
            Updated SLAM state with current pose estimate.
        """
        self._frame_count += 1

        # Convert to grayscale
        if cv2 is not None and len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Mask specular highlights before feature extraction
        gray = self._mask_specularities(gray)

        # Extract features
        keypoints, descriptors = self._extract_features(gray)

        if self._prev_gray is None:
            # First frame: initialize
            self._initialize(gray, keypoints, descriptors, depth)
            return self.state

        # Track: match features to previous frame
        matches, inlier_mask = self._track(keypoints, descriptors)

        if matches is None or len(matches) < self.min_tracked:
            # Tracking lost
            self.state.tracking_ok = False
            self.state.frames_since_keyframe += 1
            self._prev_gray = gray
            self._prev_keypoints = keypoints
            self._prev_descriptors = descriptors
            return self.state

        # Estimate relative pose (PnP if we have 3D-2D correspondences, else Essential)
        relative_pose = self._estimate_pose(matches, keypoints, inlier_mask, depth)

        if relative_pose is not None:
            # Update current pose
            if self.state.current_pose is not None:
                self.state.current_pose = self.state.current_pose @ relative_pose
            else:
                self.state.current_pose = relative_pose

            self.trajectory.append(self.state.current_pose.copy())
            self.state.tracking_ok = True

            # Compute velocity for motion model
            if len(self.trajectory) >= 2:
                self.state.velocity = relative_pose[:3, 3]
        else:
            self.state.tracking_ok = False

        self.state.frames_since_keyframe += 1

        # Decide if we need a new keyframe
        if self._should_create_keyframe(relative_pose, len(matches)):
            self._create_keyframe(gray, keypoints, descriptors, depth, nerve_mask, polyp_mask)

        # Update previous
        self._prev_gray = gray
        self._prev_keypoints = keypoints
        self._prev_descriptors = descriptors

        return self.state

    def get_map_as_pointcloud(self) -> np.ndarray:
        """Export map points as Nx3 numpy array (mm coordinates)."""
        if not self.map_points:
            return np.zeros((0, 3))
        return np.array([p.position for p in self.map_points])

    def get_nerve_points(self) -> np.ndarray:
        """Get 3D positions of map points flagged as near nerves."""
        nerve_pts = [p.position for p in self.map_points if p.is_nerve]
        return np.array(nerve_pts) if nerve_pts else np.zeros((0, 3))

    def get_polyp_points(self) -> np.ndarray:
        """Get 3D positions of map points flagged as near polyps."""
        polyp_pts = [p.position for p in self.map_points if p.is_polyp]
        return np.array(polyp_pts) if polyp_pts else np.zeros((0, 3))

    def reset(self):
        """Reset SLAM state (e.g. after tracking failure or scene change)."""
        self.keyframes.clear()
        self.map_points.clear()
        self._next_point_id = 0
        self.state = SLAMState()
        self._prev_gray = None
        self._prev_keypoints = None
        self._prev_descriptors = None
        self.trajectory.clear()

    # ── Internal methods ──

    def _mask_specularities(self, gray: np.ndarray) -> np.ndarray:
        """Mask specular highlights (very bright spots common in endoscopy)."""
        if cv2 is None:
            return gray
        # Threshold very bright pixels
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        # Dilate slightly
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        # Inpaint to fill highlights
        result = cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA)
        return result

    def _extract_features(
        self, gray: np.ndarray
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract keypoints and descriptors."""
        if self._detector is None:
            return None, None
        kps, descs = self._detector.detectAndCompute(gray, None)
        if kps is None or len(kps) == 0:
            return None, None
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        return pts, descs

    def _track(
        self,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
    ) -> tuple[Optional[list], Optional[np.ndarray]]:
        """Match current features to previous frame."""
        if (self._prev_descriptors is None or descriptors is None
                or self._matcher is None):
            return None, None

        try:
            raw_matches = self._matcher.knnMatch(self._prev_descriptors, descriptors, k=2)
        except cv2.error:
            return None, None

        # Lowe's ratio test
        good = []
        for m_pair in raw_matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < 8:
            return None, None

        # Geometric verification with fundamental matrix
        prev_pts = self._prev_keypoints[[m.queryIdx for m in good]]
        curr_pts = keypoints[[m.trainIdx for m in good]]

        F, inlier_mask = cv2.findFundamentalMat(prev_pts, curr_pts, cv2.FM_RANSAC, 3.0)
        if inlier_mask is None:
            return good, None

        inlier_mask = inlier_mask.ravel().astype(bool)
        return good, inlier_mask

    def _estimate_pose(
        self,
        matches: list,
        keypoints: np.ndarray,
        inlier_mask: Optional[np.ndarray],
        depth: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Estimate relative camera pose from matches."""
        if cv2 is None or matches is None:
            return None

        prev_pts = self._prev_keypoints[[m.queryIdx for m in matches]]
        curr_pts = keypoints[[m.trainIdx for m in matches]]

        if inlier_mask is not None:
            prev_pts = prev_pts[inlier_mask]
            curr_pts = curr_pts[inlier_mask]

        if len(prev_pts) < 5:
            return None

        # If depth available: use PnP (3D-2D)
        if depth is not None:
            return self._estimate_pose_pnp(prev_pts, curr_pts, depth)

        # Otherwise: use essential matrix (2D-2D, up to scale)
        return self._estimate_pose_essential(prev_pts, curr_pts)

    def _estimate_pose_pnp(
        self,
        prev_pts: np.ndarray,
        curr_pts: np.ndarray,
        depth: np.ndarray,
    ) -> Optional[np.ndarray]:
        """PnP pose estimation using depth to get 3D-2D correspondences."""
        h, w = depth.shape[:2]
        pts_3d = []
        pts_2d = []

        for prev_p, curr_p in zip(prev_pts, curr_pts):
            px, py = int(prev_p[0]), int(prev_p[1])
            if 0 <= px < w and 0 <= py < h:
                d = depth[py, px]
                if d > 0:
                    # Back-project to 3D using camera intrinsics
                    x3d = (px - self.K[0, 2]) * d / self.K[0, 0]
                    y3d = (py - self.K[1, 2]) * d / self.K[1, 1]
                    pts_3d.append([x3d, y3d, d])
                    pts_2d.append(curr_p)

        if len(pts_3d) < 6:
            return self._estimate_pose_essential(prev_pts, curr_pts)

        pts_3d = np.array(pts_3d, dtype=np.float64)
        pts_2d = np.array(pts_2d, dtype=np.float64)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, self.K, None,
            iterationsCount=200,
            reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or inliers is None or len(inliers) < 6:
            return None

        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = tvec.ravel()
        self.state.scale_factor = 1.0  # depth gives metric scale
        return T

    def _estimate_pose_essential(
        self, prev_pts: np.ndarray, curr_pts: np.ndarray
    ) -> Optional[np.ndarray]:
        """Essential matrix pose estimation (scale ambiguous without depth)."""
        E, mask = cv2.findEssentialMat(prev_pts, curr_pts, self.K, cv2.RANSAC, 0.999, 1.0)
        if E is None:
            return None

        _, R, t, mask2 = cv2.recoverPose(E, prev_pts, curr_pts, self.K, mask=mask)

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.ravel() * self.state.scale_factor
        return T

    def _should_create_keyframe(
        self, relative_pose: Optional[np.ndarray], num_matches: int
    ) -> bool:
        """Decide whether current frame should become a keyframe."""
        if self.state.frames_since_keyframe < self.min_kf_interval:
            return False
        if self.state.frames_since_keyframe >= self.max_kf_interval:
            return True
        if not self.state.tracking_ok:
            return True
        if num_matches < self.min_tracked * 1.5:
            return True

        if relative_pose is not None:
            # Check rotation magnitude
            R = relative_pose[:3, :3]
            angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
            if angle > self.kf_rot_threshold:
                return True

            # Check translation magnitude
            t = np.linalg.norm(relative_pose[:3, 3])
            if t > self.kf_trans_threshold:
                return True

        return False

    def _create_keyframe(
        self,
        gray: np.ndarray,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
        depth: Optional[np.ndarray],
        nerve_mask: Optional[np.ndarray],
        polyp_mask: Optional[np.ndarray],
    ):
        """Create a new keyframe and add 3D points to the map."""
        kf = Keyframe(
            frame_id=self._frame_count,
            timestamp=time.time(),
            pose=self.state.current_pose.copy() if self.state.current_pose is not None else np.eye(4),
            image=gray.copy(),
            depth=depth.copy() if depth is not None else None,
            keypoints=keypoints.copy() if keypoints is not None else None,
            descriptors=descriptors.copy() if descriptors is not None else None,
        )

        # Triangulate new 3D points from depth
        if depth is not None and keypoints is not None:
            h, w = depth.shape[:2]
            pose_inv = np.linalg.inv(kf.pose)

            for i, (px, py) in enumerate(keypoints):
                ix, iy = int(px), int(py)
                if 0 <= ix < w and 0 <= iy < h:
                    d = depth[iy, ix]
                    if d > 0:
                        # Back-project and transform to world frame
                        x_cam = (ix - self.K[0, 2]) * d / self.K[0, 0]
                        y_cam = (iy - self.K[1, 2]) * d / self.K[1, 1]
                        pt_cam = np.array([x_cam, y_cam, d, 1.0])
                        pt_world = (pose_inv @ pt_cam)[:3]

                        # Check if near nerve or polyp
                        is_nerve = nerve_mask is not None and nerve_mask[iy, ix] > 0
                        is_polyp = polyp_mask is not None and polyp_mask[iy, ix] > 0

                        mp = MapPoint(
                            point_id=self._next_point_id,
                            position=pt_world,
                            normal=kf.pose[:3, 2],  # camera z-axis as viewing direction
                            descriptor=descriptors[i] if descriptors is not None else np.zeros(32),
                            observations=1,
                            is_nerve=is_nerve,
                            is_polyp=is_polyp,
                        )
                        self.map_points.append(mp)
                        kf.point_ids.append(self._next_point_id)
                        self._next_point_id += 1

        self.keyframes.append(kf)
        self.state.num_keyframes = len(self.keyframes)
        self.state.num_map_points = len(self.map_points)
        self.state.frames_since_keyframe = 0

        # Prune old keyframes if too many
        if len(self.keyframes) > self.max_keyframes:
            self._prune_keyframes()

    def _prune_keyframes(self):
        """Remove oldest keyframes while keeping every Nth for global coverage."""
        keep_every = 5
        pruned = []
        for i, kf in enumerate(self.keyframes):
            if i >= len(self.keyframes) - 20 or i % keep_every == 0:
                pruned.append(kf)
        self.keyframes = pruned
        self.state.num_keyframes = len(self.keyframes)

    def _initialize(
        self,
        gray: np.ndarray,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
        depth: Optional[np.ndarray],
    ):
        """Initialize SLAM with first frame."""
        self.state.current_pose = np.eye(4)
        self.trajectory.append(self.state.current_pose.copy())
        self._prev_gray = gray
        self._prev_keypoints = keypoints
        self._prev_descriptors = descriptors
        self._create_keyframe(gray, keypoints, descriptors, depth, None, None)
        self.state.tracking_ok = True
