"""
RRT* Path Planner with Nerve Avoidance
=======================================
Rapidly-exploring Random Tree Star (RRT*) for finding optimal
collision-free paths through the endoscopic workspace.

Constraints:
  - Hard: nerve regions are impassable (no-go zones)
  - Soft: prefer paths far from nerves (cost function)
  - Dynamic: replan when new anatomy is discovered by SLAM

The planner operates in 3D world coordinates (mm) using the
3D map from the SLAM module with nerve/polyp annotations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class PlannerNode:
    """A node in the RRT* tree."""
    position: np.ndarray    # [3] world coordinates (mm)
    parent_idx: int = -1    # index of parent in node list
    cost: float = 0.0       # cost from start to this node
    children: list[int] = field(default_factory=list)


@dataclass
class PlanResult:
    """Output of the path planner."""
    waypoints: np.ndarray          # Nx3 path waypoints (mm)
    total_cost: float              # path cost
    min_nerve_clearance_mm: float  # minimum distance to any nerve along path
    planning_time_ms: float        # computation time
    success: bool = True
    replan_needed: bool = False


class NerveAwareRRTStar:
    """RRT* planner that treats nerve regions as hard obstacles.

    Cost function combines path length with nerve proximity penalty:
        cost(edge) = distance(a, b) + λ * (1 / nerve_distance(midpoint))

    This encourages paths that stay far from nerves even when
    they're not directly blocked.
    """

    def __init__(
        self,
        workspace_bounds_mm: tuple[np.ndarray, np.ndarray] = None,
        step_size_mm: float = 5.0,
        max_iterations: int = 2000,
        goal_tolerance_mm: float = 10.0,
        safety_margin_mm: float = 5.0,
        nerve_proximity_weight: float = 50.0,
        rewire_radius_mm: float = 20.0,
        goal_bias: float = 0.1,
        max_planning_time_s: float = 0.5,
    ):
        if workspace_bounds_mm is None:
            # Default workspace: 200mm cube centered at origin
            self.bounds_min = np.array([-100, -100, 0], dtype=np.float64)
            self.bounds_max = np.array([100, 100, 300], dtype=np.float64)
        else:
            self.bounds_min = workspace_bounds_mm[0].astype(np.float64)
            self.bounds_max = workspace_bounds_mm[1].astype(np.float64)

        self.step_size = step_size_mm
        self.max_iterations = max_iterations
        self.goal_tolerance = goal_tolerance_mm
        self.safety_margin = safety_margin_mm
        self.nerve_weight = nerve_proximity_weight
        self.rewire_radius = rewire_radius_mm
        self.goal_bias = goal_bias
        self.max_time = max_planning_time_s

        # Obstacle data (nerve 3D points from SLAM)
        self._nerve_points: Optional[np.ndarray] = None   # Mx3
        self._polyp_points: Optional[np.ndarray] = None   # Px3

    def update_obstacles(
        self,
        nerve_points: Optional[np.ndarray] = None,
        polyp_points: Optional[np.ndarray] = None,
    ):
        """Update nerve and polyp positions from SLAM map.

        Called whenever the 3D map is updated with new observations.
        """
        self._nerve_points = nerve_points
        self._polyp_points = polyp_points

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
    ) -> PlanResult:
        """Plan a path from start to goal avoiding nerves.

        Args:
            start: [3] current endoscope tip position (mm)
            goal:  [3] target position (e.g. polyp location)

        Returns:
            PlanResult with waypoints and metadata.
        """
        t0 = time.time()
        start = start.astype(np.float64)
        goal = goal.astype(np.float64)

        # Check if start or goal is inside a nerve zone
        if self._in_nerve_zone(start):
            # Start is in danger zone — plan retreat first
            retreat_dir = self._nerve_gradient(start)
            start = start + retreat_dir * self.safety_margin * 2

        if self._in_nerve_zone(goal):
            return PlanResult(
                waypoints=np.array([start]),
                total_cost=float("inf"),
                min_nerve_clearance_mm=0.0,
                planning_time_ms=(time.time() - t0) * 1000,
                success=False,
            )

        # Initialize tree with start
        nodes: list[PlannerNode] = [PlannerNode(position=start, cost=0.0)]
        best_goal_idx = -1
        best_goal_cost = float("inf")

        for iteration in range(self.max_iterations):
            # Time limit
            if time.time() - t0 > self.max_time:
                break

            # Sample random point (with goal bias)
            if np.random.random() < self.goal_bias:
                sample = goal.copy()
            else:
                sample = self._random_sample()

            # Find nearest node
            nearest_idx = self._nearest(nodes, sample)
            nearest = nodes[nearest_idx]

            # Steer towards sample
            direction = sample - nearest.position
            dist = np.linalg.norm(direction)
            if dist < 1e-6:
                continue
            direction /= dist
            new_pos = nearest.position + direction * min(dist, self.step_size)

            # Check collision (nerve zone)
            if self._in_nerve_zone(new_pos):
                continue
            if not self._edge_clear(nearest.position, new_pos):
                continue

            # Compute cost
            edge_cost = self._edge_cost(nearest.position, new_pos)
            new_cost = nearest.cost + edge_cost

            # RRT* rewiring: find nearby nodes
            nearby_indices = self._near(nodes, new_pos, self.rewire_radius)

            # Choose best parent from nearby nodes
            best_parent = nearest_idx
            best_cost = new_cost

            for ni in nearby_indices:
                candidate_cost = nodes[ni].cost + self._edge_cost(nodes[ni].position, new_pos)
                if candidate_cost < best_cost and self._edge_clear(nodes[ni].position, new_pos):
                    best_parent = ni
                    best_cost = candidate_cost

            # Add new node
            new_node = PlannerNode(position=new_pos, parent_idx=best_parent, cost=best_cost)
            new_idx = len(nodes)
            nodes.append(new_node)
            nodes[best_parent].children.append(new_idx)

            # Rewire nearby nodes through new node if cheaper
            for ni in nearby_indices:
                rewired_cost = best_cost + self._edge_cost(new_pos, nodes[ni].position)
                if rewired_cost < nodes[ni].cost and self._edge_clear(new_pos, nodes[ni].position):
                    old_parent = nodes[ni].parent_idx
                    if old_parent >= 0:
                        nodes[old_parent].children = [c for c in nodes[old_parent].children if c != ni]
                    nodes[ni].parent_idx = new_idx
                    nodes[ni].cost = rewired_cost
                    new_node.children.append(ni)

            # Check if goal reached
            if np.linalg.norm(new_pos - goal) < self.goal_tolerance:
                if best_cost < best_goal_cost:
                    best_goal_idx = new_idx
                    best_goal_cost = best_cost

        # Extract path
        planning_time = (time.time() - t0) * 1000

        if best_goal_idx < 0:
            # No path found — return best partial path towards goal
            closest_idx = self._nearest(nodes, goal)
            waypoints = self._extract_path(nodes, closest_idx)
            return PlanResult(
                waypoints=waypoints,
                total_cost=nodes[closest_idx].cost,
                min_nerve_clearance_mm=self._path_min_clearance(waypoints),
                planning_time_ms=planning_time,
                success=False,
            )

        waypoints = self._extract_path(nodes, best_goal_idx)
        # Append exact goal
        waypoints = np.vstack([waypoints, goal.reshape(1, 3)])
        # Smooth path
        waypoints = self._smooth_path(waypoints)

        return PlanResult(
            waypoints=waypoints,
            total_cost=best_goal_cost,
            min_nerve_clearance_mm=self._path_min_clearance(waypoints),
            planning_time_ms=planning_time,
            success=True,
        )

    # ── Collision checking ──

    def _in_nerve_zone(self, point: np.ndarray) -> bool:
        """Check if point is within safety margin of any nerve."""
        if self._nerve_points is None or len(self._nerve_points) == 0:
            return False
        distances = np.linalg.norm(self._nerve_points - point, axis=1)
        return distances.min() < self.safety_margin

    def _nerve_distance(self, point: np.ndarray) -> float:
        """Distance from point to nearest nerve (mm)."""
        if self._nerve_points is None or len(self._nerve_points) == 0:
            return float("inf")
        distances = np.linalg.norm(self._nerve_points - point, axis=1)
        return float(distances.min())

    def _nerve_gradient(self, point: np.ndarray) -> np.ndarray:
        """Direction pointing away from nearest nerve (for retreat)."""
        if self._nerve_points is None or len(self._nerve_points) == 0:
            return np.array([0, 0, -1], dtype=np.float64)
        distances = np.linalg.norm(self._nerve_points - point, axis=1)
        nearest_nerve = self._nerve_points[distances.argmin()]
        direction = point - nearest_nerve
        norm = np.linalg.norm(direction)
        return direction / max(norm, 1e-6)

    def _edge_clear(self, a: np.ndarray, b: np.ndarray, num_checks: int = 5) -> bool:
        """Check if edge from a to b is collision-free (no nerve zones)."""
        for t in np.linspace(0, 1, num_checks):
            point = a + t * (b - a)
            if self._in_nerve_zone(point):
                return False
        return True

    # ── Cost function ──

    def _edge_cost(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cost of traversing edge from a to b.

        Combines Euclidean distance with nerve proximity penalty.
        """
        distance = np.linalg.norm(b - a)
        midpoint = (a + b) / 2
        nerve_dist = self._nerve_distance(midpoint)

        # Proximity penalty: inversely proportional to nerve distance
        if nerve_dist < self.safety_margin * 3:
            penalty = self.nerve_weight / max(nerve_dist, 0.1)
        else:
            penalty = 0.0

        return distance + penalty

    # ── Tree operations ──

    def _random_sample(self) -> np.ndarray:
        """Sample a random point in the workspace."""
        return np.random.uniform(self.bounds_min, self.bounds_max)

    def _nearest(self, nodes: list[PlannerNode], point: np.ndarray) -> int:
        """Find index of nearest node to point."""
        positions = np.array([n.position for n in nodes])
        distances = np.linalg.norm(positions - point, axis=1)
        return int(distances.argmin())

    def _near(self, nodes: list[PlannerNode], point: np.ndarray, radius: float) -> list[int]:
        """Find all node indices within radius of point."""
        positions = np.array([n.position for n in nodes])
        distances = np.linalg.norm(positions - point, axis=1)
        return list(np.where(distances < radius)[0])

    def _extract_path(self, nodes: list[PlannerNode], goal_idx: int) -> np.ndarray:
        """Trace path from goal back to start through parent pointers."""
        path = []
        idx = goal_idx
        while idx >= 0:
            path.append(nodes[idx].position)
            idx = nodes[idx].parent_idx
        path.reverse()
        return np.array(path)

    # ── Path post-processing ──

    def _smooth_path(self, waypoints: np.ndarray, iterations: int = 50) -> np.ndarray:
        """Shortcutting-based path smoothing.

        Randomly picks two points on the path and checks if the
        straight line between them is collision-free. If so, removes
        intermediate waypoints.
        """
        if len(waypoints) <= 2:
            return waypoints

        path = list(waypoints)

        for _ in range(iterations):
            if len(path) <= 2:
                break
            # Pick two random indices
            i = np.random.randint(0, len(path) - 2)
            j = np.random.randint(i + 2, len(path))

            if self._edge_clear(path[i], path[j], num_checks=10):
                # Remove intermediate points
                path = path[: i + 1] + path[j:]

        return np.array(path)

    def _path_min_clearance(self, waypoints: np.ndarray) -> float:
        """Compute minimum nerve clearance along entire path."""
        if len(waypoints) == 0:
            return float("inf")
        min_clearance = float("inf")
        for wp in waypoints:
            d = self._nerve_distance(wp)
            min_clearance = min(min_clearance, d)
        return min_clearance
