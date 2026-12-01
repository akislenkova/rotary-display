"""
Test Suite: Safety-Critical Components
=======================================
Tests for the components that must NEVER fail:
  - Safety controller state machine
  - Force sensor voting logic
  - Nerve proximity emergency stop
  - Watchdog timeout
  - Path planner collision avoidance
"""

import time
import numpy as np
import pytest


# ──────────────────────────────────────────────
# Safety controller tests
# ──────────────────────────────────────────────

class TestSafetyController:
    """Tests for the hardware safety controller."""

    def _make_controller(self, **kwargs):
        from hardware.safety_controller import SafetyController, SafetyLimits
        limits = SafetyLimits(**kwargs)
        return SafetyController(limits=limits)

    def test_starts_nominal(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller()
        assert sc.state == SafetyState.NOMINAL

    def test_force_limit_triggers_estop(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller(max_contact_force_n=0.5)
        sc.heartbeat()
        # Simulate all 3 sensors reading over limit
        sc.update_force_channel(0, 0.6, True)
        sc.update_force_channel(1, 0.6, True)
        sc.update_force_channel(2, 0.6, True)
        # Run one safety check cycle
        sc._check_safety()
        assert sc.state == SafetyState.EMERGENCY_STOP

    def test_nerve_proximity_estop(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller(emergency_stop_distance_mm=2.0)
        sc.heartbeat()
        sc.update_nerve_distance(1.5)  # closer than 2mm
        sc._check_safety()
        assert sc.state == SafetyState.EMERGENCY_STOP

    def test_nerve_caution_zone(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller(caution_distance_mm=15.0, warning_distance_mm=6.0)
        sc.heartbeat()
        sc.update_nerve_distance(10.0)  # between warning and caution
        sc._check_safety()
        assert sc.state == SafetyState.CAUTION

    def test_nerve_warning_zone(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller(warning_distance_mm=6.0, emergency_stop_distance_mm=2.0)
        sc.heartbeat()
        sc.update_nerve_distance(4.0)  # between estop and warning
        sc._check_safety()
        assert sc.state == SafetyState.WARNING

    def test_velocity_zeroed_on_estop(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller()
        sc.heartbeat()
        sc.set_velocity_command(np.array([5.0, 0.0, 0.0]), np.zeros(3))
        sc.press_e_stop()
        sc._apply_velocity_limits()
        assert np.allclose(sc.safe_velocity, 0.0)

    def test_velocity_limited_in_caution(self):
        sc = self._make_controller(
            nominal_max_velocity_mm_s=10.0,
            caution_max_velocity_mm_s=5.0,
            caution_distance_mm=15.0,
        )
        sc.heartbeat()
        sc.update_nerve_distance(12.0)
        sc._check_safety()
        sc.set_velocity_command(np.array([10.0, 0.0, 0.0]), np.zeros(3))
        sc._apply_velocity_limits()
        speed = np.linalg.norm(sc.safe_velocity)
        assert speed <= 5.0 + 0.01  # within caution limit

    def test_watchdog_timeout(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller(watchdog_timeout_ms=50)
        sc.heartbeat()
        # Don't send heartbeat for >50ms
        sc._last_heartbeat = time.time() - 0.1
        sc._check_safety()
        assert sc.state == SafetyState.EMERGENCY_STOP

    def test_force_voting_2oo3(self):
        sc = self._make_controller()
        # Two sensors agree at 0.3N, one outlier at 0.8N
        sc.update_force_channel(0, 0.3, True)
        sc.update_force_channel(1, 0.8, True)  # outlier
        sc.update_force_channel(2, 0.3, True)
        voted = sc._get_voted_force()
        assert abs(voted - 0.3) < 0.01  # median rejects outlier

    def test_force_voting_sensor_failure(self):
        sc = self._make_controller()
        # Only 2 valid sensors
        sc.update_force_channel(0, 0.3, True)
        sc.update_force_channel(1, 0.4, True)
        sc.update_force_channel(2, 0.0, False)  # failed
        voted = sc._get_voted_force()
        assert abs(voted - 0.4) < 0.01  # conservative: max of valid

    def test_resume_requires_safe_conditions(self):
        from hardware.safety_controller import SafetyState
        sc = self._make_controller()
        sc.press_e_stop()
        assert sc.state == SafetyState.EMERGENCY_STOP
        # Can't resume while e-stop pressed
        assert sc.acknowledge_and_resume() is False
        sc.release_e_stop()
        assert sc.acknowledge_and_resume() is True
        assert sc.state == SafetyState.NOMINAL


# ──────────────────────────────────────────────
# Path planner tests
# ──────────────────────────────────────────────

class TestPathPlanner:
    """Tests for RRT* nerve-avoidance path planner."""

    def _make_planner(self, **kwargs):
        from navigation.path_planning.rrt_star import NerveAwareRRTStar
        return NerveAwareRRTStar(**kwargs)

    def test_straight_path_no_obstacles(self):
        planner = self._make_planner(max_iterations=500)
        start = np.array([0.0, 0.0, 10.0])
        goal = np.array([0.0, 0.0, 50.0])
        result = planner.plan(start, goal)
        assert result.success
        assert len(result.waypoints) >= 2
        assert result.min_nerve_clearance_mm == float("inf")

    def test_avoids_nerve_obstacle(self):
        planner = self._make_planner(safety_margin_mm=5.0, max_iterations=2000)
        # Place nerve directly between start and goal
        nerve_pts = np.array([[0.0, 0.0, 30.0]])
        planner.update_obstacles(nerve_points=nerve_pts)

        start = np.array([0.0, 0.0, 10.0])
        goal = np.array([0.0, 0.0, 50.0])
        result = planner.plan(start, goal)

        if result.success:
            assert result.min_nerve_clearance_mm >= 4.0  # ~safety margin

    def test_rejects_goal_in_nerve_zone(self):
        planner = self._make_planner(safety_margin_mm=5.0)
        nerve_pts = np.array([[50.0, 50.0, 50.0]])
        planner.update_obstacles(nerve_points=nerve_pts)

        start = np.array([0.0, 0.0, 10.0])
        goal = np.array([50.0, 50.0, 50.0])  # exactly on nerve
        result = planner.plan(start, goal)
        assert not result.success

    def test_planning_time_limit(self):
        planner = self._make_planner(max_planning_time_s=0.1, max_iterations=100000)
        start = np.array([0.0, 0.0, 10.0])
        goal = np.array([90.0, 90.0, 290.0])
        result = planner.plan(start, goal)
        assert result.planning_time_ms < 200  # should respect time limit


# ──────────────────────────────────────────────
# Occupancy map tests
# ──────────────────────────────────────────────

class TestOccupancyMap:
    """Tests for the 3D voxel map."""

    def _make_map(self, **kwargs):
        from navigation.mapping.occupancy_map import OccupancyMap
        return OccupancyMap(**kwargs)

    def test_voxel_coordinate_roundtrip(self):
        occ = self._make_map(voxel_size_mm=2.0)
        world_pt = np.array([10.0, 20.0, 30.0])
        voxel = occ.world_to_voxel(world_pt)
        assert voxel is not None
        recovered = occ.voxel_to_world(voxel)
        # Should be within one voxel of original
        assert np.linalg.norm(recovered - world_pt) < 2.0 * np.sqrt(3)

    def test_out_of_bounds_returns_none(self):
        occ = self._make_map()
        far_point = np.array([9999.0, 9999.0, 9999.0])
        assert occ.world_to_voxel(far_point) is None

    def test_nerve_distance(self):
        occ = self._make_map(voxel_size_mm=1.0)
        # Manually set a nerve voxel
        voxel = occ.world_to_voxel(np.array([0.0, 0.0, 50.0]))
        if voxel is not None:
            occ.nerve_map[voxel[0], voxel[1], voxel[2]] = 1.0

        dist = occ.nerve_distance(np.array([0.0, 0.0, 55.0]))
        assert 4.0 < dist < 7.0  # ~5mm away

    def test_statistics(self):
        occ = self._make_map()
        stats = occ.get_statistics()
        assert stats["total_voxels"] > 0
        assert stats["occupied"] == 0
        assert stats["memory_mb"] > 0

    def test_clear_resets(self):
        occ = self._make_map()
        voxel = occ.world_to_voxel(np.array([0.0, 0.0, 50.0]))
        if voxel is not None:
            occ.grid[voxel[0], voxel[1], voxel[2]] = occ.OCCUPIED
            occ.nerve_map[voxel[0], voxel[1], voxel[2]] = 0.9
        occ.clear()
        assert occ.get_statistics()["occupied"] == 0
        assert occ.get_statistics()["nerve_voxels"] == 0
