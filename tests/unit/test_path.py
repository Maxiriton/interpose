"""The character's path (core/path.py) and its conversion to the models' root2d constraint
(backends/shared/convert.py). No Blender."""
import os
import sys
import unittest

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from backends.base import Backend, Capabilities  # noqa: E402
from backends.shared import convert  # noqa: E402
from core import path as core_path  # noqa: E402
from core import quat  # noqa: E402
from core.motion import GenerationRequest, Motion, Pose, RootPath  # noqa: E402
from core.path import GroundMap, Waypoint  # noqa: E402

from test_shared_convert import small_layout, turn_z  # noqa: E402


def l_path():
    """An L: 3 m along +X in 2 s, then 2 m along +Y in 2 s (30 fps), from (0, 0) on frame 1"""
    return [Waypoint(61, 3.0, 0.0), Waypoint(121, 3.0, 2.0)]


class TestAnchors(unittest.TestCase):
    def test_anchors(self):
        anchors = core_path.path_anchors(l_path(), 1, (0.0, 0.0), 121)
        np.testing.assert_allclose(anchors, [(1, 0, 0), (61, 3, 0), (121, 3, 2)])

    def test_no_waypoint_in_range(self):
        self.assertIsNone(core_path.path_anchors(l_path(), 1, (0.0, 0.0), 60))
        self.assertIsNone(core_path.path_anchors([], 1, (0.0, 0.0), 120))
        # A waypoint on the anchor's frame is where the character stands: ignored
        self.assertIsNone(core_path.path_anchors([Waypoint(1, 5.0, 5.0)], 1, (0.0, 0.0), 120))

    def test_key_poses(self):
        """A key pose between waypoints is an anchor; one on a waypoint's frame wins; one after the last waypoint
        isn't on the path"""
        keys = {31: (1.5, -0.2), 61: (2.9, 0.1), 150: (9.0, 9.0)}
        anchors = core_path.path_anchors(l_path(), 1, (0.0, 0.0), 160, keys)
        np.testing.assert_allclose(anchors, [(1, 0, 0), (31, 1.5, -0.2), (61, 2.9, 0.1), (121, 3, 2)])

    def test_outside_range(self):
        anchors = core_path.path_anchors(l_path() + [Waypoint(200, 0, 0)], 1, (0.0, 0.0), 121)
        self.assertEqual(anchors[-1, 0], 121)


class TestConflicts(unittest.TestCase):
    def test_waypoint_next_to_a_key_pose(self):
        """Storm's file: a waypoint on frame 65, 0.88 m from the key pose on frame 67 (13 m/s): a conflict"""
        waypoints = [Waypoint(65, 0.386, -2.580), Waypoint(117, 0.047, -5.829)]
        keys = {67: (-0.481, -2.729)}
        anchors = core_path.path_anchors(waypoints, 1, (-0.006, 0.008), 117, keys)
        conflicts = core_path.anchor_conflicts(anchors, [65, 117], 24)
        self.assertEqual([(c.waypoint, c.other) for c in conflicts], [(65, 67)])
        self.assertAlmostEqual(conflicts[0].distance, 0.880, places=2)
        self.assertAlmostEqual(conflicts[0].speed, 0.880 * 24 / 2, places=1)

    def test_reachable(self):
        """A walk, a run and two waypoints close together: no conflict (only a waypoint next to a key pose or the
        start counts)"""
        keys = {31: (1.5, -0.2), 61: (2.9, 0.1)}
        anchors = core_path.path_anchors(l_path() + [Waypoint(122, 30.0, 2.0)], 1, (0.0, 0.0), 160, keys)
        self.assertEqual(core_path.anchor_conflicts(anchors, [61, 121, 122], 30), [])

    def test_from_the_start(self):
        anchors = core_path.path_anchors([Waypoint(5, 3.0, 0.0)], 1, (0.0, 0.0), 10)
        conflicts = core_path.anchor_conflicts(anchors, [5], 30)
        self.assertEqual([(c.waypoint, c.other, round(c.speed)) for c in conflicts], [(5, 1, 22)])
        self.assertEqual(core_path.anchor_conflicts(None, [5], 30), [])

class TestPositions(unittest.TestCase):
    def test_hits_anchors(self):
        anchors = core_path.path_anchors(l_path(), 1, (0.0, 0.0), 121)
        positions = core_path.path_positions(anchors, [1, 61, 121])
        np.testing.assert_allclose(positions, [(0, 0), (3, 0), (3, 2)], atol=1e-9)

    def test_steady_pace(self):
        """Along a straight line the character moves the same distance each frame"""
        anchors = np.array([(1, 0, 0), (31, 3, 0)], dtype=float)
        frames, positions = core_path.dense_path(anchors)
        self.assertEqual(len(frames), 31)
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        np.testing.assert_allclose(steps, 0.1, atol=1e-3)
        np.testing.assert_allclose(positions[:, 1], 0.0, atol=1e-9)

    def test_smooth_corner(self):
        """The L's corner is rounded but the path stays near it, and no frame jumps"""
        anchors = core_path.path_anchors(l_path(), 1, (0.0, 0.0), 121)
        frames, positions = core_path.dense_path(anchors)
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        self.assertLess(steps.max(), 0.08)
        self.assertGreater(steps.min(), 0.02)
        # Never far outside the L's bounding box
        self.assertGreater(positions[:, 0].min(), -0.3)
        self.assertLess(positions[:, 0].max(), 3.5)

    def test_staying(self):
        """Two anchors on the same spot: the character stays"""
        anchors = np.array([(1, 1, 1), (11, 1, 1), (21, 2, 1)], dtype=float)
        positions = core_path.path_positions(anchors, np.arange(1, 12))
        np.testing.assert_allclose(positions, [(1, 1)] * 11)

    def test_clamped(self):
        anchors = np.array([(10, 0, 0), (20, 1, 0)], dtype=float)
        np.testing.assert_allclose(core_path.path_positions(anchors, [0, 30]), [(0, 0), (1, 0)])


class TestRequestPoints(unittest.TestCase):
    def test_dense(self):
        frames, points = core_path.request_points(l_path(), 1, (0.0, 0.0), 150)
        self.assertEqual((frames[0], frames[-1]), (1, 121))
        np.testing.assert_allclose(points[-1], (3, 2), atol=1e-9)

    def test_waypoints(self):
        frames, points = core_path.request_points(l_path() + [Waypoint(31, 9, 9)], 1, (0.0, 0.0), 150,
                                                  {31: (1.0, 0.0)}, dense=False)
        np.testing.assert_allclose(frames, [61, 121])
        np.testing.assert_allclose(points, [(3, 0), (3, 2)])

    def test_none(self):
        self.assertIsNone(core_path.request_points([], 1, (0.0, 0.0), 150))


class TestEditing(unittest.TestCase):
    def test_stroke(self):
        stroke = np.array([(0, 0), (1, 0), (2, 0), (2, 2)], dtype=float)
        points = core_path.stroke_waypoints(stroke, 1, 61, 30.0)
        self.assertEqual([p.frame for p in points], [1, 16, 31, 46, 61])
        # 4 m in 60 frames: 1 m per 15 frames
        np.testing.assert_allclose([(p.x, p.y) for p in points], [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)])

    def test_stroke_end(self):
        points = core_path.stroke_waypoints([(0, 0), (1, 0)], 1, 20, 30.0)
        self.assertEqual([p.frame for p in points], [1, 20])
        self.assertEqual(core_path.stroke_waypoints([(0, 0), (0, 0)], 1, 20, 30.0), [])
        self.assertEqual(core_path.stroke_waypoints([(0, 0), (1, 0)], 20, 20, 30.0), [])

    def test_replace_and_set(self):
        points = [Waypoint(10, 0, 0), Waypoint(20, 1, 0), Waypoint(40, 2, 0)]
        replaced = core_path.replace_waypoints(points, [Waypoint(25, 5, 5)], 15, 50)
        self.assertEqual([p.frame for p in replaced], [10, 25])
        moved = core_path.set_waypoint(points, 20, 3.0, 4.0)
        self.assertEqual(moved[1], Waypoint(20, 3.0, 4.0))
        added = core_path.set_waypoint(points, 30, 1.0, 1.0)
        self.assertEqual([p.frame for p in added], [10, 20, 30, 40])

    def test_nearest(self):
        points = [(0, 0), (10, 0), (10, 10)]
        self.assertEqual(core_path.nearest(points, (9, 1), 3), 1)
        self.assertIsNone(core_path.nearest(points, (5, 5), 3))
        self.assertIsNone(core_path.nearest([], (5, 5), 3))

    def test_ray_ground(self):
        self.assertEqual(core_path.ray_ground((1, 2, 5), (0, 0, -1)), (1, 2))
        np.testing.assert_allclose(core_path.ray_ground((0, 0, 2), (1, 0, -1)), (2, 0))
        self.assertIsNone(core_path.ray_ground((0, 0, 2), (1, 0, 0)))
        self.assertIsNone(core_path.ray_ground((0, 0, 2), (0, 0, 1)))

    def test_ground_map(self):
        mapping = GroundMap(0.5, (0.1, 0.0), (0.0, 0.02))
        points = np.array([(2.0, 3.0), (-1.0, 0.5)])
        np.testing.assert_allclose(mapping.to_model(points), [(0.95, 1.52), (-0.55, 0.27)])
        np.testing.assert_allclose(mapping.to_ground(mapping.to_model(points)), points)


def path_request(turn=0.0, dense=True, frames=(1, 121), path=None, key_frames=()):
    """A request on frames 1-121 at 30 fps, the character turned by `turn` and standing at (1, 2), with a path"""
    layout = small_layout()
    rotations = {n: tuple(turn_z(turn)) for n in layout.names}
    origin = Pose(rotations, (1.0, 2.0, 0.95))
    keys = {f: Pose(rotations, (1.0, 2.0, 0.95)) for f in key_frames}
    if path is None:
        path = RootPath([1.0, 61.0, 121.0], [(1.0, 2.0), (4.0, 2.0), (4.0, 4.0)], dense)
    return GenerationRequest(frames[0], frames[1], 30.0, keys, origin=origin, root_path=path)


class TestRootPathConstraint(unittest.TestCase):
    def test_dense(self):
        request = path_request()
        constraints, canonical, timing = convert.request_to_constraints(request, small_layout(), 30.0)
        self.assertEqual(len(constraints), 1)
        c = constraints[0]
        self.assertEqual(c["type"], "root2d")
        self.assertEqual(c["frame_indices"], list(range(121)))
        xz = np.array(c["smooth_root_2d"])
        # Canonical frame: starts at (0, 0); the character faces +Z there. Unturned, Blender's character faces -Y,
        # Blender +X is the model's +X... the frame turns it to face +Z: check distances and the turn instead
        np.testing.assert_allclose(xz[0], (0, 0), atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(xz[60]), 3.0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(xz[120] - xz[60]), 2.0, atol=1e-6)
        # A left turn of 90 degrees at the corner (the cross product's sign in the model's xz plane)
        a, b = xz[60] - xz[0], xz[120] - xz[60]
        self.assertAlmostEqual(abs(a[0] * b[1] - a[1] * b[0]), 6.0, places=5)

    def test_turned_character(self):
        """The path is moved into the canonical frame with the character: turning both changes nothing"""
        base = convert.request_to_constraints(path_request(), small_layout(), 30.0)[0][0]
        angle = 0.7
        rotation = turn_z(angle)
        points = [quat.rotate(rotation, np.array((x, y, 0.0)))[:2] for x, y in [(1, 2), (4, 2), (4, 4)]]
        request = path_request(turn=angle, path=RootPath([1.0, 61.0, 121.0], points))
        request.origin.root_position = tuple(quat.rotate(rotation, np.array((1.0, 2.0, 0.95))))
        turned = convert.request_to_constraints(request, small_layout(), 30.0)[0][0]
        np.testing.assert_allclose(turned["smooth_root_2d"], base["smooth_root_2d"], atol=1e-9)

    def test_waypoints(self):
        request = path_request(dense=False)
        c = convert.request_to_constraints(request, small_layout(), 30.0)[0][0]
        self.assertEqual(c["frame_indices"], [0, 60, 120])

    def test_scene_fps(self):
        """24 fps scene, 30 fps model: frame 49 (2 s) is model frame 60"""
        path = RootPath([1.0, 49.0, 97.0], [(1.0, 2.0), (4.0, 2.0), (4.0, 4.0)], dense=False)
        request = path_request(frames=(1, 97), path=path)
        request.fps = 24.0
        c = convert.request_to_constraints(request, small_layout(), 30.0)[0][0]
        self.assertEqual(c["frame_indices"], [0, 60, 120])
        path.dense = True
        c = convert.request_to_constraints(request, small_layout(), 30.0)[0][0]
        self.assertEqual(c["frame_indices"], list(range(121)))

    def test_key_poses_skipped(self):
        request = path_request(key_frames=(1, 61))
        constraints = convert.request_to_constraints(request, small_layout(), 30.0)[0]
        self.assertEqual([c["type"] for c in constraints], ["fullbody", "root2d"])
        indices = constraints[-1]["frame_indices"]
        self.assertNotIn(0, indices)
        self.assertNotIn(60, indices)
        self.assertEqual(len(indices), 119)

    def test_context_skipped(self):
        """A regenerated segment: the path starts on the motion before it, whose model frames are left out"""
        layout = small_layout()
        rotations = {n: (1.0, 0.0, 0.0, 0.0) for n in layout.names}
        before = Motion(30.0, 56, [Pose(rotations, (1.0, 2.0 - 0.01 * (60 - f), 0.95)) for f in range(56, 61)])
        path = RootPath([60.0, 90.0, 120.0], [(1.0, 2.0), (2.0, 2.0), (2.0, 3.0)])
        request = GenerationRequest(61, 120, 30.0, {}, origin=Pose(rotations, (1.0, 2.0, 0.95)),
                                    context_before=before, root_path=path)
        constraints = convert.request_to_constraints(request, layout, 30.0)[0]
        root2d = constraints[-1]
        # Model frames: 0-4 the context (frames 56-60), 5-64 the range; the path from frame 60 (model 4)
        self.assertEqual(root2d["frame_indices"], list(range(5, 65)))

    def test_no_frame_left(self):
        path = RootPath([1.0], [(1.0, 2.0)], dense=False)
        request = path_request(path=path, key_frames=(1,))
        constraints = convert.request_to_constraints(request, small_layout(), 30.0)[0]
        self.assertEqual([c["type"] for c in constraints], ["fullbody"])


class TestRequest(unittest.TestCase):
    def test_round_trip(self):
        request = path_request(dense=False)
        again = GenerationRequest.from_dict(request.to_dict())
        self.assertEqual(again.root_path, request.root_path)
        self.assertIsNone(GenerationRequest.from_dict(path_request().to_dict() | {"root_path": None}).root_path)

    def test_checks(self):
        with self.assertRaises(ValueError):
            RootPath([1.0, 1.0], [(0, 0), (1, 1)])
        with self.assertRaises(ValueError):
            RootPath([], [])
        with self.assertRaises(ValueError):
            path_request(path=RootPath([1.0, 200.0], [(0, 0), (1, 1)]))

    def test_capability(self):
        class NoPath(Backend):
            label = "No path"
            capabilities = Capabilities(min_key_poses=0)

        class WithPath(Backend):
            label = "Path"
            capabilities = Capabilities(min_key_poses=0, root_path=True)

        with self.assertRaises(ValueError):
            NoPath().check_request(path_request())
        WithPath().check_request(path_request())


if __name__ == "__main__":
    unittest.main()
