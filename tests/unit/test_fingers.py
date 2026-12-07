"""The fingers: roles, the rig profile's hand controls, and core.fingers (re-timing on the hand's motion, fading into
the animator's keys, the metric). No bpy.

Run with Blender's Python (tests/run_tests.py does it), from the repository root:
    <blender>/5.2/python/bin/python.exe -I -m unittest discover -s tests/unit
"""
import math
import os
import sys
import unittest

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from backends.interpolate.generate import stand_in_fingers  # noqa: E402
from backends.interpolate.skeleton import skeleton  # noqa: E402
from core import fingers, quat, roles  # noqa: E402
from core.profile import RigProfile, RoleBinding  # noqa: E402


class TestFingerRoles(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(len(roles.FINGER_ROLES), 38)
        self.assertEqual(len(roles.BODY_ROLES), 23)
        self.assertEqual(len(roles.ROLES), 61)
        self.assertEqual(len(roles.finger_roles("L")), 19)
        self.assertTrue(all(role.group == roles.HAND and role.default_offset_mode == "ROLL" and not role.required
                            for role in roles.FINGER_ROLES))
        self.assertTrue(roles.is_finger_role("index_0.L") and roles.is_finger_role("thumb_3.R"))
        self.assertFalse(roles.is_finger_role("hand.L") or roles.is_finger_role("thumb_0.L"))
        self.assertEqual(roles.get_role("pinky_0.R").label, "Pinky Metacarpal (R)")
        self.assertEqual(roles.get_role("middle_2.L").label, "Middle 2 (L)")
        # No finger role is required: a rig without fingers is set up as before
        self.assertEqual(roles.missing_required([r.id for r in roles.BODY_ROLES]), [])

    def test_soma_fingers(self):
        from backends.shared.soma import FINGER_JOINT_MAP, JOINT_MAP
        self.assertEqual(sorted(FINGER_JOINT_MAP), sorted(role.id for role in roles.FINGER_ROLES))
        self.assertFalse(set(FINGER_JOINT_MAP) & set(JOINT_MAP))
        # SOMA's Index1 is the metacarpal; its thumb has three bones
        self.assertEqual((FINGER_JOINT_MAP["index_0.L"], FINGER_JOINT_MAP["index_3.L"], FINGER_JOINT_MAP["thumb_1.R"]),
                         ("LeftHandIndex1", "LeftHandIndex4", "RightHandThumb1"))


class TestHandControls(unittest.TestCase):
    def profile(self):
        return RigProfile(
            roles=[RoleBinding("hips", "ORG-hips", "torso"), RoleBinding("hand.L", "ORG-hand.L", "hand_fk.L"),
                   RoleBinding("index_1.L", "ORG-f_index.01.L", "f_index.01.L"),
                   RoleBinding("index_0.L", "ORG-palm.01.L", ""),
                   RoleBinding("thumb_1.R", "ORG-thumb.01.R", "thumb.01.R")],
            hand_controls={"L": ["f_index.01_master.L", "palm.L"], "R": ["thumb.01_master.R"]})

    def test_controls(self):
        profile = self.profile()
        self.assertEqual(profile.finger_controls("L"), ["f_index.01.L", "f_index.01_master.L", "palm.L"])
        self.assertEqual(profile.finger_controls("R"), ["thumb.01.R", "thumb.01_master.R"])
        # Only the body's controls make key poses
        self.assertEqual(profile.body_controls(), ["torso", "hand_fk.L"])

    def test_round_trip(self):
        profile = self.profile()
        data = profile.to_dict()
        self.assertEqual(data["hand_controls"], {"L": ["f_index.01_master.L", "palm.L"], "R": ["thumb.01_master.R"]})
        self.assertEqual(RigProfile.from_dict(data).hand_controls, profile.hand_controls)
        # A profile without hand controls doesn't write them, and reads as before
        del data["hand_controls"]
        self.assertEqual(RigProfile.from_dict(data).hand_controls, {})
        self.assertNotIn("hand_controls", RigProfile.from_dict(data).to_dict())

    def test_wrong_side(self):
        data = self.profile().to_dict()
        data["hand_controls"] = {"Left": ["palm.L"]}
        with self.assertRaises(ValueError):
            RigProfile.from_dict(data)
        data["hand_controls"] = ["palm.L"]
        with self.assertRaises(ValueError):
            RigProfile.from_dict(data)

    def test_presets(self):
        for name, count in (("rigify_human", 61), ("auto_rig_pro", 60), ("cloudrig", 60)):
            with open(os.path.join(REPO, "presets", f"{name}.json"), encoding="utf-8") as f:
                import json
                profile = RigProfile.from_dict(json.load(f))
            self.assertEqual(len(profile.roles), count, name)
            for side in roles.SIDES:
                fingers_written = [b for b in profile.roles if roles.is_finger_role(b.role) and b.role.endswith(side)
                                   and b.write_bone]
                self.assertGreaterEqual(len(fingers_written), 15, name)
            self.assertFalse(set(profile.body_controls()) & set(profile.finger_controls("L")), name)


class TestIntervals(unittest.TestCase):
    def test_key_intervals(self):
        self.assertEqual(fingers.key_intervals([1, 30, 60, 90], 1, 120), [(1, 30), (30, 60), (60, 90)])
        self.assertEqual(fingers.key_intervals([1, 30, 60, 90], 40, 50), [(30, 60)])
        # An interval with no frame strictly inside the range written isn't re-timed
        self.assertEqual(fingers.key_intervals([1, 30], 30, 50), [])
        self.assertEqual(fingers.key_intervals([1, 30], 29, 50), [(1, 30)])
        self.assertEqual(fingers.key_intervals([5], 1, 50), [])

    def test_span(self):
        self.assertEqual(fingers.span(10, 50, 1, 120), (10, 50))
        # A segment inside the interval: the frames next to it, kept, bound the progress
        self.assertEqual(fingers.span(10, 50, 20, 30), (19, 31))


class TestProgress(unittest.TestCase):
    def test_follows_the_hand(self):
        # The hand moves on the first third, then holds still
        speeds = np.concatenate((np.full(31, 1.0), np.zeros(60)))
        p = fingers.progress(speeds)
        self.assertAlmostEqual(p[0], 0.0)
        self.assertAlmostEqual(p[-1], 1.0)
        self.assertTrue(np.all(np.diff(p) >= 0.0))
        # Most of the change is done while the hand moves; time keeps a little of it for the hold
        self.assertGreater(p[30], 0.85)
        self.assertLess(p[30], 0.95)

    def test_still_hand_follows_time(self):
        p = fingers.progress(np.full(11, 0.001))
        np.testing.assert_allclose(p, np.linspace(0.0, 1.0, 11), atol=1e-12)

    def test_bounds(self):
        p = fingers.progress(np.ones(5), 0.2, 0.6)
        np.testing.assert_allclose(p, (0.2, 0.3, 0.4, 0.5, 0.6), atol=1e-12)

    def test_speeds(self):
        # A hand moving at 1 m/s along X, at 30 fps: its two points 1 m/s each
        frames = range(10, 20)
        points = {f: np.array([[f / 30.0, 0.0, 0.0], [f / 30.0, 0.1, 0.0]]) for f in frames}
        speeds = fingers.frame_speeds(points, 30.0)
        np.testing.assert_allclose([speeds[f] for f in frames], 2.0, atol=1e-9)
        # Frames not known take the nearest known frame's speed
        np.testing.assert_allclose(fingers.speeds_on({1: 1.0, 2: 2.0, 10: 5.0}, [0, 1, 5, 7, 12]),
                                   (1.0, 1.0, 2.0, 5.0, 5.0))
        np.testing.assert_allclose(fingers.speeds_on({}, [1, 2]), (0.0, 0.0))
        # Two runs of frames: computed apart, the gap between them isn't a jump
        points = {f: np.zeros((1, 3)) for f in range(1, 5)}
        points.update({f: np.ones((1, 3)) for f in range(8, 12)})
        self.assertTrue(all(v < 1e-9 for v in fingers.frame_speeds(points, 30.0).values()))

    def test_smoothing(self):
        values = np.zeros(21)
        values[10] = 1.0
        smoothed = fingers.smooth(values, 2.0)
        self.assertAlmostEqual(smoothed.sum(), 1.0, places=6)
        self.assertLess(smoothed[10], 0.25)
        np.testing.assert_allclose(fingers.smooth(values, 0.0), values)


class TestRecover(unittest.TestCase):
    def test_monotonic(self):
        grid = np.linspace(0.0, 1.0, 101)
        samples = np.stack((grid ** 2, 2.0 * grid), axis=1)
        self.assertAlmostEqual(fingers.recover_progress(samples, (0.25, 1.0), grid, 0.0), 0.5)

    def test_curve_coming_back(self):
        # The same values twice: the progress nearest the one expected
        grid = np.linspace(0.0, 1.0, 101)
        samples = np.sin(np.pi * grid)[:, None]
        value = math.sin(np.pi * 0.2)
        self.assertAlmostEqual(fingers.recover_progress(samples, (value,), grid, 0.1), 0.2)
        self.assertAlmostEqual(fingers.recover_progress(samples, (value,), grid, 0.9), 0.8)


class TestFade(unittest.TestCase):
    def test_weights(self):
        w = fingers.fade_weights([10, 11, 13, 15, 20], [10], 5.0)
        np.testing.assert_allclose(w[[0, 3, 4]], (1.0, 0.0, 0.0))
        self.assertTrue(1.0 > w[1] > w[2] > 0.0)
        np.testing.assert_allclose(fingers.fade_weights([1, 2], [], 5.0), (0.0, 0.0))

    def test_blend(self):
        generated = np.array([[0.0, 1.0], [0.0, 1.0]])
        user = np.array([[1.0, 1.0], [1.0, 3.0]])
        np.testing.assert_allclose(fingers.blend(generated, user, (0.0, 0.5)), [[0.0, 1.0], [0.5, 2.0]])

    def test_blend_quaternions(self):
        q = quat.from_axis_angle(np.array([[0.0, 0.0, 0.4]]))
        # The user's quaternion stored with the other sign: the same rotation, blended the short way
        out = fingers.blend(q, -q, (0.5,), quaternion=True)
        np.testing.assert_allclose(out, q, atol=1e-12)
        target = quat.from_axis_angle(np.array([[0.0, 0.0, 0.8]]))
        out = fingers.blend(q, target, (0.5,), quaternion=True)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0)
        self.assertAlmostEqual(float(quat.to_axis_angle(out)[0, 2]), 0.6, places=3)


class TestStillShare(unittest.TestCase):
    def test_share(self):
        speeds = np.concatenate((np.ones(30), np.zeros(31)))
        # Fingers moving evenly over the whole time: about half of their motion while the hand holds still
        even = np.linspace(0.0, 1.0, 61)[:, None]
        self.assertAlmostEqual(fingers.still_share(even, speeds), 30 / 60, places=6)
        # Fingers done when the hand stops
        early = np.minimum(np.arange(61) / 29.0, 1.0)[:, None]
        self.assertAlmostEqual(fingers.still_share(early, speeds), 0.0)
        self.assertEqual(fingers.still_share(np.zeros((61, 2)), speeds), 0.0)


class TestHandPoints(unittest.TestCase):
    """A chain root -> chest -> hand: the hand relative to the chest doesn't see the body's turns and steps"""
    names = ["root", "chest", "hand"]
    parents = [-1, 0, 1]
    rest = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.4], [0.5, 0.0, 1.4]])

    def test_body_motion_taken_out(self):
        count = 5
        turn = quat.from_axis_angle(np.outer(np.linspace(0.0, 1.0, count), (0.0, 0.0, 1.0)))
        rotations = {"root": turn, "chest": turn, "hand": turn}
        roots = np.outer(np.arange(count), (0.3, 0.0, 0.0)) + (0.0, 0.0, 1.0)
        points = fingers.hand_points(self.names, self.parents, self.rest, rotations, roots, "hand", "chest",
                                     (0.7, 0.0, 1.4))
        np.testing.assert_allclose(points[:, 0], np.tile((0.5, 0.0, 0.0), (count, 1)), atol=1e-12)
        np.testing.assert_allclose(points[:, 1], np.tile((0.7, 0.0, 0.0), (count, 1)), atol=1e-12)
        self.assertTrue(np.all(fingers.hand_speed(points, 30.0) < 1e-9))

    def test_hand_turning(self):
        count = 5
        identity = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
        turn = quat.from_axis_angle(np.outer(np.linspace(0.0, 1.0, count), (0.0, 0.0, 1.0)))
        points = fingers.hand_points(self.names, self.parents, self.rest, {"root": identity, "hand": turn},
                                     np.tile((0.0, 0.0, 1.0), (count, 1)), "hand", "chest", (0.7, 0.0, 1.4))
        # The wrist stays, the hand's tail turns around it
        np.testing.assert_allclose(points[:, 0], np.tile((0.5, 0.0, 0.0), (count, 1)), atol=1e-12)
        np.testing.assert_allclose(points[-1, 1], (0.5 + 0.2 * math.cos(1.0), 0.2 * math.sin(1.0), 0.0), atol=1e-12)


class TestPalm(unittest.TestCase):
    """A hand turned by its palm: the roll measured on the palms' normals, the pairs carrying the knuckles"""

    def test_palm_roll(self):
        from core.retarget.pairs import palm_roll
        self.assertAlmostEqual(palm_roll((0.0, 0.1, 1.0), (0.0, -0.2, 1.0)), 0.0)
        for angle in (0.3, -1.2, 2.5):
            # The source's normal is the target's turned by `angle` about Y: (x, z) -> (x cos + z sin, -x sin + z cos)
            target = (0.6, 0.1, 0.8)
            source = (target[0] * math.cos(angle) + target[2] * math.sin(angle), 0.4,
                      -target[0] * math.sin(angle) + target[2] * math.cos(angle))
            self.assertAlmostEqual(palm_roll(source, target), angle)
            # The reverse pair turns back
            self.assertAlmostEqual(palm_roll(target, source), -angle)
        # A normal along the bone gives no roll
        self.assertIsNone(palm_roll((0.0, 1.0, 0.01), (1.0, 0.0, 0.0)))

    def profile(self, offset_mode="ROLL", pinky=True):
        bindings = [RoleBinding("hips", "ORG-hips", "torso"),
                    RoleBinding("hand.L", "ORG-hand.L", "hand_fk.L", offset_mode=offset_mode),
                    RoleBinding("hand.R", "ORG-hand.R", "hand_fk.R"),
                    RoleBinding("index_1.L", "ORG-f_index.01.L", "f_index.01.L"),
                    RoleBinding("index_1.R", "ORG-f_index.01.R", "f_index.01.R")]
        if pinky:
            bindings.append(RoleBinding("pinky_1.L", "ORG-f_pinky.01.L", "f_pinky.01.L"))
        return RigProfile(roles=bindings)

    def test_compose(self):
        from core import profile as core_profile
        joints = {"hips": "Hips", "hand.L": "LeftHand", "hand.R": "RightHand"}
        knuckles = {"index_1.L": "LeftHandIndex2", "pinky_1.L": "LeftHandPinky2", "index_1.R": "RightHandIndex2",
                    "pinky_1.R": "RightHandPinky2"}

        def palms(profile, direction, joint_map=joints, rest=None):
            return {pair.source if direction == core_profile.TO_MODEL else pair.target: pair.palm
                    for pair in core_profile.compose(profile, joint_map, direction, rest_joint_map=rest)}

        # The knuckles the model's skeleton has but doesn't move, from rest_joint_map
        to_model = palms(self.profile(), core_profile.TO_MODEL, rest=knuckles)
        self.assertEqual(to_model["ORG-hand.L"], (("ORG-f_index.01.L", "ORG-f_pinky.01.L"),
                                                  ("LeftHandIndex2", "LeftHandPinky2")))
        # The right pinky isn't mapped on the rig; the fingers themselves aren't paired (not in the joint map)
        self.assertEqual((to_model["ORG-hand.R"], to_model["ORG-hips"]), (None, None))
        self.assertEqual(set(to_model), {"ORG-hips", "ORG-hand.L", "ORG-hand.R"})
        from_model = palms(self.profile(), core_profile.FROM_MODEL, rest=knuckles)
        self.assertEqual(from_model["hand_fk.L"], (("LeftHandIndex2", "LeftHandPinky2"),
                                                   ("ORG-f_index.01.L", "ORG-f_pinky.01.L")))
        # A model generating the fingers has them in its joint map
        self.assertIsNotNone(palms(self.profile(), core_profile.FROM_MODEL, {**joints, **knuckles})["hand_fk.L"])
        # No palm without the model's knuckles or a pinky (the roll measured on the bones), nor in Offset mode
        self.assertIsNone(palms(self.profile(), core_profile.TO_MODEL)["ORG-hand.L"])
        self.assertIsNone(palms(self.profile(pinky=False), core_profile.TO_MODEL, rest=knuckles)["ORG-hand.L"])
        self.assertIsNone(palms(self.profile("REST_OFFSET"), core_profile.TO_MODEL, rest=knuckles)["ORG-hand.L"])

    def test_backends(self):
        from backends.ardy import models
        from backends.shared.soma import FINGER_JOINT_MAP
        self.assertEqual(models.checkpoint(models.DEFAULT_MODEL).rest_joint_map, FINGER_JOINT_MAP)
        core = [name for name in models.CHECKPOINTS if models.checkpoint(name).skeleton == "core"]
        self.assertTrue(core)
        self.assertEqual(models.checkpoint(core[0]).rest_joint_map, {})


class TestStandInHand(unittest.TestCase):
    def test_curl(self):
        sk = skeleton()
        names = sk.names
        parents = {joint.name: joint.parent for joint in sk.joints}
        rotations = np.tile((1.0, 0.0, 0.0, 0.0), (2, len(names), 1))
        out = stand_in_fingers(rotations, names, parents)
        index = {name: i for i, name in enumerate(names)}
        # Each phalanx curls 30 degrees more than its parent, about +Y on the left, -Y on the right
        for side, sign in (("L", 1.0), ("R", -1.0)):
            third = quat.to_axis_angle(out[0, index[f"index_3.{side}"]])
            np.testing.assert_allclose(third, (0.0, sign * math.radians(5.0 + 90.0), 0.0), atol=1e-9)
        np.testing.assert_allclose(out[:, index["hand.L"]], rotations[:, index["hand.L"]])


if __name__ == "__main__":
    unittest.main()
