"""Unit tests for the parts of the core that don't need Blender.

Run from the repository root with Blender's Python (tests/run_tests.py does it), or any Python 3.11+ with numpy:
    <blender>/5.2/python/bin/python.exe -I -m unittest discover -s tests/unit
"""
import json
import math
import os
import sys
import unittest

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from backends.kimodo.joints import JOINT_MAP  # noqa: E402
from core import motion, profile, quat, roles  # noqa: E402
from core.retarget.pairs import (ALONG_LIMB, BonePair, in_limb_frame, limb_swing, rest_roll,  # noqa: E402
                                 roll_rotation, target_map)

PRESETS = os.path.join(REPO, "presets")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class TestPairs(unittest.TestCase):
    def test_target_map_skips_incomplete_pairs(self):
        pairs = [BonePair("a", "A"), BonePair("b", ""), BonePair("", "C")]
        self.assertEqual(list(target_map(pairs)), ["A"])

    def test_duplicate_targets_raise(self):
        with self.assertRaisesRegex(ValueError, "same target bone: A"):
            target_map([BonePair("a", "A"), BonePair("b", "A")])

    def test_invalid_values_raise(self):
        with self.assertRaises(ValueError):
            BonePair("a", "A", offset_mode="TWIST")
        with self.assertRaises(ValueError):
            BonePair("a", "A", correction=(1.0, 0.0, 0.0))



def _turn(axis, angle):
    """The rotation of `angle` radians about `axis` (w, x, y, z)"""
    axis = np.asarray(axis, dtype=np.float64)
    return quat.from_axis_angle(axis / np.linalg.norm(axis) * angle)


def _random_rotations(count, seed):
    return quat.normalize(np.random.default_rng(seed).normal(size=(count, 4)))


def _x_axis_roll(source, target):
    """The roll as it was measured before: the source's X axis in the target's rest frame, its angle around Y"""
    x = quat.rotate(quat.conjugate(target), quat.rotate(source, (1.0, 0.0, 0.0)))
    return math.atan2(x[2], x[0])


class TestRestRoll(unittest.TestCase):
    """A ROLL pair's roll: the twist left once the target's rest direction is swung onto the source's"""

    def assert_angle(self, a, b):
        self.assertAlmostEqual(math.remainder(a - b, 2.0 * math.pi), 0.0, places=9)

    def assert_same_rotation(self, a, b):
        self.assertAlmostEqual(abs(float(np.dot(a, b))), 1.0, places=9)

    def test_same_direction(self):
        # The target's rest is the source's turned about Y: that turn, which the X axes measured too
        for source in _random_rotations(5, 1):
            for angle in (0.0, 0.4, -2.0, 3.0):
                target = quat.multiply(source, _turn((0.0, 1.0, 0.0), angle))
                self.assert_angle(rest_roll(source, target), angle)
                self.assert_angle(_x_axis_roll(source, target), angle)

    def test_shortest_swing(self):
        # The source at rest gives the target its rest swung by the shortest rotation onto the source's direction
        for source, target in zip(_random_rotations(20, 2), _random_rotations(20, 3)):
            written = quat.multiply(source, _turn((0.0, 1.0, 0.0), rest_roll(source, target)))
            a, b = quat.rotate(target, (0.0, 1.0, 0.0)), quat.rotate(source, (0.0, 1.0, 0.0))
            swing = _turn(np.cross(a, b), math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))
            self.assert_same_rotation(written, quat.multiply(swing, target))

    def test_round_trip(self):
        # The reverse pair's roll is the opposite: a pose taken to the other skeleton and back comes back as it went
        for source, target, pose in zip(_random_rotations(20, 4), _random_rotations(20, 5), _random_rotations(20, 6)):
            there, back = rest_roll(source, target), rest_roll(target, source)
            self.assert_angle(back, -there)
            other = quat.multiply(pose, _turn((0.0, 1.0, 0.0), there))
            self.assert_same_rotation(quat.multiply(other, _turn((0.0, 1.0, 0.0), back)), pose)

    def test_bone_roll_does_not_matter(self):
        # A bone rolled at rest (its X axis elsewhere around Y) changes the roll by as much: the written pose stays
        for source, target in zip(_random_rotations(10, 7), _random_rotations(10, 8)):
            roll = rest_roll(source, target)
            for a, b in ((0.3, 0.0), (0.0, -1.1), (2.0, 0.7)):
                rolled = rest_roll(quat.multiply(source, _turn((0.0, 1.0, 0.0), a)),
                                   quat.multiply(target, _turn((0.0, 1.0, 0.0), b)))
                self.assert_angle(rolled, roll - a + b)

    def test_a_pose(self):
        # The model's left arm along +X, its X axis 30 degrees around it; the rig's lowered 45 degrees (the shortest
        # swing about the front-back axis), its own X axis 50 degrees further: the roll is those 50 degrees both
        # ways. Measured on the X axes, the two directions' rolls didn't cancel: the arm came back turned.
        model = quat.multiply(_turn((0.0, 0.0, 1.0), -math.pi / 2.0), _turn((0.0, 1.0, 0.0), math.radians(30.0)))
        rig = quat.multiply(quat.multiply(_turn((0.0, 1.0, 0.0), math.radians(45.0)), model),
                            _turn((0.0, 1.0, 0.0), math.radians(50.0)))
        self.assert_angle(rest_roll(model, rig), math.radians(50.0))
        self.assert_angle(rest_roll(rig, model), math.radians(-50.0))
        self.assertGreater(abs(math.remainder(_x_axis_roll(model, rig) + _x_axis_roll(rig, model), 2.0 * math.pi)),
                           math.radians(1.0))

    def test_opposite_directions(self):
        # No shortest swing: the half turn about X, as the X axes measure it
        source = _random_rotations(1, 9)[0]
        for angle in (0.0, 0.5, -2.5):
            half_turn = _turn((1.0, 0.0, 0.0), math.pi)
            target = quat.multiply(source, quat.multiply(half_turn, _turn((0.0, 1.0, 0.0), angle)))
            self.assert_angle(rest_roll(source, target), angle)
            self.assert_angle(_x_axis_roll(source, target), angle)


class TestLimbRoll(unittest.TestCase):
    """A ROLL pair whose bones don't lie along their limbs (an SMPL skeleton's all point up) copies the limb's
    direction: its rotation is taken between the limb frames"""

    def assert_same_rotation(self, a, b, places=9):
        self.assertAlmostEqual(abs(float(np.dot(a, b))), 1.0, places=places)

    def assert_direction(self, a, b):
        np.testing.assert_allclose(np.asarray(a) / np.linalg.norm(a), np.asarray(b) / np.linalg.norm(b), atol=1e-9)

    def test_along_its_limb(self):
        # Within ALONG_LIMB, the bone's own axis: no swing (the rigs whose bones follow their limbs are unchanged)
        for rest in _random_rotations(5, 10):
            for angle in (0.0, math.radians(6.3), ALONG_LIMB - 1e-6):
                direction = quat.rotate(rest, quat.rotate(_turn((1.0, 0.0, 0.3), angle), (0.0, 1.0, 0.0)))
                self.assertEqual(limb_swing(tuple(rest), tuple(direction)), (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(limb_swing((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), (1.0, 0.0, 0.0, 0.0))

    def test_swing_onto_the_limb(self):
        # The limb frame's Y axis is the limb's direction, whichever way the bone points (opposite included)
        for rest in _random_rotations(10, 11):
            for direction in [(0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.3, -0.2, 0.9),
                              tuple(quat.rotate(rest, (0.0, -1.0, 0.0)))]:
                swing = limb_swing(tuple(rest), direction)
                axis = quat.rotate(rest, (0.0, 1.0, 0.0))
                if math.acos(np.clip(np.dot(axis, direction) / np.linalg.norm(direction), -1.0, 1.0)) <= ALONG_LIMB:
                    self.assertEqual(swing, (1.0, 0.0, 0.0, 0.0))
                else:
                    self.assert_direction(quat.rotate(quat.multiply(rest, swing), (0.0, 1.0, 0.0)), direction)

    def test_without_swing_the_roll_about_y(self):
        for source, target in zip(_random_rotations(10, 12), _random_rotations(10, 13)):
            self.assert_same_rotation(roll_rotation(tuple(source), tuple(target)),
                                      _turn((0.0, 1.0, 0.0), rest_roll(source, target)))

    def smpl_leg(self):
        """A model's thigh pointing down its limb, an SMPL rig's pointing up (its limb down, a little forward), its X
        axis anywhere"""
        model = _turn((1.0, 0.0, 0.0), -math.pi / 2.0)
        rig = quat.multiply(_turn((1.0, 0.0, 0.0), math.pi / 2.0), _turn((0.0, 1.0, 0.0), 0.7))
        return model, (0.0, 0.0, -1.0), rig, (0.0, -0.1, -1.0)

    def test_limb_direction_copied(self):
        # Every pose of the model's thigh gives the rig's limb the model's limb direction, and at rest the rig's rest
        model, model_limb, rig, rig_limb = self.smpl_leg()
        self.assert_direction(quat.rotate(model, (0.0, 1.0, 0.0)), model_limb)
        self.assert_direction(quat.rotate(rig, (0.0, 1.0, 0.0)), (0.0, 0.0, 1.0))
        s_model, s_rig = limb_swing(tuple(model), model_limb), limb_swing(tuple(rig), rig_limb)
        turn = roll_rotation(tuple(model), tuple(rig), s_model, s_rig)
        for pose in _random_rotations(10, 14):
            written = quat.multiply(quat.multiply(pose, model), turn)
            # The rig's limb, in its bone's frame, taken by the written orientation
            limb_local = quat.rotate(quat.conjugate(rig), rig_limb)
            self.assert_direction(quat.rotate(written, limb_local), quat.rotate(pose, model_limb))
        # The bone's own axis would point the rig's limb up, where its bone points at rest
        self.assertLess(np.dot(quat.rotate(quat.multiply(model, _turn((0.0, 1.0, 0.0), rest_roll(model, rig))),
                                           quat.rotate(quat.conjugate(rig), rig_limb)), (0.0, 0.0, -1.0)), -0.9)

    def test_rest_pose_kept_when_limbs_agree(self):
        # The limbs in the same direction at rest: the model at rest gives the rig its rest orientation
        model, model_limb, rig, _rig_limb = self.smpl_leg()
        s_model, s_rig = limb_swing(tuple(model), model_limb), limb_swing(tuple(rig), model_limb)
        self.assert_same_rotation(quat.multiply(model, roll_rotation(tuple(model), tuple(rig), s_model, s_rig)), rig)

    def test_round_trip(self):
        # The reverse pair's rotation is the inverse: a key pose taken to the model and back comes back as it went
        model, model_limb, rig, rig_limb = self.smpl_leg()
        s_model, s_rig = limb_swing(tuple(model), model_limb), limb_swing(tuple(rig), rig_limb)
        there = roll_rotation(tuple(model), tuple(rig), s_model, s_rig)
        back = roll_rotation(tuple(rig), tuple(model), s_rig, s_model)
        self.assert_same_rotation(quat.multiply(there, back), (1.0, 0.0, 0.0, 0.0))

    def test_limb_frame_twist_does_not_matter(self):
        # A limb frame turned about its Y axis (another swing onto the same direction) gives the same rotation
        model, model_limb, rig, rig_limb = self.smpl_leg()
        s_model, s_rig = limb_swing(tuple(model), model_limb), limb_swing(tuple(rig), rig_limb)
        turn = roll_rotation(tuple(model), tuple(rig), s_model, s_rig)
        for a, b in ((0.4, 0.0), (0.0, -2.0), (1.0, 3.0)):
            other = roll_rotation(tuple(model), tuple(rig), tuple(quat.multiply(s_model, _turn((0.0, 1.0, 0.0), a))),
                                  tuple(quat.multiply(s_rig, _turn((0.0, 1.0, 0.0), b))))
            self.assert_same_rotation(other, turn)

    def test_palm_in_limb_frame(self):
        swing = tuple(_turn((1.0, 0.0, 0.0), math.pi / 2.0))
        np.testing.assert_allclose(in_limb_frame(swing, quat.rotate(swing, (0.2, 0.3, 0.4))), (0.2, 0.3, 0.4),
                                   atol=1e-12)


class TestRoles(unittest.TestCase):
    def test_default_offset_modes(self):
        # Phase 1 finding: limbs copy the direction (ROLL), the spine copies the rotation from rest. Phase 6: the
        # feet too (foot bones slope differently from rig to rig)
        for role in roles.ROLES:
            feet = role.id.split(".")[0] in ("foot", "toes")
            expected = "REST_OFFSET" if role.group == roles.SPINE or feet else "ROLL"
            self.assertEqual(role.default_offset_mode, expected, role.id)

    def test_only_hips_carry_translation_by_default(self):
        self.assertEqual([r.id for r in roles.ROLES if r.default_use_translation], ["hips"])

    def test_sides_are_symmetric(self):
        ids = {r.id for r in roles.ROLES}
        for role_id in ids:
            if role_id.endswith(".L"):
                self.assertIn(role_id[:-1] + "R", ids)

    def test_unknown_role(self):
        with self.assertRaisesRegex(KeyError, "Unknown humanoid role"):
            roles.get_role("tail")


class TestProfile(unittest.TestCase):
    def setUp(self):
        self.rigify = profile.RigProfile.from_dict(load_json(os.path.join(PRESETS, "rigify_human.json")))
        self.soma = dict(JOINT_MAP)

    def test_binding_defaults_come_from_the_role(self):
        b = profile.RoleBinding("upper_arm.L", read_bone="x")
        self.assertEqual((b.offset_mode, b.use_translation), ("ROLL", False))
        b = profile.RoleBinding("hips")
        self.assertEqual((b.offset_mode, b.use_translation), ("REST_OFFSET", True))

    def test_round_trip(self):
        self.rigify.binding("hand.L").corrections["test"] = (0.0, 1.0, 0.0, 0.0)
        again = profile.RigProfile.from_dict(json.loads(json.dumps(self.rigify.to_dict())))
        self.assertEqual(again, self.rigify)

    def test_wrong_format(self):
        with self.assertRaisesRegex(ValueError, "Not a rig profile"):
            profile.RigProfile.from_dict([{"src_name": "a"}])
        with self.assertRaisesRegex(ValueError, "Unknown humanoid role"):
            profile.RigProfile.from_dict({"format": profile.PROFILE_FORMAT, "roles": [{"role": "tail"}]})
        with self.assertRaisesRegex(ValueError, "listed twice"):
            profile.RigProfile.from_dict({"format": profile.PROFILE_FORMAT,
                                          "roles": [{"role": "head"}, {"role": "head"}]})

    def test_compose_to_model_reads_every_role(self):
        pairs = profile.compose(self.rigify, self.soma, profile.TO_MODEL)
        by_source = {p.source: p for p in pairs}
        self.assertEqual(len(pairs), 23)
        self.assertEqual(by_source["ORG-upper_arm.L"].target, "LeftArm")
        self.assertEqual(by_source["ORG-upper_arm.L"].offset_mode, "ROLL")
        self.assertEqual(by_source["ORG-spine.001"].offset_mode, "REST_OFFSET")
        self.assertEqual([p.source for p in pairs if p.use_translation], ["ORG-spine"])

    def test_compose_from_model_writes_only_controls(self):
        self.rigify.binding("hand.L").corrections["soma_test"] = (0.0, 0.0, 1.0, 0.0)
        pairs = profile.compose(self.rigify, self.soma, profile.FROM_MODEL, backend="soma_test")
        by_target = {p.target: p for p in pairs}
        # Spine1, Spine2 and Neck2 have no control to write on a Rigify rig
        self.assertEqual(len(pairs), 20)
        self.assertEqual(by_target["torso"].source, "Hips")
        self.assertTrue(by_target["torso"].use_translation)
        # The model's hips match the rig's ORG-spine, not the torso control: the translation pivots on it
        self.assertEqual(by_target["torso"].pivot, "ORG-spine")
        # The limbs' joints match the ORG bones too: their direction goes to them, then to the controls
        self.assertEqual(by_target["hand_fk.L"].pivot, "ORG-hand.L")
        self.assertEqual(by_target["chest"].source, "Chest")
        self.assertEqual(by_target["hand_fk.L"].correction, (0.0, 0.0, 1.0, 0.0))
        self.assertIsNone(by_target["hand_fk.R"].correction)
        target_map(pairs)  # no duplicates

    def test_compose_skips_unknown_roles(self):
        pairs = profile.compose(self.rigify, {"head": "Head"}, profile.FROM_MODEL)
        self.assertEqual(pairs, [BonePair("Head", "head", "REST_OFFSET", False, pivot="ORG-spine.006")])

    def smpl(self, fingers=False):
        """A rig like SMPL: no fingers unless asked, read = write"""
        roles_ = ["hips", "spine", "head"] + [f"{r}.{s}" for s in "LR" for r in
                                               ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot")]
        if fingers:
            roles_ += ["middle_1.L", "middle_2.L", "middle_3.L"]
        return profile.RigProfile(roles=[profile.RoleBinding(r, read_bone=f"rig_{r}", write_bone=f"rig_{r}")
                                         for r in roles_])

    def test_compose_limbs(self):
        pairs = {p.source: p for p in profile.compose(self.smpl(), self.soma, profile.TO_MODEL)}
        # The bone and the next joint's head on each side (the rig's first)
        self.assertEqual(pairs["rig_thigh.L"].limb, (("rig_thigh.L", "rig_shin.L"), ("LeftLeg", "LeftShin")))
        self.assertEqual(pairs["rig_shoulder.R"].limb,
                         (("rig_shoulder.R", "rig_upper_arm.R"), ("RightShoulder", "RightArm")))
        # A hand without fingers: its forearm's direction
        self.assertEqual(pairs["rig_hand.L"].limb, (("rig_forearm.L", "rig_hand.L"), ("LeftForeArm", "LeftHand")))
        # Copying the rotation from rest: no limb
        self.assertIsNone(pairs["rig_foot.L"].limb)
        # Toes in Roll mode (Rigify's preset): the foot's direction isn't theirs, they have no limb
        rig = self.smpl()
        rig.roles.append(profile.RoleBinding("toes.L", read_bone="rig_toes.L", offset_mode="ROLL"))
        toes = {p.source: p for p in profile.compose(rig, self.soma, profile.TO_MODEL)}["rig_toes.L"]
        self.assertIsNone(toes.limb)
        self.assertIsNone(pairs["rig_hips"].limb)
        # The other way round, the model's first
        pairs = {p.target: p for p in profile.compose(self.smpl(), self.soma, profile.FROM_MODEL)}
        self.assertEqual(pairs["rig_shin.R"].limb, (("RightShin", "RightFoot"), ("rig_shin.R", "rig_foot.R")))

    def test_compose_limbs_fingers(self):
        from backends.shared.soma import FINGER_JOINT_MAP
        rig = self.smpl(fingers=True)
        pairs = {p.source: p for p in profile.compose(rig, self.soma, profile.TO_MODEL,
                                                      rest_joint_map=FINGER_JOINT_MAP)}
        # The hand to its middle finger's knuckle, when both skeletons have it
        self.assertEqual(pairs["rig_hand.L"].limb[0], ("rig_hand.L", "rig_middle_1.L"))
        self.assertEqual(pairs["rig_hand.L"].limb[1][1], FINGER_JOINT_MAP["middle_1.L"])
        self.assertEqual(pairs["rig_hand.R"].limb[0], ("rig_forearm.R", "rig_hand.R"))
        # Only in the rest joint map: the model's skeleton has the knuckle, the hand still points to it
        pairs = {p.source: p for p in profile.compose(rig, self.soma, profile.TO_MODEL)}
        self.assertEqual(pairs["rig_hand.L"].limb[0], ("rig_forearm.L", "rig_hand.L"))
        # A finger's last bone: from the bone before
        joints = {**self.soma, **FINGER_JOINT_MAP}
        pairs = {p.source: p for p in profile.compose(rig, joints, profile.TO_MODEL)}
        self.assertEqual(pairs["rig_middle_3.L"].limb[0], ("rig_middle_2.L", "rig_middle_3.L"))
        self.assertEqual(pairs["rig_middle_1.L"].limb[0], ("rig_middle_1.L", "rig_middle_2.L"))

    def test_rigify_limbs(self):
        self.assertEqual(len(self.rigify.limbs), 4)
        leg = next(limb for limb in self.rigify.limbs if limb.name == "leg.L")
        self.assertEqual((leg.switch_bone, leg.switch_property, leg.fk_value), ("thigh_parent.L", "IK_FK", 1.0))
        self.assertEqual([p.fk_control for p in leg.controls], ["thigh_fk.L", "shin_fk.L", "foot_fk.L", "toe_fk.L"])
        snaps = {s.ik_control: (s.followed_bone, s.mode) for s in leg.ik_snap}
        self.assertEqual(snaps["foot_ik.L"], ("ORG-foot.L", profile.IK_FOLLOW))
        self.assertEqual(snaps["thigh_ik_target.L"], ("ORG-shin.L", profile.IK_POLE))
        self.assertEqual(snaps["foot_heel_ik.L"], ("", profile.IK_REST))
        # The heel and the spin are reset before the foot is placed
        self.assertLess(list(snaps).index("foot_heel_ik.L"), list(snaps).index("foot_ik.L"))

    def test_ik_snap(self):
        limb = profile.LimbSnap("arm.L", ik_snap=[profile.IkSnap("hand_ik.L", "ORG-hand.L"),
                                                  profile.IkSnap("pole.L", "ORG-forearm.L", profile.IK_POLE)])
        data = {"format": profile.PROFILE_FORMAT, "limbs": [{"name": "arm.L", "ik_snap": [["hand_ik.L", "ORG-hand.L", "FOLLOW"],
                                                                                      ["pole.L", "ORG-forearm.L", "POLE"]]}]}
        self.assertEqual(profile.RigProfile.from_dict(data).limbs, [limb])
        self.assertEqual(profile.RigProfile(limbs=[limb]).to_dict()["limbs"][0]["ik_snap"], data["limbs"][0]["ik_snap"])
        # A profile without the field: no IK snap
        self.assertEqual(profile.RigProfile.from_dict({"format": profile.PROFILE_FORMAT,
                                                       "limbs": [{"name": "arm.L"}]}).limbs[0].ik_snap, [])
        with self.assertRaisesRegex(ValueError, "Unknown IK snap mode"):
            profile.IkSnap("hand_ik.L", "ORG-hand.L", "PARENT")
        with self.assertRaisesRegex(ValueError, r"\[IK control, followed bone, mode\]"):
            profile.RigProfile.from_dict({"format": profile.PROFILE_FORMAT,
                                          "limbs": [{"name": "arm.L", "ik_snap": [["hand_ik.L", "ORG-hand.L"]]}]})


class TestMotion(unittest.TestCase):
    def test_round_trip(self):
        pose = motion.Pose({"a": (1.0, 0.0, 0.0, 0.0)}, (0.0, 1.0, 0.9), constrained_joints=["a"])
        request = motion.GenerationRequest(1, 120, 30.0, {1: pose, 61: motion.Pose({"a": (0.0, 1.0, 0.0, 0.0)})},
                                           prompt="walk", seed=1, origin=pose)
        again = motion.GenerationRequest.from_dict(json.loads(json.dumps(request.to_dict())))
        self.assertEqual(again, request)
        self.assertAlmostEqual(request.duration, 4.0)

        clip = motion.Motion(30.0, 10, [pose, pose])
        self.assertEqual(motion.Motion.from_dict(json.loads(json.dumps(clip.to_dict()))), clip)
        self.assertEqual((clip.end_frame, list(clip.frames)), (11, [10, 11]))
        with self.assertRaises(KeyError):
            clip.pose_at(12)

    def test_backend_range(self):
        from backends.base import Backend, Capabilities

        class Prompted(Backend):
            label = "Prompted"
            capabilities = Capabilities(max_duration=10.0, min_key_poses=0)

        backend = Prompted()
        self.assertEqual(backend.range_problem(1, 300, 30.0, 0), "")
        self.assertIn("at most 10 s", backend.range_problem(1, 301, 30.0, 3))
        self.assertIn("at least 2 key poses", Backend().range_problem(1, 30, 30.0, 1))
        with self.assertRaisesRegex(ValueError, "at most"):
            backend.check_request(motion.GenerationRequest(1, 400, 30.0))

    def test_request_checks(self):
        with self.assertRaisesRegex(ValueError, "outside the range"):
            motion.GenerationRequest(1, 10, 30.0, {11: motion.Pose()})
        with self.assertRaises(ValueError):
            motion.GenerationRequest(10, 1, 30.0)
        with self.assertRaises(ValueError):
            motion.Pose.from_dict({"rotations": {"a": [1.0, 0.0]}})


if __name__ == "__main__":
    unittest.main()
