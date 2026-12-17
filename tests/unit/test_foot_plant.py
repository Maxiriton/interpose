"""Feet planted on the rig (core/retarget/foot_plant.py) on synthetic legs. No Blender."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from core import quat  # noqa: E402
from core.retarget import foot_plant as fp  # noqa: E402

FPS = 30.0
DOWN = (0.0, 0.0, -1.0)


def pointing(direction):
    """A rest orientation whose Y axis (a Blender bone's direction) points along `direction`"""
    return tuple(fp.rotation_between((0.0, 1.0, 0.0), direction))


def rig_legs(thigh=0.42, shin=0.40, ankle_height=0.08, scale=0.8, toes=True, foot_up=False):
    """Rig legs: hips' read bone at 0.9 m, thighs 10 cm to each side, legs straight down, feet forward (-Y). The
    model's hips are at 1.0 m (scale: rig size / model size). foot_up: the feet's bones point up (an SMPL skeleton's),
    the feet the same."""
    legs = []
    for side, x in (("L", 0.1), ("R", -0.1)):
        down = pointing(DOWN)
        forward = pointing((0.0, -1.0, -0.3))
        ball = (0.0, 0.13, 0.0)
        if foot_up:
            ball = tuple(quat.rotate(quat.conjugate(np.asarray(pointing((0.0, 0.0, 1.0)))),
                                     quat.rotate(np.asarray(forward), ball)))
            forward = pointing((0.0, 0.0, 1.0))
        prefix = "Left" if side == "L" else "Right"
        hip_z = ankle_height + shin + thigh
        legs.append(fp.Leg(
            side=side,
            thigh=fp.Bone(f"{prefix}Leg", fp.ROLL, down, down),
            shin=fp.Bone(f"{prefix}Shin", fp.ROLL, down, down),
            foot=fp.Bone(f"{prefix}Foot", fp.REST_OFFSET, forward, forward),
            hip=(x, 0.0, hip_z - 0.9),
            knee=(0.0, thigh, 0.0),
            ankle=(0.0, shin, 0.0),
            ball=ball if toes else None,
            ankle_rest=(x, 0.0, ankle_height),
            ball_rest=(x, -0.13 / np.sqrt(1.09), ankle_height - 0.039 / np.sqrt(1.09)) if toes else None,
            heel=f"{prefix}Foot", toe=f"{prefix}ToeBase" if toes else None))
    hips = fp.Bone("Hips", fp.REST_OFFSET, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    return fp.RigLegs(hips, (0.0, 0.0, 0.9), (0.0, 0.0, 1.0), scale, legs)


def turn_x(angles):
    """Rotations (T, 4) around X"""
    return turn_around((1.0, 0.0, 0.0), angles)


def turn_around(axis, angles):
    """Rotations (T, 4) around an axis"""
    angles = np.asarray(angles, dtype=np.float64)
    return fp.axis_angle(np.broadcast_to(axis, angles.shape + (3,)), angles)


def with_toes(rig):
    """The rig's legs with toes read (a bone 6 cm long, flat forward from the ball of the foot)"""
    for leg in rig.legs:
        leg.toes = fp.Bone(f"{'Left' if leg.side == 'L' else 'Right'}ToeBase", fp.REST_OFFSET,
                           pointing((0.0, -1.0, 0.0)), pointing((0.0, -1.0, 0.0)))
        leg.tip = (0.0, 0.06, 0.0)
        leg.tip_rest = tuple(np.array(leg.ball_rest) + (0.0, -0.06, 0.0))
    return rig


def bump(count, start, end, amount):
    """0 but on [start, end), where it rises to `amount` and comes back"""
    values = np.zeros(count)
    values[start:end] = amount * np.sin(np.pi * np.arange(end - start) / (end - start - 1))
    return values


def foot_frame(leg, orientations):
    """A foot's (forward on the ground, crosswise axis) (T, 3) for its orientations: they turn from the rest ones.
    Forward: towards the ball of the foot"""
    turn = quat.multiply(orientations, quat.conjugate(np.asarray(leg.foot.rig_rest)))
    forward = (np.asarray(leg.ball_rest) - np.asarray(leg.ankle_rest)) * (1.0, 1.0, 0.0)
    lateral = np.cross(forward, (0.0, 0.0, 1.0))
    count = len(orientations)
    return (quat.rotate(turn, np.broadcast_to(fp._unit(forward), (count, 3))),
            quat.rotate(turn, np.broadcast_to(fp._unit(lateral), (count, 3))))


def walk(count=60, speed=1.6):
    """A sliding walk: the model's hips go forward (-Y) steadily, its thighs swing, knees and feet don't turn. The rig's
    feet slide while its legs are back on the ground. Returns (rotations, hips positions)."""
    t = np.arange(count) / FPS
    swing = 0.35 * np.sin(2.0 * np.pi * t)
    identity = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
    rotations = {"Hips": identity}
    for prefix, sign in (("Left", 1.0), ("Right", -1.0)):
        rotations[f"{prefix}Leg"] = turn_x(sign * swing)
        rotations[f"{prefix}Shin"] = turn_x(sign * swing)
        rotations[f"{prefix}Foot"] = identity
    hips = np.stack((np.zeros(count), -speed * t, np.full(count, 1.0)), axis=-1)
    return rotations, hips


def standing(count):
    """The model standing still: hips at 1 m, legs straight down, feet flat. Returns (rotations, hips positions)."""
    identity = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
    rotations = {"Hips": identity}
    for prefix in ("Left", "Right"):
        for part in ("Leg", "Shin", "Foot"):
            rotations[f"{prefix}{part}"] = identity.copy()
    return rotations, np.tile((0.0, 0.0, 1.0), (count, 1))


def no_heights(count):
    """The model's feet planted at their rest height, wherever the rig's go"""
    return {side: {"heel": np.zeros((count, 3)), "toe": np.zeros((count, 3)), "heel_rest": 0.0, "toe_rest": 0.0}
            for side in "LR"}


def contacts_from(rig, rotations, hips, count):
    """Each foot down while it goes back from the hips about as fast as they go forward (it slides a little), heels
    only"""
    points = rig.predict(rotations, hips)
    contacts = {}
    for side in "LR":
        back = np.gradient(points[side]["ankle"][:, 1] - points["hips"][:, 1]) * FPS
        heel = back > 1.0
        contacts[side] = (heel, np.zeros(count, dtype=bool))
    return contacts


def applied(rotations, hips, result, scale):
    new = dict(rotations)
    new.update(result.rotations)
    lowered = hips.copy()
    lowered[:, 2] -= result.root_drop
    return new, lowered


class TestHelpers(unittest.TestCase):
    def test_rotation_between(self):
        for a, b in (((1, 0, 0), (0, 1, 0)), ((0, 0, 1), (0, 0, -1)), ((1, 2, 3), (1, 2, 3)), ((0, 1, 0), (0, -1, 0))):
            q = fp.rotation_between(a, b)
            np.testing.assert_allclose(quat.rotate(q, fp._unit(a)), fp._unit(b), atol=1e-9)

    def test_predict_rest(self):
        """Model at rest: the rig's bones where its rest puts them"""
        rig = rig_legs()
        identity = np.tile((1.0, 0.0, 0.0, 0.0), (1, 1))
        rotations = {name: identity for name in rig.joints}
        points = rig.predict(rotations, [(0.0, 0.0, 1.0)])
        np.testing.assert_allclose(points["hips"][0], (0.0, 0.0, 0.9), atol=1e-9)
        for leg in rig.legs:
            np.testing.assert_allclose(points[leg.side]["ankle"][0], leg.ankle_rest, atol=1e-9)
            np.testing.assert_allclose(points[leg.side]["ball"][0], leg.ball_rest, atol=1e-9)

    def test_roll_takes_direction(self):
        """ROLL: the read bone points where the model's joint points, whatever their rests"""
        bone = fp.Bone("a", fp.ROLL, pointing((0.0, 0.2, -1.0)), pointing(DOWN), roll=0.3)
        turn = turn_x([0.4])
        y = quat.rotate(bone.orientation(turn), (0.0, 1.0, 0.0))
        np.testing.assert_allclose(y[0], quat.rotate(turn, fp._unit((0.0, 0.2, -1.0)))[0], atol=1e-9)

    def test_roll_takes_limb_direction(self):
        """ROLL on a bone not along its limb (SMPL's point up): the rig's limb takes the joint's limb direction, as
        the retargeting writes it (pairs.roll_rotation between the limb frames)"""
        from core.retarget.pairs import limb_swing, roll_rotation
        model, rig = pointing(DOWN), pointing((0.0, 0.0, 1.0))
        rig_limb = (0.0, -0.1, -1.0)
        turn = roll_rotation(model, rig, limb_swing(model, DOWN), limb_swing(rig, rig_limb))
        bone = fp.Bone("a", fp.ROLL, model, rig, turn=turn)
        pose = turn_x([0.4])
        limb = quat.rotate(bone.orientation(pose), quat.rotate(quat.conjugate(np.asarray(rig)), rig_limb))
        np.testing.assert_allclose(fp._unit(limb)[0], quat.rotate(pose, DOWN)[0], atol=1e-9)

    def test_contacts(self):
        positions = np.zeros((20, 3))
        positions[:5, 1] = np.arange(5) * 0.1        # moving
        positions[5:15, 1] = 0.4                       # still
        positions[15:, 1] = 0.4 + np.arange(1, 6) * 0.1
        positions[10, 2] = 0.2                         # one frame lifted
        contacts = fp.infer_contacts(positions, 0.0, FPS)
        self.assertFalse(contacts[:4].any())
        self.assertTrue(contacts[5:10].all() and contacts[11:15].all())
        self.assertFalse(contacts[10])
        cleaned = fp.clean_contacts(contacts, min_frames=2)
        self.assertTrue(cleaned[5:15].all())
        self.assertFalse(fp.clean_contacts([False, True, False, False]).any())

    def test_two_bone(self):
        thigh, shin = np.array((0.0, 0.0, -0.42)), np.array((0.0, 0.05, -0.40))
        hip, target = np.zeros(3), np.array((0.1, -0.2, -0.6))
        a, b, miss = fp._two_bone(thigh, shin, hip, target, np.array((1.0, 0.0, 0.0)), 0.8)
        end = hip + quat.rotate(a, thigh) + quat.rotate(b, shin)
        np.testing.assert_allclose(end, target, atol=1e-9)
        self.assertEqual(miss, 0.0)
        # Straight leg shortened: it bends, the knee forward (-Y)
        a, b, miss = fp._two_bone(np.array((0.0, 0.0, -0.42)), np.array((0.0, 0.0, -0.40)), hip,
                                  np.array((0.0, 0.0, -0.7)), np.cross((0.0, 0.0, -0.42), (0.0, 1.0, 0.0)), 0.8)
        knee = quat.rotate(a, (0.0, 0.0, -0.42))
        self.assertLess(knee[1], -0.05)
        np.testing.assert_allclose(knee + quat.rotate(b, (0.0, 0.0, -0.40)), (0.0, 0.0, -0.7), atol=1e-9)


class TestPlant(unittest.TestCase):
    def setUp(self):
        self.rig = rig_legs()
        self.count = 60
        self.rotations, self.hips = walk(self.count)
        self.contacts = contacts_from(self.rig, self.rotations, self.hips, self.count)

    def plant(self, fixed=None, heights=None, contacts=None):
        fixed = np.zeros(self.count, dtype=bool) if fixed is None else fixed
        return fp.plant(self.rig, self.rotations, self.hips, FPS, contacts or self.contacts, fixed,
                        heights or no_heights(self.count))

    def slides(self, rotations, hips, side):
        """The ankle's largest step during the contacts (m)"""
        ankle = self.rig.predict(rotations, hips)[side]["ankle"]
        heel = fp.clean_contacts(self.contacts[side][0])
        steps = [np.linalg.norm(ankle[f] - ankle[f - 1]) for f in range(1, self.count) if heel[f] and heel[f - 1]]
        return max(steps)

    def test_planted(self):
        before = max(self.slides(self.rotations, self.hips, side) for side in "LR")
        self.assertGreater(before, 0.01)  # the synthetic walk slides
        result = self.plant()
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        after = max(self.slides(rotations, hips, side) for side in "LR")
        self.assertLess(after, 1e-6)
        self.assertLess(result.missed, 1e-9)
        # Planted on the ground: the ankle at its rest height (the model's heel at its own)
        points = self.rig.predict(rotations, hips)
        for leg in self.rig.legs:
            down = fp.clean_contacts(self.contacts[leg.side][0])
            np.testing.assert_allclose(points[leg.side]["ankle"][down, 2], leg.ankle_rest[2], atol=1e-9)
        # The feet's orientations (still in the model's motion) and the other joints don't change; the hips only go
        # down
        for name in ("LeftFoot", "RightFoot", "Hips"):
            self.assertNotIn(name, result.rotations)
        self.assertTrue((result.root_drop >= 0.0).all())

    def test_smooth(self):
        """No jump where the corrections start and stop"""
        result = self.plant()
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        before = self.rig.predict(self.rotations, self.hips)
        after = self.rig.predict(rotations, hips)
        for side in "LR":
            steps_before = np.linalg.norm(np.diff(before[side]["ankle"], axis=0), axis=-1)
            steps_after = np.linalg.norm(np.diff(after[side]["ankle"], axis=0), axis=-1)
            self.assertLess(steps_after.max(), steps_before.max() * 2.0)

    def test_fixed_frames(self):
        """Fixed frames don't change; a contact through one is planted where the rig's foot is there"""
        fixed = np.zeros(self.count, dtype=bool)
        heel = fp.clean_contacts(self.contacts["L"][0])
        stance = next(run for run in fp._runs(heel) if run[0] > 0 and run[1] < self.count)
        key = (stance[0] + stance[1]) // 2
        fixed[[0, key, self.count - 1]] = True
        result = self.plant(fixed)
        for name, rotations in result.rotations.items():
            for frame in np.flatnonzero(fixed):
                dot = abs(np.dot(rotations[frame], self.rotations[name][frame]))
                self.assertAlmostEqual(dot, 1.0, places=9)
        self.assertEqual(result.root_drop[fixed].max(), 0.0)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        before = self.rig.predict(self.rotations, self.hips)["L"]["ankle"]
        after = self.rig.predict(rotations, hips)["L"]["ankle"]
        # Within a millimetre: next to the fixed frame the hips can't go down (they don't there), the leg reaches
        # a little short
        for frame in range(stance[0], stance[1]):
            np.testing.assert_allclose(after[frame], before[key], atol=1e-3)

    def test_hips_lowered(self):
        """A rig whose legs are too short for where its feet must be: the hips go down, smoothly"""
        self.rig = rig_legs(thigh=0.36, shin=0.36, scale=1.0)
        self.contacts = contacts_from(self.rig, self.rotations, self.hips, self.count)
        result = self.plant()
        self.assertGreater(result.hips_drop, 0.01)
        self.assertLess(result.missed, 1e-6)
        steps = np.abs(np.diff(result.root_drop))
        self.assertLess(steps.max(), result.hips_drop * 0.5)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        after = max(self.slides(rotations, hips, side) for side in "LR")
        self.assertLess(after, 1e-6)

    def test_floor(self):
        """A foot sinking below its rest height is raised to it, also out of the contacts"""
        self.hips[:, 2] -= 0.1  # the model crouches a little: the rig's hips go down 8 cm, its legs don't bend
        no_contact = {side: (np.zeros(self.count, dtype=bool), None) for side in "LR"}
        result = self.plant(contacts=no_contact)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        points = self.rig.predict(rotations, hips)
        for leg in self.rig.legs:
            self.assertGreater(points[leg.side]["ankle"][:, 2].min(), leg.ankle_rest[2] - 1e-6)
            self.assertGreater(points[leg.side]["ball"][:, 2].min(), leg.ball_rest[2] - 1e-6)
        # Unless the model's own feet go lower than at rest: as much lower, scaled
        heights = no_heights(self.count)
        for side in "LR":
            heights[side]["heel"][:, 2] = heights[side]["toe"][:, 2] = -0.05
        result = self.plant(contacts=no_contact, heights=heights)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        points = self.rig.predict(rotations, hips)
        for leg in self.rig.legs:
            self.assertGreater(points[leg.side]["ankle"][:, 2].min(), leg.ankle_rest[2] - 0.04 - 1e-6)
            self.assertLess(points[leg.side]["ankle"][:, 2].min(), leg.ankle_rest[2] - 0.01)

    def test_toes(self):
        """Toes down, heel up: the ball of the foot is planted, the ankle where the foot puts it"""
        count = self.count
        heel = np.zeros(count, dtype=bool)
        toe = np.zeros(count, dtype=bool)
        heel[10:20] = True
        toe[15:25] = True
        foot = self.rotations["LeftFoot"].copy()
        # The heel rises from frame 20: the foot pitches down
        foot[20:30] = turn_x(np.linspace(0.05, 0.5, 10))
        self.rotations["LeftFoot"] = foot
        contacts = dict(self.contacts)
        contacts["L"] = (heel, toe)
        result = self.plant(contacts=contacts)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        points = self.rig.predict(rotations, hips)["L"]
        for frame in range(11, 20):
            np.testing.assert_allclose(points["ankle"][frame], points["ankle"][10], atol=1e-6)
        for frame in range(21, 25):
            np.testing.assert_allclose(points["ball"][frame], points["ball"][20], atol=1e-6)

    def test_still_while_model_slides(self):
        """A model foot sliding during its contact (Kimodo's feet skate): the rig's doesn't move"""
        heights = no_heights(self.count)
        slide = np.zeros((self.count, 3))
        slide[:, 0] = np.arange(self.count) * 0.002  # 2 mm per frame sideways
        for side in "LR":
            heights[side]["heel"] = slide.copy()
        result = self.plant(heights=heights)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        self.assertLess(max(self.slides(rotations, hips, side) for side in "LR"), 1e-6)

    def test_toes_between_key_poses(self):
        """Heel, toes, heel in one contact, a key pose in each with the foot flat where it is at rest (Storm crouching,
        Kimodo): the ball of the foot never moves, the ankle doesn't while the heel is down, the model's feet skating"""
        count = self.count
        rotations, hips = standing(count)
        pitch = np.zeros(count)
        bump = 0.4 * np.sin(np.pi * np.arange(10) / 10)
        pitch[20:30] = pitch[30:40] = bump   # the heel lifts twice, the foot flat on frame 30
        rotations["LeftFoot"] = turn_x(pitch)
        heel = np.ones(count, dtype=bool)
        heel[20:40] = False
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, everywhere), "R": (everywhere, everywhere)}
        heights = no_heights(count)
        for side in "LR":
            for key in ("heel", "toe"):
                heights[side][key][:, 0] = np.arange(count) * 0.002   # the model's feet skate
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, 30, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, heights)
        self.assertLess(result.missed, 1e-9)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        before = self.rig.predict(rotations, hips)["L"]
        after = self.rig.predict(new, lowered)["L"]
        np.testing.assert_allclose(after["ball"], np.broadcast_to(before["ball"][0], (count, 3)), atol=1e-6)
        for frames in (slice(0, 20), slice(40, count)):
            np.testing.assert_allclose(after["ankle"][frames], np.broadcast_to(before["ankle"][0], (20, 3)),
                                       atol=1e-6)
        # The heel lifted while only the toes are down
        self.assertGreater(after["ankle"][25, 2], self.rig.legs[0].ankle_rest[2] + 0.02)

    def test_slides_to_key_poses(self):
        """A key pose with the foot elsewhere at the end of a contact (Kimodo shuffles towards it): the rig's foot goes
        from the first key pose's place to the second's while the model's foot moves, and is still before and after,
        though the model's hips move all along"""
        count = self.count
        rotations, hips = standing(count)
        hips[:, 0] = np.linspace(0.0, 0.1, count)   # the rig's feet, left as they are, would glide
        shuffle = np.clip((np.arange(count) - 20) / 10.0, 0.0, 1.0) * 0.1
        heights = no_heights(count)
        for side in "LR":
            heights[side]["heel"][:, 0] = shuffle
        contacts = {side: (np.ones(count, dtype=bool), None) for side in "LR"}
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, heights)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        before = self.rig.predict(rotations, hips)["L"]["ankle"]
        after = self.rig.predict(new, lowered)["L"]["ankle"]
        np.testing.assert_allclose(after[[0, -1]], before[[0, -1]], atol=1e-9)
        # On the ground (next to a key pose the straight leg can't reach its target by a millimetre in height: the
        # hips can't go down there)
        steps = np.linalg.norm(np.diff(after[:, :2], axis=0), axis=-1)
        self.assertLess(steps[:19].max(), 2e-4)
        self.assertLess(steps[30:].max(), 2e-4)
        # During the shuffle, as fast as the model's foot (scaled), a little more for the slide it can't do still
        self.assertLess(steps[19:30].max(), 0.01 * self.rig.scale * 1.1)

    def test_foot_held_flat(self):
        """Heel and toes down, the model's foot turning and its toes lifting (Kimodo): the rig's foot doesn't turn"""
        count = self.count
        rotations, hips = standing(count)
        t = np.arange(count) / (count - 1)
        yaw = fp.axis_angle(np.broadcast_to((0.0, 0.0, 1.0), (count, 3)), 0.12 * np.sin(2.0 * np.pi * t))
        rotations["LeftFoot"] = quat.multiply(yaw, turn_x(-0.17 * np.sin(np.pi * t) ** 2))
        everywhere = np.ones(count, dtype=bool)
        contacts = {side: (everywhere, everywhere) for side in "LR"}
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        self.assertIn("LeftFoot", result.rotations)
        self.assertNotIn("RightFoot", result.rotations)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        dots = np.abs(np.sum(after["foot"] * np.asarray(leg.foot.rig_rest), axis=-1))
        np.testing.assert_allclose(dots, 1.0, atol=1e-9)
        np.testing.assert_allclose(after["ankle"], np.broadcast_to(leg.ankle_rest, (count, 3)), atol=1e-6)
        np.testing.assert_allclose(after["ball"], np.broadcast_to(leg.ball_rest, (count, 3)), atol=1e-6)

    def test_toes_not_against_contact(self):
        """Only the toes down, the model's foot toes up (its contacts and its pose disagree): the rig's foot is flat,
        rather than its toes lifting off the ground they are planted on"""
        count = self.count
        rotations, hips = standing(count)
        pitch = np.zeros(count)
        pitch[20:41] = -0.2 * np.sin(np.pi * np.arange(21) / 20)   # toes up
        rotations["LeftFoot"] = turn_x(pitch)
        heel = np.ones(count, dtype=bool)
        heel[20:41] = False
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, everywhere), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        np.testing.assert_allclose(after["ball"], np.broadcast_to(leg.ball_rest, (count, 3)), atol=1e-6)
        np.testing.assert_allclose(after["ankle"], np.broadcast_to(leg.ankle_rest, (count, 3)), atol=1e-6)

    def test_foot_bone_up(self):
        """The feet's bones pointing up (an SMPL skeleton's): the foot's forward is towards the ball of the foot, the
        foot still turns only around it or the heel, as the model's pitches, without rolling"""
        self.rig = rig_legs(foot_up=True)
        self.test_foot_not_rolled()

    def test_foot_not_rolled(self):
        """The model's foot rolling on its side one way then the other while its heel lifts (Kimodo, Storm), then
        while its toes lift: the rig's foot only turns around the ball of the foot, then around the heel, as much as
        the model's pitches; it never rolls (one edge of the sole would go into the ground)"""
        count = self.count
        rotations, hips = standing(count)
        roll = bump(count, 10, 25, 0.2) - bump(count, 25, 40, 0.2) + bump(count, 40, 55, 0.15)
        pitch = bump(count, 10, 25, 0.3) - bump(count, 40, 55, 0.2)   # the heel up, then the toes up
        rotations["LeftFoot"] = quat.multiply(turn_around((0.0, 1.0, 0.0), roll), turn_x(pitch))
        heel = np.ones(count, dtype=bool)
        toe = np.ones(count, dtype=bool)
        heel[10:25] = False
        toe[40:55] = False
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, toe), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        self.assertLess(result.missed, 1e-9)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        forward, lateral = foot_frame(leg, after["foot"])
        np.testing.assert_allclose(lateral[:, 2], 0.0, atol=1e-9)    # level crosswise: no roll
        np.testing.assert_allclose(forward[:, 0], 0.0, atol=1e-9)    # the heading held
        # The ball of the foot planted while the heel lifts, the ankle while the toes do
        np.testing.assert_allclose(after["ball"][:40], np.broadcast_to(leg.ball_rest, (40, 3)), atol=1e-6)
        np.testing.assert_allclose(after["ankle"][25:], np.broadcast_to(leg.ankle_rest, (count - 25, 3)), atol=1e-6)
        # Pitched as the model's foot: the heel up on frame 17, the toes up on frame 47
        self.assertGreater(after["ankle"][17, 2], leg.ankle_rest[2] + 0.02)
        self.assertGreater(after["ball"][47, 2], leg.ball_rest[2] + 0.015)

    def test_toes_flat(self):
        """The model's toes bent into the ground while its foot is flat, and as its heel lifts (ARDY): the rig's toes
        lie flat on the ground, bending at the ball of the foot, and the foot isn't raised off the ground by them"""
        self.rig = with_toes(self.rig)
        count = self.count
        rotations, hips = standing(count)
        bent = np.full(count, 0.5)   # toes down
        bent[[0, count - 1]] = 0.0   # the key poses' toes flat
        for prefix in ("Left", "Right"):
            rotations[f"{prefix}ToeBase"] = turn_x(bent)
        rotations["LeftFoot"] = turn_x(bump(count, 25, 45, 0.4))   # the heel lifts
        heel = np.ones(count, dtype=bool)
        heel[25:45] = False
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, everywhere), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[[0, count - 1]] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        points = self.rig.predict(new, lowered)
        for leg in self.rig.legs:
            after = points[leg.side]
            dots = np.abs(np.sum(after["toes"] * np.asarray(leg.toes.rig_rest), axis=-1))
            np.testing.assert_allclose(dots, 1.0, atol=1e-9)
            np.testing.assert_allclose(after["tip"][:, 2], leg.tip_rest[2], atol=1e-6)
            np.testing.assert_allclose(after["ball"], np.broadcast_to(leg.ball_rest, (count, 3)), atol=1e-6)
        self.assertGreater(points["L"]["ankle"][35, 2], self.rig.legs[0].ankle_rest[2] + 0.02)

    def test_key_pose_pushing_off(self):
        """A contact ending on a key pose that pushes off from the toes, the heel up and the toes bent into the
        ground, a few frames after the heel starts to lift (the Phase 1 rig with Kimodo): before that the foot and
        the toes lie flat on the ground, the foot isn't raised off it; they go to the key pose next to it only"""
        self.rig = with_toes(self.rig)
        count = self.count
        rotations, hips = standing(count)
        key = 40
        lift = np.zeros(count)
        lift[38:41] = (0.1, 0.2, 0.35)   # the heel lifting, up 0.35 rad on the key pose
        rotations["LeftFoot"] = turn_x(lift)
        toes = np.zeros(count)
        toes[key] = 0.3                   # the key pose's toes bent into the ground
        rotations["LeftToeBase"] = turn_x(toes)
        rotations["RightToeBase"] = turn_x(np.zeros(count))
        heel = np.zeros(count, dtype=bool)
        heel[:38] = True
        toe = np.zeros(count, dtype=bool)
        toe[:41] = True
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, toe), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[key] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        far = slice(0, 32)
        for orientations, rest in ((after["foot"], leg.foot.rig_rest), (after["toes"], leg.toes.rig_rest)):
            dots = np.abs(np.sum(orientations[far] * np.asarray(rest), axis=-1))
            np.testing.assert_allclose(dots, 1.0, atol=1e-9)
        # On the ground, still (where the key pose's ball of the foot puts it: its foot turns around the ankle)
        np.testing.assert_allclose(after["ankle"][far, 2], leg.ankle_rest[2], atol=1e-6)
        np.testing.assert_allclose(after["ankle"][far], np.broadcast_to(after["ankle"][0], (32, 3)), atol=1e-9)
        # The key pose as it is
        before = self.rig.predict(rotations, hips)["L"]
        np.testing.assert_allclose(after["ankle"][key], before["ankle"][key], atol=1e-9)

    def test_key_pose_on_tiptoe(self):
        """A contact ending on a key pose on tiptoe: the heel up, the toes bent into the ground, the hips raised so
        that the toes' tip is on the ground and the ball of the foot above it. Before that the foot lies flat on the
        ground (it doesn't hover at the key pose's ball of the foot's height); it rises to the key pose next to it"""
        self.rig = with_toes(self.rig)
        count = self.count
        rotations, hips = standing(count)
        leg = self.rig.legs[0]
        for prefix in ("Left", "Right"):     # the knees bent a little
            rotations[f"{prefix}Leg"] = turn_x(np.full(count, -0.3))
            rotations[f"{prefix}Shin"] = turn_x(np.full(count, 0.3))
        hips[:, 2] -= (np.linalg.norm(leg.knee) + np.linalg.norm(leg.ankle)) * (1.0 - np.cos(0.3)) / self.rig.scale
        key = 40
        lift = np.zeros(count)
        lift[38:41] = (0.1, 0.2, 0.35)
        rotations["LeftFoot"] = turn_x(lift)
        toes = np.zeros(count)
        toes[36:41] = (0.1, 0.2, 0.3, 0.4, 0.5)
        rotations["LeftToeBase"] = turn_x(toes)
        rotations["RightToeBase"] = turn_x(np.zeros(count))
        tip = self.rig.predict(rotations, hips)["L"]["tip"][key, 2]
        hips[:, 2] += (leg.tip_rest[2] - tip) * fp._smooth_weight((np.arange(count) - 36.0) / 4.0) / self.rig.scale
        before = self.rig.predict(rotations, hips)["L"]
        self.assertAlmostEqual(before["tip"][key, 2], leg.tip_rest[2], places=9)
        self.assertGreater(before["ball"][key, 2] - leg.ball_rest[2], 0.02)
        heel = np.zeros(count, dtype=bool)
        heel[:38] = True
        toe = np.zeros(count, dtype=bool)
        toe[:41] = True
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (heel, toe), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[key] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        far = slice(0, 32)
        np.testing.assert_allclose(after["ankle"][far, 2], leg.ankle_rest[2], atol=1e-6)
        np.testing.assert_allclose(after["ankle"][far], np.broadcast_to(after["ankle"][0], (32, 3)), atol=1e-9)
        np.testing.assert_allclose(after["ankle"][key], before["ankle"][key], atol=1e-9)
        # Rising to it no faster than the model's foot, never through the ground, the leg reaching
        steps = np.linalg.norm(np.diff(after["ankle"][30:key + 1], axis=0), axis=-1)
        self.assertLess(np.max(steps), np.max(np.linalg.norm(np.diff(before["ankle"][30:key + 1], axis=0), axis=-1)))
        self.assertGreater(np.min(after["tip"][:key + 1, 2] - leg.tip_rest[2]), -1e-6)
        self.assertLess(result.missed, 1e-6)

    def test_flat_key_pose_held(self):
        """A key pose with the heel and the toes down, its foot and toes a little turned: the foot and the toes stay
        as the key pose has them over the whole contact"""
        self.rig = with_toes(self.rig)
        count = self.count
        rotations, hips = standing(count)
        key = 30
        pitch = np.zeros(count)
        pitch[key] = -0.05                # the toes up a little
        rotations["LeftFoot"] = turn_x(pitch)
        toes = np.zeros(count)
        toes[key] = -0.1
        rotations["LeftToeBase"] = turn_x(toes)
        rotations["RightToeBase"] = turn_x(np.zeros(count))
        everywhere = np.ones(count, dtype=bool)
        contacts = {"L": (everywhere, everywhere), "R": (everywhere, everywhere)}
        fixed = np.zeros(count, dtype=bool)
        fixed[key] = True
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        after = self.rig.predict(new, lowered)["L"]
        for name in ("foot", "toes"):
            dots = np.abs(np.sum(after[name] * after[name][key], axis=-1))
            np.testing.assert_allclose(dots, 1.0, atol=1e-9)
        np.testing.assert_allclose(after["ankle"], np.broadcast_to(after["ankle"][key], (count, 3)), atol=1e-9)

    def test_planted_height_still(self):
        """The model's feet below or above their rest height during a contact without a key pose, by more on some
        frames than on others: the rig's planted ankle stays on the ground, at its rest height"""
        count = self.count
        rotations, hips = standing(count)
        contacts = {side: (np.ones(count, dtype=bool), None) for side in "LR"}
        for base in (-0.01, 0.02):
            heights = no_heights(count)
            for side in "LR":
                for key in ("heel", "toe"):
                    heights[side][key][:, 2] = base + 0.008 * np.sin(np.arange(count) * 0.5)
            result = fp.plant(self.rig, rotations, hips, FPS, contacts, np.zeros(count, dtype=bool), heights)
            new, lowered = applied(rotations, hips, result, self.rig.scale)
            points = self.rig.predict(new, lowered)
            for leg in self.rig.legs:
                ankle = points[leg.side]["ankle"]
                np.testing.assert_allclose(ankle, np.broadcast_to(ankle[0], (count, 3)), atol=1e-9)
                self.assertAlmostEqual(ankle[0, 2], leg.ankle_rest[2], places=9)

    def test_floating_contact_on_ground(self):
        """The model's feet 2 cm above the ground while it says they are down, no key pose (Kimodo's walk on the
        Phase 1 rig): the rig's feet are put on the ground, the hips going down where the legs can't reach"""
        count = self.count
        rotations, hips = standing(count)
        hips[:, 2] += 0.025               # the rig's feet 2 cm up
        heights = no_heights(count)
        for side in "LR":
            for key in ("heel", "toe"):
                heights[side][key][:, 2] = 0.025
        everywhere = np.ones(count, dtype=bool)
        contacts = {side: (everywhere, everywhere) for side in "LR"}
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, np.zeros(count, dtype=bool), heights)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        points = self.rig.predict(new, lowered)
        for leg in self.rig.legs:
            np.testing.assert_allclose(points[leg.side]["ankle"][:, 2], leg.ankle_rest[2], atol=1e-6)
            np.testing.assert_allclose(points[leg.side]["ball"][:, 2], leg.ball_rest[2], atol=1e-6)
        self.assertGreater(result.hips_drop, 0.019)
        self.assertLess(result.missed, 1e-6)

    def walk_start(self, travel, count=40):
        """The left foot down, heel and toes, through the whole motion, a key pose on frame 0 holding it where it
        starts, while the model's hips go `travel` m (rig's size) forward or back, its foot sliding along under them
        (Kimodo starting a walk: a foot it says is down drags forward); the knees bent a little, the right foot in
        the air. Returns (rotations, hips, contacts, fixed)."""
        self.rig = with_toes(self.rig)
        rotations, hips = standing(count)
        leg = self.rig.legs[0]
        for prefix in ("Left", "Right"):
            rotations[f"{prefix}Leg"] = turn_x(np.full(count, -0.3))
            rotations[f"{prefix}Shin"] = turn_x(np.full(count, 0.3))
            rotations[f"{prefix}ToeBase"] = turn_x(np.zeros(count))
        hips[:, 2] -= (np.linalg.norm(leg.knee) + np.linalg.norm(leg.ankle)) * (1.0 - np.cos(0.3)) / self.rig.scale
        hips[:, 1] -= np.linspace(0.0, travel, count) / self.rig.scale     # forward: -Y
        everywhere = np.ones(count, dtype=bool)
        nowhere = np.zeros(count, dtype=bool)
        fixed = np.zeros(count, dtype=bool)
        fixed[0] = True
        return rotations, hips, {"L": (everywhere, everywhere), "R": (nowhere, nowhere)}, fixed

    def test_heel_lifts(self):
        """The hips going ahead of a planted foot until its leg can't reach it (Storm starting a walk with Kimodo: the
        hips went down 10 cm): its heel lifts, the foot turning around the ball of the foot, which doesn't move, as
        much as the leg needs and no more; the hips don't go down. The toes lie flat, the foot doesn't roll"""
        rotations, hips, contacts, fixed = self.walk_start(0.3)
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(len(fixed)))
        self.assertLess(result.hips_drop, 1e-9)
        self.assertLess(result.missed, 1e-6)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        before = self.rig.predict(rotations, hips)["L"]
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        count = len(fixed)
        np.testing.assert_allclose(after["ball"], np.broadcast_to(before["ball"][0], (count, 3)), atol=1e-6)
        up = result.lifted["L"]
        first = int(np.argmax(up))
        self.assertTrue(up[first:].all() and first > 10)
        np.testing.assert_allclose(after["ankle"][:first], np.broadcast_to(before["ankle"][0], (first, 3)), atol=1e-9)
        self.assertGreater(after["ankle"][-1, 2], leg.ankle_rest[2] + 0.02)
        self.assertLess(np.max(np.linalg.norm(np.diff(after["ankle"], axis=0), axis=-1)), 0.01)
        # As much as the leg needs: as straight as it may be
        length = np.linalg.norm(leg.knee) + np.linalg.norm(leg.ankle)
        extension = np.linalg.norm(after["ankle"] - after["hip"], axis=-1) / length
        np.testing.assert_allclose(extension[up], fp.STRAIGHTEST, atol=1e-6)
        self.assertGreater(result.heel_lift, 0.15)
        self.assertLess(result.heel_lift, fp.HEEL_LIFT)
        forward, lateral = foot_frame(leg, after["foot"])
        np.testing.assert_allclose(lateral[:, 2], 0.0, atol=1e-9)
        np.testing.assert_allclose(forward[:, 0], 0.0, atol=1e-9)
        dots = np.abs(np.sum(after["toes"] * np.asarray(leg.toes.rig_rest), axis=-1))
        np.testing.assert_allclose(dots, 1.0, atol=1e-9)
        np.testing.assert_allclose(after["tip"][:, 2], leg.tip_rest[2], atol=1e-6)
        # Drawn where the ball of the foot is, once the heel lifts
        points = fp.planted_points(self.rig, new, lowered, contacts, result.lifted)["L"]
        self.assertEqual([entry[0] for entry in points], ["heel"] * first + ["toe"] * (count - first))
        # Without the heel lifting, the hips went down
        with mock.patch.object(fp, "HEEL_LIFT", 0.0):
            flat = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(count))
        self.assertGreater(flat.hips_drop, 0.02)
        self.assertFalse(flat.lifted["L"].any())

    def test_heel_lift_limited(self):
        """The hips going further ahead: the heel lifts up to HEEL_LIFT from the foot's rest pitch, then the hips go
        down for the rest; the ball of the foot still doesn't move"""
        rotations, hips, contacts, fixed = self.walk_start(0.55)
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(len(fixed)))
        self.assertAlmostEqual(result.heel_lift, fp.HEEL_LIFT, places=9)
        self.assertGreater(result.hips_drop, 0.02)
        self.assertLess(result.missed, 1e-6)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        before = self.rig.predict(rotations, hips)["L"]
        after = self.rig.predict(new, lowered)["L"]
        np.testing.assert_allclose(after["ball"], np.broadcast_to(before["ball"][0], (len(fixed), 3)), atol=1e-6)

    def test_heel_down_in_front(self):
        """The hips going back from a planted foot until its leg can't reach it: the foot in front of them keeps its
        heel down, the hips go down"""
        rotations, hips, contacts, fixed = self.walk_start(-0.3)
        result = fp.plant(self.rig, rotations, hips, FPS, contacts, fixed, no_heights(len(fixed)))
        self.assertFalse(result.lifted["L"].any())
        self.assertGreater(result.hips_drop, 0.02)
        self.assertLess(result.missed, 1e-6)
        new, lowered = applied(rotations, hips, result, self.rig.scale)
        before = self.rig.predict(rotations, hips)["L"]
        after = self.rig.predict(new, lowered)["L"]
        leg = self.rig.legs[0]
        np.testing.assert_allclose(after["ankle"], np.broadcast_to(before["ankle"][0], (len(fixed), 3)), atol=1e-6)
        dots = np.abs(np.sum(after["foot"] * np.asarray(leg.foot.rig_rest), axis=-1))
        np.testing.assert_allclose(dots, 1.0, atol=1e-9)

    def test_not_straightened(self):
        """A leg isn't made straighter than STRAIGHTEST (or the model's, if straighter): the hips go down instead"""
        self.rig = rig_legs(thigh=0.36, shin=0.36, scale=1.0)
        self.contacts = contacts_from(self.rig, self.rotations, self.hips, self.count)
        result = self.plant()
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        before = self.rig.predict(self.rotations, self.hips)
        after = self.rig.predict(rotations, hips)
        for side in "LR":
            length = 0.72
            was = np.linalg.norm(before[side]["ankle"] - before[side]["hip"], axis=-1) / length
            now = np.linalg.norm(after[side]["ankle"] - after[side]["hip"], axis=-1) / length
            self.assertTrue((now <= np.maximum(was, fp.STRAIGHTEST) + 1e-9).all())

    def test_toe_tip(self):
        """The toe tip stays above the ground too: a foot pointing down raises the ankle"""
        for leg in self.rig.legs:
            leg.toes = fp.Bone(f"{'Left' if leg.side == 'L' else 'Right'}ToeBase", fp.REST_OFFSET,
                               pointing((0.0, -1.0, 0.0)), pointing((0.0, -1.0, 0.0)))
            leg.tip = (0.0, 0.06, 0.0)
            leg.tip_rest = tuple(np.array(leg.ball_rest) + (0.0, -0.06, 0.0))
        count = self.count
        for prefix in ("Left", "Right"):
            self.rotations[f"{prefix}ToeBase"] = turn_x(np.full(count, -0.8))  # toes pointing down
        no_contact = {side: (np.zeros(count, dtype=bool), None) for side in "LR"}
        result = self.plant(contacts=no_contact)
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        points = self.rig.predict(rotations, hips)
        for leg in self.rig.legs:
            self.assertGreater(points[leg.side]["tip"][:, 2].min(), leg.tip_rest[2] - 1e-6)

    def test_planted_points(self):
        """Where the feet are planted, for the overlay: the ankle while the heel is down, None in the air"""
        result = self.plant()
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        points = fp.planted_points(self.rig, rotations, hips, self.contacts)
        heel = fp.clean_contacts(self.contacts["L"][0])
        ankle = self.rig.predict(rotations, hips)["L"]["ankle"]
        for frame, entry in enumerate(points["L"]):
            if heel[frame]:
                self.assertEqual(entry[0], "heel")
                np.testing.assert_allclose(entry[1], ankle[frame])
            else:
                self.assertIsNone(entry)

    def test_no_toes(self):
        self.rig = rig_legs(toes=False)
        result = self.plant()
        rotations, hips = applied(self.rotations, self.hips, result, self.rig.scale)
        self.assertLess(max(self.slides(rotations, hips, side) for side in "LR"), 1e-6)

    def test_model_positions(self):
        names, parents = ["Hips", "Leg", "Shin"], [-1, 0, 1]
        rest = np.array(((0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.1, 0.0, 0.5)))
        rotations = {"Hips": np.tile((1.0, 0.0, 0.0, 0.0), (1, 1)), "Leg": turn_x([np.pi / 2])}
        positions = fp.model_positions(names, parents, rest, rotations, [(0.0, 0.0, 1.0)])
        np.testing.assert_allclose(positions[0, 2], (0.1, 0.5, 1.0), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
