"""Feet planted on the user's rig: the model's motion corrected in the rig's proportions before it is written. No bpy.

The retargeting copies the legs' directions and the feet's rotations, and moves the hips by the model's movement
scaled to the rig's size. A rig whose legs aren't in SOMA's proportions (CloudRig's Storm) then gets its feet in other
places than the model's: they slide while the model's are planted, and may sink. Since every bone read on the rig is
a known function of the model's pose and the rig's rest geometry, where the rig's feet land is computed here from
the motion alone (`RigLegs.predict`), without evaluating the rig. `plant` then corrects the motion so that:
- during each foot contact (from the model, or inferred from its feet), the foot stays where it is planted: the ankle
  while the heel is down, the ball of the foot while only the toes are, which doesn't move when the heel lifts or
  comes down; it slides only to meet the rig's foot on the key poses, where the model's foot moves between them;
- the ankle and the ball of the foot never go lower than at rest (unless the model's go lower than theirs);
- where a leg can't reach its foot, the hips are lowered (height only, smoothly: the path on the ground is kept);
- the legs are put there by a two-bone IK on the thigh and the shin, in the knee's plane; the foot keeps its
  orientation (poses are rotations from rest in world space: turning the thigh doesn't turn the foot);
- the fixed frames (key poses, the motion around a regenerated segment) never change: a contact through one is planted
  where the rig's foot is there, the corrections fade out next to them.
Only the thighs' and shins' rotations and the root's height change. Positions are in the model armature's space
(Blender conventions, Z up, its ground at z = 0), in meters, which is the character's ground frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import quat

ROLL = "ROLL"
REST_OFFSET = "REST_OFFSET"

# Contact inferred from a model joint (a backend sending no contacts): slower than this (m/s, model's size) and
# within this height above its rest height (m). Kimodo's own detection uses 0.15 m/s and 0.10 m above the floor.
CONTACT_SPEED = 0.15
CONTACT_HEIGHT = 0.05
# Corrections fade in and out over this time around a contact and next to a fixed frame (s)
RAMP_TIME = 0.15
# The hips are lowered smoothly over this time on each side of where a leg can't reach (s)
HIPS_TIME = 0.25
# The IK leaves the leg this much short of fully straight (fraction of its length): a straight leg has no bend plane
REACH = 0.999
# ... and never straightens it further than this, unless the model's leg is straighter: the hips go down instead. A
# leg made nearly straight pops in Rigify's IK chain (its knee doesn't straighten, then jumps forward)
STRAIGHTEST = 0.98
# A knee closer than this to the hip-ankle line (fraction of the leg's length) is straight: it bends forward
STRAIGHT_KNEE = 0.01
# Contacts shorter than this are ignored, and gaps shorter than this inside one are filled (frames)
MIN_FRAMES = 2
# A planted point going from where the rig's is on one fixed frame to where it is on the next slides as the model's
# planted joint travels, plus this much per frame (m, model's size): it slides evenly when the model's joint is still
SLIDE_STEP = 1e-4


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.0)


def rotation_between(a, b):
    """The smallest rotations (..., 4) taking the directions a to the directions b (..., 3)"""
    a, b = _unit(a), _unit(b)
    axis = np.cross(a, b)
    w = 1.0 + np.sum(a * b, axis=-1, keepdims=True)
    q = np.concatenate((w, axis), axis=-1)
    # Opposite directions: half a turn around any axis perpendicular to a
    opposite = w[..., 0] < 1e-9
    if np.any(opposite):
        other = np.where(np.abs(a[..., :1]) < 0.9, np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)))
        perpendicular = _unit(np.cross(a, other))
        q = np.where(opposite[..., None], np.concatenate((np.zeros_like(w), perpendicular), axis=-1), q)
    return quat.normalize(q)


def axis_angle(axis, angle):
    """Rotations (..., 4) of `angle` (...) radians around unit axes (..., 3)"""
    return quat.from_axis_angle(np.asarray(axis, dtype=np.float64) * np.asarray(angle, dtype=np.float64)[..., None])


@dataclass
class Bone:
    """A bone read on the rig, written from a model joint. joint: the model's joint. mode: ROLL (the read bone takes
    the joint's direction, turned by `roll` around it; by `turn` in the joint's frame when given: the rotation of
    core.retarget.pairs.roll_rotation, for bones that don't lie along their limbs) or REST_OFFSET (it turns from its
    rest like the joint). model_rest / rig_rest: their rest orientations (w, x, y, z)."""
    joint: str
    mode: str
    model_rest: tuple
    rig_rest: tuple
    roll: float = 0.0
    turn: tuple | None = None

    def orientation(self, rotations):
        """The read bone's orientation (..., 4) for the joint's rotations from rest (..., 4)"""
        if self.mode == ROLL:
            twist = self.turn if self.turn is not None else (np.cos(0.5 * self.roll), 0.0, np.sin(0.5 * self.roll),
                                                             0.0)
            return quat.multiply(rotations, quat.multiply(self.model_rest, twist))
        return quat.multiply(rotations, self.rig_rest)


@dataclass
class Leg:
    """One leg of the rig. knee / ankle / ball: the head of the shin's, the foot's and the toes' read bones in the frame
    of the bone above them at rest (the thigh's, the shin's, the foot's): where they are follows from its orientation.
    hip: the thigh's head from the hips' read bone's head, at rest (it turns with the hips). ankle_rest / ball_rest:
    their rest positions. heel / toe: the model joints whose contacts plant the ankle and the ball (the foot's and the
    toes' joints). toes / tip / tip_rest: the toes' read bone, its tail in its rest frame and at rest (the toe tip,
    kept above the ground too), or None."""
    side: str
    thigh: Bone
    shin: Bone
    foot: Bone
    hip: tuple
    knee: tuple
    ankle: tuple
    ball: tuple | None
    ankle_rest: tuple
    ball_rest: tuple | None
    heel: str
    toe: str | None
    toes: Bone | None = None
    tip: tuple | None = None
    tip_rest: tuple | None = None


@dataclass
class RigLegs:
    """The rig's hips and legs, as the retargeting poses them from the model. hips: the hips' read bone, written from
    the model joint `hips.joint` and moved by its movement times `scale` (rig size / model size) from `hips_rest`
    (where the read bone's head is at rest); model_hips_rest: where the joint's head is at rest."""
    hips: Bone
    hips_rest: tuple
    model_hips_rest: tuple
    scale: float
    legs: list = field(default_factory=list)

    @property
    def joints(self):
        """The model joints the prediction reads"""
        names = {self.hips.joint}
        for leg in self.legs:
            names |= {leg.thigh.joint, leg.shin.joint, leg.foot.joint}
            if leg.toes is not None:
                names.add(leg.toes.joint)
        return names

    def predict(self, rotations, hips_positions):
        """Where the rig's bones are for these model poses: rotations {joint: (T, 4) rotation from rest}, the hips
        joint's head (T, 3). Returns {"hips": (T, 3), side: {"hip", "knee", "ankle", "ball", "tip": (T, 3) or None,
        "thigh", "shin", "foot": (T, 4) orientations}}."""
        hips_positions = np.asarray(hips_positions, dtype=np.float64)
        hips = np.asarray(self.hips_rest) + self.scale * (hips_positions - np.asarray(self.model_hips_rest))
        hips_turn = quat.multiply(self.hips.orientation(rotations[self.hips.joint]),
                                  quat.conjugate(self.hips.rig_rest))
        result = {"hips": hips}
        for leg in self.legs:
            thigh = leg.thigh.orientation(rotations[leg.thigh.joint])
            shin = leg.shin.orientation(rotations[leg.shin.joint])
            foot = leg.foot.orientation(rotations[leg.foot.joint])
            hip = hips + quat.rotate(hips_turn, np.broadcast_to(leg.hip, hips.shape))
            knee = hip + quat.rotate(thigh, np.broadcast_to(leg.knee, hips.shape))
            ankle = knee + quat.rotate(shin, np.broadcast_to(leg.ankle, hips.shape))
            ball = None if leg.ball is None else ankle + quat.rotate(foot, np.broadcast_to(leg.ball, hips.shape))
            tip = None
            if ball is not None and leg.toes is not None and leg.tip is not None:
                toes = leg.toes.orientation(rotations[leg.toes.joint])
                tip = ball + quat.rotate(toes, np.broadcast_to(leg.tip, hips.shape))
            result[leg.side] = {"hip": hip, "knee": knee, "ankle": ankle, "ball": ball, "tip": tip,
                                "thigh": thigh, "shin": shin, "foot": foot}
        return result


### Contacts

def infer_contacts(positions, rest_height, fps):
    """A joint's contacts (T bools) from its positions (T, 3): slow and near its rest height"""
    positions = np.asarray(positions, dtype=np.float64)
    if len(positions) < 2:
        return np.zeros(len(positions), dtype=bool)
    step = np.linalg.norm(np.diff(positions, axis=0), axis=-1) * fps
    # Each frame's speed: the slower of the steps before and after it (a contact's first and last frames count)
    speed = np.minimum(np.concatenate((step[:1], step)), np.concatenate((step, step[-1:])))
    return (speed < CONTACT_SPEED) & (positions[:, 2] - rest_height < CONTACT_HEIGHT)


def clean_contacts(contacts, min_frames=MIN_FRAMES):
    """Gaps shorter than min_frames filled, then contacts shorter than min_frames removed"""
    contacts = np.array(contacts, dtype=bool)
    for value in (False, True):
        runs = _runs(contacts == value)
        for start, end in runs:
            inside = start > 0 and end < len(contacts)
            if end - start < min_frames and (inside or value):
                contacts[start:end] = not value
    return contacts


def _runs(mask):
    """[(start, end)) of the runs of True in a bool array"""
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def cleaned(heel, toe):
    """(heel, toe or None, down): a foot's contacts as they are planted (clean_contacts), down while either is"""
    heel = clean_contacts(heel)
    toe = clean_contacts(toe) if toe is not None else None
    down = clean_contacts(heel | toe if toe is not None else heel)
    return heel, toe, down


def planted_points(rig_legs, rotations, hips_positions, contacts):
    """Where each foot is planted, frame by frame: {side: [None, or ("heel", ankle (3,)) while the heel is down, or
    ("toe", ball of the foot (3,)) while only the toes are]}, for the model poses given (corrected by plant: the
    rig's planted points)"""
    points = rig_legs.predict(rotations, hips_positions)
    result = {}
    for leg in rig_legs.legs:
        heel, toe, down = cleaned(*contacts[leg.side])
        where = points[leg.side]
        frames = []
        for i in range(len(down)):
            if not down[i]:
                frames.append(None)
            elif heel[i] or where["ball"] is None:
                frames.append(("heel", where["ankle"][i]))
            else:
                frames.append(("toe", where["ball"][i]))
        result[leg.side] = frames
    return result


def model_positions(names, parents, rest_heads, rotations, root_positions):
    """The model joints' heads (T, joints, 3) from rotations from rest {joint: (T, 4)} (a joint missing keeps its
    parent's) and the root joint's head (T, 3). names / parents (index or -1) / rest_heads: the skeleton, parents
    first."""
    root_positions = np.asarray(root_positions, dtype=np.float64)
    count = len(root_positions)
    rest_heads = np.asarray(rest_heads, dtype=np.float64)
    positions = np.empty((count, len(names), 3))
    turns = {}
    identity = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
    for index, name in enumerate(names):
        parent = parents[index]
        if parent < 0:
            positions[:, index] = root_positions
            parent_turn = identity
        else:
            parent_turn = turns[parent]
            positions[:, index] = positions[:, parent] + quat.rotate(parent_turn, rest_heads[index] - rest_heads[parent])
        turns[index] = np.asarray(rotations[name], dtype=np.float64) if name in rotations else parent_turn
    return positions


### Planting

@dataclass
class PlantResult:
    """thigh / shin rotations from rest {joint: (T, 4)} for the legs' joints, root height change (T) (model's size),
    and what was done: stances (contacts planted) per side, the hips lowered at most (m, rig's size), the ankles'
    largest correction (m), the IK's misses (m: a target out of reach even with the hips lowered)"""
    rotations: dict
    root_drop: np.ndarray
    stances: dict
    hips_drop: float
    largest: float
    missed: float


def _smooth_weight(x):
    """0 -> 0, 1 -> 1, flat at both ends"""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _distance_to(mask):
    """Each frame's distance in frames to the nearest True of mask (inf if none)"""
    count = len(mask)
    where = np.flatnonzero(mask)
    if not len(where):
        return np.full(count, np.inf)
    index = np.arange(count)
    position = np.clip(np.searchsorted(where, index), 0, len(where) - 1)
    before = np.abs(index - where[np.clip(position - 1, 0, len(where) - 1)])
    after = np.abs(index - where[position])
    return np.minimum(before, after).astype(np.float64)


def _heights(model_feet, key):
    """The model joint's heights above its rest (T), or zeros without it"""
    where = model_feet.get(key)
    if where is None:
        return np.zeros(len(model_feet["heel"]))
    return np.asarray(where)[:, 2] - model_feet[f"{key}_rest"]


def _stance_targets(leg, points, heel, toe, fixed, start, end, model_feet, scale):
    """The ankle's target on each frame of one stance [start, end), (n, 3). points: the leg's predicted points. heel /
    toe: contacts (T bools). fixed: frames that must not change (T bools). model_feet: {"heel", "toe": (T, 3) the
    model joints' positions or None, "heel_rest", "toe_rest": their rest heights}.
    The planted point doesn't move: the ankle while the heel is down, the ball of the foot while only the toes are.
    Where it changes, the foot turns around the ball of the foot, which stays where it is; the height above its rest
    carries over. It moves only to meet the rig's point on the fixed frames (key poses, the motion around a
    regenerated segment): between two of them, as the model's planted joint travels (a shuffle towards a key pose),
    nowhere else. Without a fixed frame, it is where the rig's point is on average, at the model's joint's height
    above its rest (scaled) on average."""
    frames = np.arange(start, end)
    count = len(frames)
    use_ball = leg.ball is not None and model_feet.get("toe") is not None
    # The point planted: the ankle while the heel is down, else the ball of the foot
    on_ball = np.array([use_ball and not heel[f] and toe is not None and bool(toe[f]) for f in frames], dtype=bool)
    ankle = points["ankle"][frames]
    heel_model = scale * np.asarray(model_feet["heel"], dtype=np.float64)[frames]
    if use_ball:
        offset = quat.rotate(points["foot"][frames], np.broadcast_to(leg.ball, (count, 3)))
        predicted = np.where(on_ball[:, None], points["ball"][frames], ankle)
        rest = np.where(on_ball, leg.ball_rest[2], leg.ankle_rest[2])
        model = np.where(on_ball[:, None], scale * np.asarray(model_feet["toe"], dtype=np.float64)[frames],
                         heel_model)
        model_height = np.where(on_ball, _heights(model_feet, "toe")[frames], _heights(model_feet, "heel")[frames])
    else:
        offset = np.zeros((count, 3))
        predicted = ankle
        rest = np.full(count, float(leg.ankle_rest[2]))
        model = heel_model
        model_height = _heights(model_feet, "heel")[frames]
    # Where the planted point changes, the ball of the foot stays: the heel lifting, the ball where the foot put it on
    # the frame before; the heel coming down, the ankle where the foot puts it then
    jump = np.zeros((count, 2))
    for i in range(1, count):
        if on_ball[i] and not on_ball[i - 1]:
            jump[i] = offset[i - 1, :2]
        elif on_ball[i - 1] and not on_ball[i]:
            jump[i] = -offset[i, :2]
    chain = np.cumsum(jump, axis=0)
    # Each frame's planted point is (place + chain, rest + height): place and height are the same on every frame but
    # between fixed frames, where they go from one fixed frame's to the next's as the model's planted joint travels
    place = predicted[:, :2] - chain
    height = predicted[:, 2] - rest
    anchors = np.flatnonzero(np.asarray(fixed, dtype=bool)[frames])
    if len(anchors):
        steps = np.linalg.norm(np.diff(model[:, :2], axis=0), axis=-1)
        steps[on_ball[1:] != on_ball[:-1]] = 0.0   # another joint planted: not a slide
        travel = np.concatenate(([0.0], np.cumsum(steps + SLIDE_STEP * scale)))
        place = np.stack([np.interp(travel, travel[anchors], place[anchors, axis]) for axis in range(2)], axis=-1)
        height = np.interp(travel, travel[anchors], height[anchors])
    else:
        place = np.broadcast_to(place.mean(axis=0), (count, 2))
        height = np.full(count, float(np.mean(model_height)) * scale)
    planted = np.concatenate((place + chain, (rest + height)[:, None]), axis=-1)
    # The ankle's target on each frame
    return planted - offset * on_ball[:, None]


def _floor(leg, points, model_feet, scale):
    """The lowest heights (T) the ankle may have: the ankle, the ball of the foot and the toe tip not lower than at
    rest, unless the model's joints go lower than theirs (scaled)"""
    floor = leg.ankle_rest[2] + np.minimum(0.0, _heights(model_feet, "heel") * scale)
    if leg.ball is not None:
        toe_lift = np.minimum(0.0, _heights(model_feet, "toe") * scale)
        floor = np.maximum(floor, leg.ball_rest[2] + toe_lift - (points["ball"][:, 2] - points["ankle"][:, 2]))
        if points.get("tip") is not None:
            floor = np.maximum(floor, leg.tip_rest[2] + toe_lift - (points["tip"][:, 2] - points["ankle"][:, 2]))
    return floor


def _reach(points, length):
    """How far each frame's leg may reach (T): no straighter than STRAIGHTEST, or than the model's leg if it is
    straighter, nor than REACH"""
    extension = np.linalg.norm(points["ankle"] - points["hip"], axis=-1) / length
    return np.clip(extension, STRAIGHTEST, REACH) * length


def _two_bone(thigh_vector, shin_vector, hip, target, bend_hint, reach):
    """Two-bone IK, one frame: the rotations (thigh's, shin's) taking the thigh and shin vectors so the chain from hip
    ends on target, the knee kept in its plane. bend_hint: the bend axis when the leg is straight. reach: the farthest
    the leg goes. Returns (thigh rotation, shin rotation, distance missed)."""
    l1, l2 = np.linalg.norm(thigh_vector), np.linalg.norm(shin_vector)
    wanted = target - hip
    distance = np.linalg.norm(wanted)
    clamped = min(max(distance, abs(l1 - l2) * 1.001 + 1e-6), reach)
    axis = np.cross(thigh_vector, shin_vector)
    # The knee's distance from the hip-ankle line: on a nearly straight leg the plane is noise (it may even point
    # backwards): the knee bends forward
    if np.linalg.norm(axis) / np.linalg.norm(thigh_vector + shin_vector) < STRAIGHT_KNEE * (l1 + l2):
        axis = bend_hint
    axis = _unit(axis)
    current = np.arccos(np.clip(np.dot(thigh_vector, shin_vector) / (l1 * l2), -1.0, 1.0))
    goal = np.arccos(np.clip((clamped ** 2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0))
    bend = axis_angle(axis, goal - current)
    end = thigh_vector + quat.rotate(bend, shin_vector)
    swing = rotation_between(end, wanted) if distance > 1e-9 else np.array((1.0, 0.0, 0.0, 0.0))
    return swing, quat.multiply(swing, bend), max(0.0, distance - clamped)


def plant(rig_legs, rotations, hips_positions, fps, contacts, fixed, model_feet, forward=(0.0, -1.0, 0.0)):
    """Plant the rig's feet. rotations {joint: (T, 4)}: the model's rotations from rest (at least rig_legs.joints) on T
    consecutive frames; hips_positions (T, 3): the model's hips joint's head; fps; contacts {side: (heel (T bools),
    toe (T bools) or None)}; fixed (T bools): frames that must not change; model_feet {side: {"heel", "toe": (T, 3)
    or None, "heel_rest", "toe_rest": heights}}: the model's foot and toe joints, where they are and their rest heights
    (model's size). forward: the character's facing at rest
    (the knees bend that way when a leg is straight). Returns a PlantResult."""
    fixed = np.asarray(fixed, dtype=bool)
    count = len(fixed)
    scale = rig_legs.scale
    points = rig_legs.predict(rotations, hips_positions)
    ramp = max(1.0, RAMP_TIME * fps)
    fixed_fade = _smooth_weight(_distance_to(fixed) / ramp)
    targets = {}
    floors = {}
    moved = {}
    stances = {}
    for leg in rig_legs.legs:
        heel, toe, down = cleaned(*contacts[leg.side])
        leg_points = points[leg.side]
        ankle = leg_points["ankle"]
        correction = np.zeros((count, 3))
        runs = _runs(down)
        stances[leg.side] = len(runs)
        for start, end in runs:
            ankle_target = _stance_targets(leg, leg_points, heel, toe, fixed, start, end, model_feet[leg.side],
                                           scale)
            correction[start:end] = ankle_target - ankle[start:end]
            # Faded out around the stance, from its ends' corrections
            for edge, direction in ((start, -1), (end - 1, 1)):
                for k in range(1, int(np.ceil(ramp)) + 1):
                    frame = edge + direction * k
                    if not 0 <= frame < count or down[frame]:
                        break
                    w = _smooth_weight(1.0 - k / (ramp + 1.0)) * fixed_fade[frame]
                    correction[frame] += w * correction[edge]
        target = ankle + correction
        target[fixed] = ankle[fixed]
        # Never through the ground
        floor = floors[leg.side] = _floor(leg, leg_points, model_feet[leg.side], scale)
        low = (target[:, 2] < floor) & ~fixed
        target[low, 2] = floor[low]
        targets[leg.side] = target
        moved[leg.side] = ((np.linalg.norm(correction, axis=-1) > 1e-9) | low) & ~fixed

    # The hips lowered where a leg can't reach its target, smoothly; never on a fixed frame
    needed = np.zeros(count)
    reaches = {}
    for leg in rig_legs.legs:
        hip = points[leg.side]["hip"]
        reach = reaches[leg.side] = _reach(points[leg.side], np.linalg.norm(leg.knee) + np.linalg.norm(leg.ankle))
        offset = targets[leg.side] - hip
        flat = np.linalg.norm(offset[:, :2], axis=-1)
        vertical = np.sqrt(np.maximum(reach * reach - flat * flat, 0.0))
        # Lowered by this much, the hip is `reach` from the target (or level with it, out of reach on the ground)
        drop = np.maximum(-offset[:, 2] - vertical, 0.0)
        drop = np.where(flat >= reach, np.maximum(-offset[:, 2], 0.0), drop)
        needed = np.maximum(needed, np.where(moved[leg.side], drop, 0.0))
    width = max(1.0, HIPS_TIME * fps)
    lowered = np.zeros(count)
    for frame in np.flatnonzero(needed > 0.0):
        span = np.arange(max(0, frame - int(width)), min(count, frame + int(width) + 1))
        falloff = 0.5 * (1.0 + np.cos(np.pi * np.abs(span - frame) / (width + 1.0)))
        lowered[span] = np.maximum(lowered[span], needed[frame] * falloff)
    lowered *= fixed_fade

    # Two-bone IK on each leg, wherever its target or the hips changed
    forward = _unit(np.asarray(forward, dtype=np.float64))
    hips_turn = quat.multiply(rig_legs.hips.orientation(rotations[rig_legs.hips.joint]),
                              quat.conjugate(rig_legs.hips.rig_rest))
    facing = quat.rotate(hips_turn, np.broadcast_to(forward, (count, 3)))
    result = {}
    largest = missed = 0.0
    for leg in rig_legs.legs:
        leg_points = points[leg.side]
        thigh_rotations = np.array(rotations[leg.thigh.joint], dtype=np.float64)
        shin_rotations = np.array(rotations[leg.shin.joint], dtype=np.float64)
        down = lowered[:, None] * np.array((0.0, 0.0, 1.0))
        hip = leg_points["hip"] - down
        # A foot with nothing to correct follows the hips down as it is (the leg isn't solved again: a straight
        # leg bent by a hair upsets Rigify's IK knee), unless that takes it through the ground
        target = np.where(moved[leg.side][:, None], targets[leg.side], leg_points["ankle"] - down)
        low = ~moved[leg.side] & ~fixed & (target[:, 2] < floors[leg.side])
        target[low, 2] = floors[leg.side][low]
        changed = (moved[leg.side] | low) & ~fixed
        for frame in np.flatnonzero(changed):
            thigh_vector = leg_points["knee"][frame] - leg_points["hip"][frame]
            shin_vector = leg_points["ankle"][frame] - leg_points["knee"][frame]
            hint = np.cross(thigh_vector, -facing[frame])
            thigh_turn, shin_turn, miss = _two_bone(thigh_vector, shin_vector, hip[frame], target[frame], hint,
                                                    reaches[leg.side][frame])
            thigh_rotations[frame] = quat.multiply(thigh_turn, thigh_rotations[frame])
            shin_rotations[frame] = quat.multiply(shin_turn, shin_rotations[frame])
            missed = max(missed, miss)
        largest = max(largest, float(np.max(np.linalg.norm(target - leg_points["ankle"], axis=-1), initial=0.0)))
        result[leg.thigh.joint] = quat.make_continuous(thigh_rotations)
        result[leg.shin.joint] = quat.make_continuous(shin_rotations)
    return PlantResult(result, lowered / scale, stances, float(np.max(lowered, initial=0.0)), largest, missed)
