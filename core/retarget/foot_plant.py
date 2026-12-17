"""Feet planted on the user's rig: the model's motion corrected in the rig's proportions before it is written. No bpy.

The retargeting copies the legs' directions and the feet's rotations, and moves the hips by the model's movement
scaled to the rig's size. A rig whose legs aren't in SOMA's proportions (CloudRig's Storm) then gets its feet in other
places than the model's: they slide while the model's are planted, and may sink. Since every bone read on the rig is
a known function of the model's pose and the rig's rest geometry, where the rig's feet land is computed here from
the motion alone (`RigLegs.predict`), without evaluating the rig. `plant` then corrects the motion so that:
- during each foot contact (from the model, or inferred from its feet), the foot stays where it is planted, on the
  ground (as high as a key pose has it, if one is in the contact; wherever the model's foot is: a model may say its
  foot is down while it is 2 cm up): the ankle while the heel is down, the ball of the foot while only the toes are,
  which doesn't move when the heel lifts or comes down; it slides only to meet the rig's foot on the key poses,
  where the model's foot moves between them;
- the ankle, the ball of the foot and the toes' tip never go lower than at rest (unless the model's go lower than
  theirs);
- where a leg can't reach its foot as the hips go ahead of it (a foot held where a key pose put it while the model's
  slid forward), the heel lifts first, the foot turning around the ball of the foot, which stays where it is, as a
  foot pushing off does (up to HEEL_LIFT);
- where a leg still can't reach its foot, or the hips are higher above the ground than the leg reaches, the hips are
  lowered (height only, smoothly: the path on the ground is kept);
- during a contact the foot only turns around what is on the ground: its heading is held, it stays flat while the
  heel and the toes are down; while only one of them is, it pitches around it as the model's does (the heel
  lifting), never against the contact; it never rolls on its side. The toes lie flat while they are down;
- the legs are put there by a two-bone IK on the thigh and the shin, in the knee's plane; the foot keeps its
  orientation (poses are rotations from rest in world space: turning the thigh doesn't turn the foot);
- the fixed frames (key poses, the motion around a regenerated segment) never change: a contact through one is planted
  where the rig's foot is there, the corrections fade out next to them.
Only the thighs', shins', feet's and toes' rotations and the root's height change. Positions are in the model
armature's space (Blender conventions, Z up, its ground at z = 0), in meters, which is the character's ground frame.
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
# Where a leg can't reach its planted foot as the hips go ahead of it, the heel lifts before the hips go down: its sole
# up to this much from the ground (radians; from the foot's pitch at rest). A walk's foot pushing off is about as
# steep as its toes leave the ground
HEEL_LIFT = np.radians(55.0)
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
            tip = toes = None
            if leg.toes is not None and leg.toes.joint in rotations:
                toes = leg.toes.orientation(rotations[leg.toes.joint])
                if ball is not None and leg.tip is not None:
                    tip = ball + quat.rotate(toes, np.broadcast_to(leg.tip, hips.shape))
            result[leg.side] = {"hip": hip, "knee": knee, "ankle": ankle, "ball": ball, "tip": tip,
                                "thigh": thigh, "shin": shin, "foot": foot, "toes": toes}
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


def planted_points(rig_legs, rotations, hips_positions, contacts, lifted=None):
    """Where each foot is planted, frame by frame: {side: [None, or ("heel", ankle (3,)) while the heel is down, or
    ("toe", ball of the foot (3,)) while only the toes are]}, for the model poses given (corrected by plant: the
    rig's planted points). lifted: {side: (T bools)} the frames plant lifted the heel on (PlantResult.lifted): the
    ball of the foot is planted there."""
    points = rig_legs.predict(rotations, hips_positions)
    result = {}
    for leg in rig_legs.legs:
        heel, toe, down = cleaned(*contacts[leg.side])
        up = (lifted or {}).get(leg.side)
        where = points[leg.side]
        frames = []
        for i in range(len(down)):
            if not down[i]:
                frames.append(None)
            elif (heel[i] and (up is None or not up[i])) or where["ball"] is None:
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
    """thigh / shin rotations from rest {joint: (T, 4)} for the legs' joints (and the feet's and toes' joints, when a
    foot or its toes were turned), root height change (T) (model's size),
    and what was done: stances (contacts planted) per side, the hips lowered at most (m, rig's size), the ankles'
    largest correction (m), the IK's misses (m: a target out of reach even with the hips lowered), the frames whose
    heel was lifted for the leg to reach {side: (T bools)} and the most it was (radians)"""
    rotations: dict
    root_drop: np.ndarray
    stances: dict
    hips_drop: float
    largest: float
    missed: float
    lifted: dict = field(default_factory=dict)
    heel_lift: float = 0.0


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


def _stance_progress(leg, heel, toe, start, end, model_feet, scale):
    """One stance [start, end): (on_ball (n bools): the ball of the foot planted rather than the ankle (only the toes
    down), travel (n): how far the model's planted joint went on the ground since the stance began, scaled to the
    rig, plus SLIDE_STEP per frame)"""
    frames = np.arange(start, end)
    use_ball = leg.ball is not None and model_feet.get("toe") is not None
    on_ball = np.array([use_ball and not heel[f] and toe is not None and bool(toe[f]) for f in frames], dtype=bool)
    model = scale * np.asarray(model_feet["heel"], dtype=np.float64)[frames]
    if use_ball:
        model = np.where(on_ball[:, None], scale * np.asarray(model_feet["toe"], dtype=np.float64)[frames], model)
    steps = np.linalg.norm(np.diff(model[:, :2], axis=0), axis=-1)
    steps[on_ball[1:] != on_ball[:-1]] = 0.0   # another joint planted: not a slide
    return on_ball, np.concatenate(([0.0], np.cumsum(steps + SLIDE_STEP * scale)))


def _nearest(where, count):
    """Each of `count` frames' distance in frames to the nearest of the frames `where` (sorted, not empty), and that
    one's index in `where`"""
    index = np.arange(count)
    after = np.clip(np.searchsorted(where, index), 0, len(where) - 1)
    before = np.clip(after - 1, 0, len(where) - 1)
    pick = np.where(np.abs(index - where[before]) <= np.abs(index - where[after]), before, after)
    return np.abs(index - where[pick]).astype(np.float64), pick


def _interpolate_rotations(x, xp, rotations):
    """Rotations (n, 4) at x, slerped between `rotations` (m, 4) at xp (increasing), held beyond the ends"""
    rotations = quat.make_continuous(np.asarray(rotations, dtype=np.float64))
    index = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 1)
    after = np.clip(index + 1, 0, len(xp) - 1)
    span = xp[after] - xp[index]
    t = np.clip(np.where(span > 0.0, (x - xp[index]) / np.where(span > 0.0, span, 1.0), 0.0), 0.0, 1.0)
    return quat.slerp(rotations[index], rotations[after], t[:, None])


def _twist_angle(rotations, axes):
    """The angles (...) by which rotations (..., 4) turn around unit axes (..., 3): their twist around them (radians,
    in [-pi, pi])"""
    rotations = np.asarray(rotations, dtype=np.float64)
    sign = np.where(rotations[..., 0] < 0.0, -1.0, 1.0)
    along = np.sum(rotations[..., 1:] * axes, axis=-1) * sign
    return 2.0 * np.arctan2(along, rotations[..., 0] * sign)


def _stance_turns(leg, points, heel, toe, fixed, start, end, model_feet, scale, ramp):
    """The turns (n, 4), world, holding one stance's foot [start, end) on the ground, and its toes' ((n, 4), or None
    without toes read on the rig): applied before the rig's orientations as predicted (points: the leg's).
    The foot only turns around what is on the ground: not at all while the heel and the toes are down, around the
    ball of the foot (the heel lifting) while only the toes are, around the heel (the toes lifting) while only the
    heel is, as much as the model's foot pitches then, eased in over `ramp` frames from the flat contact next to it,
    and never against the contact. It doesn't roll on its side, and its heading doesn't change but between fixed
    frames (as the planted point slides: _stance_targets). The toes lie flat on the ground while they are down (they
    bend at the ball of the foot as the heel lifts), and turn with the foot while only the heel is. On the fixed
    frames the foot and the toes are as they are there. How that differs from the above is carried between them, but
    for a fixed frame with only the heel or the toes down: its pitch and its toes go to it next to it only (a key pose
    pushing off from its toes doesn't lift the heel of the whole contact). Without toes, the heel down holds the foot
    flat."""
    frames = np.arange(start, end)
    count = len(frames)
    on_ball, travel = _stance_progress(leg, heel, toe, start, end, model_feet, scale)
    has_toe = toe is not None and leg.ball is not None and model_feet.get("toe") is not None
    heel_down = np.array([bool(heel[f]) for f in frames])
    toe_down = np.array([bool(toe[f]) for f in frames]) if has_toe else heel_down
    only_heel = heel_down & ~toe_down
    flat = ~on_ball & ~only_heel
    rest = np.asarray(leg.foot.rig_rest, dtype=np.float64)
    # The foot's forward at rest: towards the ball of the foot (an SMPL foot bone points up), else along the bone
    forward_rest = quat.rotate(rest, np.asarray(leg.ball if leg.ball is not None else (0.0, 1.0, 0.0),
                                                dtype=np.float64))
    up = np.broadcast_to((0.0, 0.0, 1.0), (count, 3))
    # Each frame's turn from rest: a heading (around Z) after a tilt that keeps the rest heading
    turn = quat.multiply(points["foot"][frames], quat.conjugate(rest))
    forward = quat.rotate(turn, np.broadcast_to(forward_rest, (count, 3)))
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0])) - np.arctan2(forward_rest[1], forward_rest[0])
    tilt = quat.multiply(axis_angle(up, -heading), turn)
    # Of the model's tilt, only its pitch around the foot's crosswise axis (toes up > 0), where only the heel or the
    # toes are down and not against them; never its roll
    lateral = np.broadcast_to(_unit(np.cross(forward_rest * (1.0, 1.0, 0.0), (0.0, 0.0, 1.0))), (count, 3))
    pitch = _twist_angle(tilt, lateral)
    allowed = np.where(on_ball, np.minimum(pitch, 0.0), np.where(only_heel, np.maximum(pitch, 0.0), 0.0))
    flat_share = np.where(flat, 1.0, _smooth_weight(1.0 - _distance_to(flat) / (ramp + 1.0)))
    wanted = axis_angle(lateral, allowed * (1.0 - flat_share))
    # As the fixed frames are: the heading theirs, the tilt's difference to the wanted one carried between them; the
    # pitch of a fixed frame with only the heel or the toes down eased in next to it only (the contacts decide it)
    anchors = np.flatnonzero(np.asarray(fixed, dtype=bool)[frames])
    if len(anchors):
        held = np.interp(travel, travel[anchors], heading[anchors])
        residual = quat.multiply(tilt[anchors], quat.conjugate(wanted[anchors]))
        eased = np.where(flat[anchors], 0.0, _twist_angle(residual, lateral[anchors]))
        carried = quat.multiply(residual, quat.conjugate(axis_angle(lateral[anchors], eased)))
        distance, nearest = _nearest(anchors, count)
        near = _smooth_weight(1.0 - distance / (ramp + 1.0))
        wanted = quat.multiply(quat.multiply(_interpolate_rotations(travel, travel[anchors], carried),
                                             axis_angle(lateral, eased[nearest] * near)), wanted)
    else:
        held = np.full(count, float(np.mean(heading)))
    heading_turn = axis_angle(up, held)
    foot_turns = quat.multiply(quat.multiply(heading_turn, wanted), quat.conjugate(turn))
    toes = points.get("toes")
    if toes is None or leg.toes is None:
        return foot_turns, None
    # The toes flat (at rest, the foot's heading), as the fixed frames have them (next to them only where only the
    # heel or the toes are down on them: toes bent into the ground there would raise the whole contact off it); the
    # foot's turn while they are up
    toe_turn = quat.multiply(toes[frames], quat.conjugate(np.asarray(leg.toes.rig_rest, dtype=np.float64)))
    identity = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
    toe_wanted = identity
    if len(anchors):
        toe_tilt = quat.multiply(axis_angle(up[anchors], -held[anchors]), toe_turn[anchors])
        toe_wanted = _interpolate_rotations(travel, travel[anchors],
                                            np.where(flat[anchors][:, None], toe_tilt, identity[anchors]))
        toe_wanted = quat.slerp(toe_wanted, toe_tilt[nearest], (near * ~flat[anchors][nearest])[:, None])
    flat_toes = quat.multiply(quat.multiply(heading_turn, toe_wanted), quat.conjugate(toe_turn))
    toes_share = np.where(toe_down, 1.0, _smooth_weight(1.0 - _distance_to(toe_down) / (ramp + 1.0)))
    return foot_turns, quat.slerp(foot_turns, flat_toes, toes_share[:, None])


def _stance_targets(leg, points, heel, toe, fixed, start, end, model_feet, scale, ramp, floor=None):
    """The ankle's target on each frame of one stance [start, end), (n, 3). points: the leg's predicted points. heel /
    toe: contacts (T bools). fixed: frames that must not change (T bools). model_feet: {"heel", "toe": (T, 3) the
    model joints' positions or None, "heel_rest", "toe_rest": their rest heights}. ramp: frames over which the
    height goes to a fixed frame's. floor: the lowest heights the ankle may have (T, _floor), or None.
    The planted point doesn't move: the ankle while the heel is down, the ball of the foot while only the toes are.
    Where it changes, the foot turns around the ball of the foot, which stays where it is; the height above its rest
    carries over. It moves only to meet the rig's point on the fixed frames (key poses, the motion around a
    regenerated segment): between two of them, as the model's planted joint travels (a shuffle towards a key pose),
    nowhere else; at the height their foot's lowest point has above the ground, going to theirs next to them (a key
    pose on tiptoe has its ball of the foot up: the foot lies on the ground before). Without a fixed frame, it is
    where the rig's point is on average, on the ground (at its rest height, wherever the model's joint is: a model
    may say its foot is down while it is 2 cm up), and no lower than the floor lets it be on any frame of the stance
    (the floor raising it on some frames only would move it)."""
    frames = np.arange(start, end)
    count = len(frames)
    # The point planted: the ankle while the heel is down, else the ball of the foot
    on_ball, travel = _stance_progress(leg, heel, toe, start, end, model_feet, scale)
    ankle = points["ankle"][frames]
    if leg.ball is not None and model_feet.get("toe") is not None:
        offset = quat.rotate(points["foot"][frames], np.broadcast_to(leg.ball, (count, 3)))
        predicted = np.where(on_ball[:, None], points["ball"][frames], ankle)
        rest = np.where(on_ball, leg.ball_rest[2], leg.ankle_rest[2])
    else:
        offset = np.zeros((count, 3))
        predicted = ankle
        rest = np.full(count, float(leg.ankle_rest[2]))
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
        place = np.stack([np.interp(travel, travel[anchors], place[anchors, axis]) for axis in range(2)], axis=-1)
        clearance = ankle[anchors, 2] - _floor(leg, points, model_feet, scale, lifted=False)[frames][anchors]
        distance, nearest = _nearest(anchors, count)
        near = _smooth_weight(1.0 - distance / (ramp + 1.0))
        height = np.interp(travel, travel[anchors], clearance) + near * (height[anchors] - clearance)[nearest]
    else:
        place = np.broadcast_to(place.mean(axis=0), (count, 2))
        lowest = 0.0
        if floor is not None:
            lowest = max(lowest, float(np.max(floor[frames] - rest + offset[:, 2] * on_ball)))
        height = np.full(count, lowest)
    planted = np.concatenate((place + chain, (rest + height)[:, None]), axis=-1)
    # The ankle's target on each frame
    return planted - offset * on_ball[:, None]


def _floor(leg, points, model_feet, scale, lifted=True):
    """The lowest heights (T) the ankle may have: the ankle, the ball of the foot and the toe tip not lower than at
    rest, unless the model's joints go lower than theirs (scaled; not `lifted`: where the foot's lowest point is on
    the ground)"""
    lift = 1.0 if lifted else 0.0
    floor = leg.ankle_rest[2] + np.minimum(0.0, _heights(model_feet, "heel") * scale * lift)
    if leg.ball is not None:
        toe_lift = np.minimum(0.0, _heights(model_feet, "toe") * scale * lift)
        floor = np.maximum(floor, leg.ball_rest[2] + toe_lift - (points["ball"][:, 2] - points["ankle"][:, 2]))
        if points.get("tip") is not None:
            floor = np.maximum(floor, leg.tip_rest[2] + toe_lift - (points["tip"][:, 2] - points["ankle"][:, 2]))
    return floor


def _reach(points, length, fixed, fixed_fade):
    """How far each frame's leg may reach (T): no straighter than STRAIGHTEST, or than the model's leg if it is
    straighter, nor than REACH. Next to a fixed frame, as straight as the rig's leg is there, going to it (a key pose
    pushing off from the toes, its leg straight: its hips can't go down next to it)"""
    extension = np.linalg.norm(points["ankle"] - points["hip"], axis=-1) / length
    allowed = np.maximum(extension, STRAIGHTEST)
    where = np.flatnonzero(fixed)
    if len(where):
        index = np.arange(len(extension))
        nearest = where[np.argmin(np.abs(index[:, None] - where[None, :]), axis=1)]
        allowed = np.maximum(allowed, extension[nearest] * (1.0 - fixed_fade) + allowed * fixed_fade)
    return np.minimum(allowed, REACH) * length


def _heel_lift(leg, points, heel, toe, fixed, start, end, model_feet, targets, reach):
    """The heel lifted where one stance's leg [start, end) can't reach its foot as the hips go ahead of it (a foot
    held where a key pose put it while the model's slid forward): (turns (n, 4), world, turning the foot around the
    ball of the foot, which stays where it is, as a foot pushing off does; the ankle's targets (n, 3) with them; the
    frames lifted (n bools); the heel's lift from the foot's pitch at rest there (n, radians; 0 elsewhere)). targets:
    the ankle's targets (n, 3), the foot turned as points has it (the leg's). reach: how far each frame's leg may
    reach (T). Not on the fixed frames, nor while only the heel is down. As much as the leg needs to reach the ankle,
    the hips no higher above it than the leg reaches (higher, they go down: a foot put on the ground under a model's
    floating one doesn't stand on its toes), up to HEEL_LIFT from the foot's pitch at rest, eased in as the hips go
    from above the middle of the foot to above the ball of the foot (a foot under the hips or in front of them keeps
    its heel down)."""
    frames = np.arange(start, end)
    count = len(frames)
    turns = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
    none = np.zeros(count, dtype=bool)
    if leg.ball is None:
        return turns, targets, none, np.zeros(count)
    heel_down = np.asarray(heel, dtype=bool)[frames]
    has_toe = toe is not None and model_feet.get("toe") is not None
    toe_down = np.asarray(toe, dtype=bool)[frames] if has_toe else heel_down
    # The ball of the foot from the ankle, and the foot's heading on the ground
    ball = quat.rotate(points["foot"][frames], np.broadcast_to(leg.ball, (count, 3)))
    along = np.linalg.norm(ball[:, :2], axis=-1)
    forward = ball[:, :2] / np.where(along > 1e-9, along, 1.0)[:, None]
    length = reach[frames]
    hip = np.array(points["hip"][frames], dtype=np.float64)
    hip[:, 2] -= np.maximum(hip[:, 2] - targets[:, 2] - length, 0.0)
    ahead = np.sum((hip[:, :2] - targets[:, :2]) * forward, axis=-1)
    todo = ((np.linalg.norm(hip - targets, axis=-1) > length + 1e-9) & (ahead > 0.0) & (along > 1e-6)
            & ~(heel_down & ~toe_down) & ~np.asarray(fixed, dtype=bool)[frames])
    if not todo.any():
        return turns, targets, none, np.zeros(count)
    # The ankle turns around the ball of the foot, about the foot's crosswise axis on the ground: by -angle, the heel
    # goes up. The smallest angle taking it within `length` of the hip, in closed form: u the ankle and w the hip
    # from the ball of the foot, w . turned(u) = p cos(angle) + q sin(angle) + c must reach m
    planted = targets + ball
    axis = np.concatenate((forward[:, 1:2], -forward[:, :1], np.zeros((count, 1))), axis=-1)
    u = targets - planted
    w = hip - planted
    c = np.sum(axis * u, axis=-1) * np.sum(axis * w, axis=-1)
    p = np.sum(w * u, axis=-1) - c
    q = -np.sum(w * np.cross(axis, u), axis=-1)
    m = 0.5 * (np.sum(w * w, axis=-1) + np.sum(u * u, axis=-1) - length * length)
    rho = np.hypot(p, q)
    # (Out of reach at any angle: the angle getting closest)
    needed = np.arctan2(q, p) - np.arccos(np.clip((m - c) / np.where(rho > 1e-12, rho, 1.0), -1.0, 1.0))
    # How much the heel is lifted already: the ball of the foot lower under the ankle than at rest
    rest = np.asarray(leg.ball_rest, dtype=np.float64) - np.asarray(leg.ankle_rest, dtype=np.float64)
    lifted = np.arctan2(rest[2], np.linalg.norm(rest[:2])) - np.arctan2(ball[:, 2], along)
    room = np.maximum(HEEL_LIFT - lifted, 0.0) * _smooth_weight(2.0 * ahead / np.where(along > 1e-6, along, 1.0)
                                                                - 1.0)
    angles = np.where(todo, np.clip(needed, 0.0, room), 0.0)
    turns = axis_angle(axis, -angles)
    up = angles > 0.0
    return (turns, np.where(up[:, None], planted + quat.rotate(turns, u), targets), up,
            np.where(up, lifted + angles, 0.0))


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

    # The feet held on the ground during the contacts (their toes flat), then the legs put under them
    rotations = dict(rotations)
    turned = set()
    identity = np.array((1.0, 0.0, 0.0, 0.0))
    for leg in rig_legs.legs:
        heel, toe, down = cleaned(*contacts[leg.side])
        turns = np.tile(identity, (count, 1))
        toe_turns = np.tile(identity, (count, 1))
        for start, end in _runs(down):
            foot_turns, stance_toes = _stance_turns(leg, points[leg.side], heel, toe, fixed, start, end,
                                                    model_feet[leg.side], scale, ramp)
            turns[start:end] = foot_turns
            toe_turns[start:end] = foot_turns if stance_toes is None else stance_toes
            # Faded out around the stance, from its ends' turns
            for edge, direction in ((start, -1), (end - 1, 1)):
                for k in range(1, int(np.ceil(ramp)) + 1):
                    frame = edge + direction * k
                    if not 0 <= frame < count or down[frame]:
                        break
                    w = _smooth_weight(1.0 - k / (ramp + 1.0)) * fixed_fade[frame]
                    turns[frame] = quat.multiply(quat.slerp(identity, turns[edge], w), turns[frame])
                    toe_turns[frame] = quat.multiply(quat.slerp(identity, toe_turns[edge], w), toe_turns[frame])
        turns[fixed] = toe_turns[fixed] = identity
        toe_joint = leg.toes.joint if leg.toes is not None else leg.toe
        for joint, joint_turns in ((leg.foot.joint, turns), (toe_joint, toe_turns)):
            if (joint is None or joint not in rotations or joint in turned
                    or np.max(1.0 - np.abs(joint_turns[:, 0]), initial=0.0) < 1e-12):
                continue
            rotations[joint] = quat.multiply(joint_turns, np.asarray(rotations[joint], dtype=np.float64))
            turned.add(joint)
    if turned:
        points = rig_legs.predict(rotations, hips_positions)
    # How far each leg may reach, the hips where the model has them
    reaches = {leg.side: _reach(points[leg.side], np.linalg.norm(leg.knee) + np.linalg.norm(leg.ankle), fixed,
                                fixed_fade) for leg in rig_legs.legs}

    # The ankles' targets: the feet held during the contacts, their heels lifting where the legs can't reach as the
    # hips go ahead of them
    corrections = {}
    stances = {}
    lifted = {}
    heel_lift = 0.0
    lifts = False
    for leg in rig_legs.legs:
        heel, toe, down = cleaned(*contacts[leg.side])
        leg_points = points[leg.side]
        ankle = leg_points["ankle"]
        floor = _floor(leg, leg_points, model_feet[leg.side], scale)
        correction = np.zeros((count, 3))
        lift = np.tile(identity, (count, 1))
        up = np.zeros(count, dtype=bool)
        pitch = np.zeros(count)
        runs = _runs(down)
        stances[leg.side] = len(runs)
        for start, end in runs:
            ankle_target = _stance_targets(leg, leg_points, heel, toe, fixed, start, end, model_feet[leg.side],
                                           scale, ramp, floor)
            lift[start:end], ankle_target, up[start:end], pitch[start:end] = _heel_lift(
                leg, leg_points, heel, toe, fixed, start, end, model_feet[leg.side], ankle_target, reaches[leg.side])
            correction[start:end] = ankle_target - ankle[start:end]
            # Faded out around the stance, from its ends' corrections and lifts
            for edge, direction in ((start, -1), (end - 1, 1)):
                for k in range(1, int(np.ceil(ramp)) + 1):
                    frame = edge + direction * k
                    if not 0 <= frame < count or down[frame]:
                        break
                    w = _smooth_weight(1.0 - k / (ramp + 1.0)) * fixed_fade[frame]
                    correction[frame] += w * correction[edge]
                    lift[frame] = quat.multiply(quat.slerp(identity, lift[edge], w), lift[frame])
        lift[fixed] = identity
        corrections[leg.side] = correction
        lifted[leg.side] = up
        heel_lift = max(heel_lift, float(np.max(pitch, initial=0.0)))
        # The foot turned around the ball of the foot; the toes keep their orientation (flat on the ground)
        if np.max(1.0 - np.abs(lift[:, 0]), initial=0.0) >= 1e-12:
            rotations[leg.foot.joint] = quat.multiply(lift, np.asarray(rotations[leg.foot.joint], dtype=np.float64))
            turned.add(leg.foot.joint)
            lifts = True
    if lifts:
        points = rig_legs.predict(rotations, hips_positions)

    targets = {}
    floors = {}
    moved = {}
    for leg in rig_legs.legs:
        ankle = points[leg.side]["ankle"]
        floor = floors[leg.side] = _floor(leg, points[leg.side], model_feet[leg.side], scale)
        correction = corrections[leg.side]
        target = ankle + correction
        target[fixed] = ankle[fixed]
        # Never through the ground
        low = (target[:, 2] < floor) & ~fixed
        target[low, 2] = floor[low]
        targets[leg.side] = target
        moved[leg.side] = ((np.linalg.norm(correction, axis=-1) > 1e-9) | low) & ~fixed

    # The hips lowered where a leg can't reach its target, smoothly; never on a fixed frame
    needed = np.zeros(count)
    for leg in rig_legs.legs:
        hip = points[leg.side]["hip"]
        reach = reaches[leg.side]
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
    for joint in turned:
        result[joint] = quat.make_continuous(rotations[joint])
    return PlantResult(result, lowered / scale, stances, float(np.max(lowered, initial=0.0)), largest, missed,
                       lifted, heel_lift)
