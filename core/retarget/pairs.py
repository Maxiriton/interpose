"""Bone pairs: which source bone is copied onto which target bone, and how. No bpy."""
from __future__ import annotations

import math
from dataclasses import dataclass

OFFSET_MODES = ("ROLL", "REST_OFFSET")
IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)
# A bone whose Y axis is within this angle of its limb (its head to the next joint's) lies along it: a ROLL pair turns
# it by its own axis. Further off (an SMPL skeleton's bones all point up, whatever their limb), by its limb's. The
# rigs whose bones follow their limbs are at most 6.3 degrees off (a hand's to its middle knuckle), SMPL's at least 67.
ALONG_LIMB = math.radians(30.0)


@dataclass(frozen=True)
class BonePair:
    """One source bone copied onto one target bone.

    offset_mode: how the rest pose difference is compensated.
        ROLL copies the direction of the source bone and only corrects the twist around the target's Y axis
        (right for limbs; the roll: rest_roll). REST_OFFSET applies the full rotation difference between the two
        rest poses.
    use_translation: the target also copies the source's movement (root motion), scaled.
    correction: extra rotation (w, x, y, z) applied in the target bone's local space, or None.
    limb: ((source from, source to), (target from, target to)): on each skeleton, the bones whose rest heads give the
        limb's direction (the bone's own and the next joint's; for a bone ending its chain, its parent's and its own),
        the target's side on the bones read (the pivot when there is one). A ROLL pair whose bone doesn't lie along
        its limb (ALONG_LIMB) copies the limb's direction rather than the bone's axis (limb_swing, roll_rotation).
        None: the bones' axes.
    pivot: the target-side bone that matches the source bone, when it isn't the target itself (a rig is read
        from one bone and written to another control: Rigify's ORG-spine and torso). For a translated pair, the
        source's movement is applied to the pivot, and the target keeps its offset to the pivot, turned with the
        source. For a ROLL pair, the pivot takes the source's direction and the target follows with their rest
        offset (Auto-Rig Pro's FK foot control is turned 30 degrees from its foot). Empty: the target itself.
    palm: for a hand's ROLL pair, ((source index, source pinky), (target index, target pinky)): the knuckle bones whose
        heads, with the hand's, give the palm's normal on each side (the target's side read on the pivot when there
        is one). The roll is then measured on the palms, so the target's palm faces like the source's whatever the
        rest poses (an A-pose, a hand turned at rest), and the reverse pair's roll is its opposite. None: measured
        on the bones themselves (rest_roll), so the hand keeps its rest twist against the source's.
    """
    source: str
    target: str
    offset_mode: str = "ROLL"
    use_translation: bool = False
    correction: tuple[float, float, float, float] | None = None
    pivot: str = ""
    palm: tuple[tuple[str, str], tuple[str, str]] | None = None
    limb: tuple[tuple[str, str], tuple[str, str]] | None = None

    def __post_init__(self):
        if self.offset_mode not in OFFSET_MODES:
            raise ValueError(f"Unknown offset mode '{self.offset_mode}' (expected one of {', '.join(OFFSET_MODES)}).")
        if self.correction is not None and len(self.correction) != 4:
            raise ValueError(f"The correction of '{self.target}' must be a quaternion (4 values).")


def rest_roll(source_rest, target_rest):
    """The roll of a ROLL pair (radians, about the bones' Y axis), from the two bones' rest orientations (w, x, y, z)
    in the same space. The target takes the source's orientation turned by the roll about Y: with the source at rest,
    that is the target's rest orientation swung by the shortest rotation giving it the source's direction. The roll
    is the twist about Y of source_rest^-1 target_rest (its swing-twist decomposition): the reverse pair's roll is
    its opposite, so a pose taken to the other skeleton and back comes back as it went whatever the two rest
    directions (an A-pose against a T-pose), and where the bones' X axes point doesn't change the result. Opposite
    directions have no shortest swing: the half turn is taken about X (the roll measured on the X axes)."""
    ws, xs, ys, zs = source_rest
    wt, xt, yt, zt = target_rest
    # source_rest^-1 target_rest
    w = ws * wt + xs * xt + ys * yt + zs * zt
    x = ws * xt - xs * wt - ys * zt + zs * yt
    y = ws * yt + xs * zt - ys * wt - zs * xt
    z = ws * zt - xs * yt + ys * xt - zs * wt
    if math.hypot(w, y) < 1e-6:
        roll = 2.0 * math.atan2(z, x)
    else:
        roll = 2.0 * math.atan2(y, w)
    return math.atan2(math.sin(roll), math.cos(roll))


def _multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _inverse(q):
    return (q[0], -q[1], -q[2], -q[3])


def _rotate(q, v):
    return _multiply(_multiply(q, (0.0, *v)), _inverse(q))[1:]


def _about_y(angle):
    return (math.cos(0.5 * angle), 0.0, math.sin(0.5 * angle), 0.0)


def limb_swing(rest, direction):
    """The rotation (w, x, y, z), in a bone's rest frame, swinging its Y axis onto its limb: its limb frame is
    rest @ swing. rest: the bone's rest orientation; direction: its limb's (x, y, z), from its head to the next
    joint's, in the same space. The identity when the bone lies along its limb (within ALONG_LIMB) or the direction is
    null. The shortest swing; opposite directions take the half turn about X (where the limb frame's X axis points
    about Y doesn't matter: roll_rotation cancels it)."""
    x, y, z = _rotate(_inverse(rest), direction)
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-9:
        return IDENTITY_QUATERNION
    x, y, z = x / length, y / length, z / length
    if math.acos(max(-1.0, min(1.0, y))) <= ALONG_LIMB:
        return IDENTITY_QUATERNION
    # From (0, 1, 0) to (x, y, z): axis (0, 1, 0) x (x, y, z) = (z, 0, -x), half-angle quaternion
    w = 1.0 + y
    if w < 1e-9:
        return (0.0, 1.0, 0.0, 0.0)
    norm = math.sqrt(w * w + z * z + x * x)
    return (w / norm, z / norm, 0.0, -x / norm)


def roll_rotation(source_rest, target_rest, source_swing=IDENTITY_QUATERNION, target_swing=IDENTITY_QUATERNION,
                  roll=None):
    """The rotation (w, x, y, z) a ROLL pair applies in the target's frame, after giving it the source's orientation:
    source_swing @ (roll about Y) @ target_swing^-1. Between the limb frames (rest @ swing, limb_swing), the target
    takes the source's limb direction, turned about it by the roll: rest_roll of the limb frames unless `roll` is
    given (a palm's, measured in the limb frames). Without swings, the roll about Y alone. The reverse pair's
    rotation is this one's inverse."""
    if roll is None:
        roll = rest_roll(_multiply(source_rest, source_swing), _multiply(target_rest, target_swing))
    return _multiply(_multiply(source_swing, _about_y(roll)), _inverse(target_swing))


def in_limb_frame(swing, vector):
    """A vector (x, y, z) of a bone's rest frame, in its limb frame (limb_swing)"""
    return _rotate(_inverse(swing), vector)


def palm_roll(source_normal, target_normal):
    """The roll (radians, about the bones' Y axis) turning the target's palm to face like the source's: the palms'
    normals (x, y, z) in their hand bones' rest frames. Turned by it, the target's normal has the source's direction
    around Y. None when a normal lies along its bone."""
    angles = []
    for x, y, z in (source_normal, target_normal):
        across = math.hypot(x, z)
        if across < 1e-9 or across < 0.2 * math.sqrt(x * x + y * y + z * z):
            return None
        # A turn of t about Y takes (x, 0, z) to the angle atan2(-z, x) + t
        angles.append(math.atan2(-z, x))
    roll = angles[0] - angles[1]
    return math.atan2(math.sin(roll), math.cos(roll))


def target_map(pairs):
    """Return {target bone name: BonePair} for the pairs that have both a source and a target.
    Raises ValueError if several pairs write to the same target bone."""
    mapping = {}
    duplicates = set()
    for pair in pairs:
        if not pair.source or not pair.target:
            continue
        if pair.target in mapping:
            duplicates.add(pair.target)
        mapping[pair.target] = pair

    if duplicates:
        raise ValueError(
            "Several source bones point to the same target bone: " + ", ".join(sorted(duplicates))
        )
    return mapping
