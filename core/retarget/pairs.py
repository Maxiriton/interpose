"""Bone pairs: which source bone is copied onto which target bone, and how. No bpy."""
from __future__ import annotations

import math
from dataclasses import dataclass

OFFSET_MODES = ("ROLL", "REST_OFFSET")
IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BonePair:
    """One source bone copied onto one target bone.

    offset_mode: how the rest pose difference is compensated.
        ROLL copies the direction of the source bone and only corrects the twist around the target's Y axis
        (right for limbs). REST_OFFSET applies the full rotation difference between the two rest poses.
    use_translation: the target also copies the source's movement (root motion), scaled.
    correction: extra rotation (w, x, y, z) applied in the target bone's local space, or None.
    pivot: the target-side bone that matches the source bone, when it isn't the target itself (a rig is read
        from one bone and written to another control: Rigify's ORG-spine and torso). For a translated pair, the
        source's movement is applied to the pivot, and the target keeps its offset to the pivot, turned with the
        source. For a ROLL pair, the pivot takes the source's direction and the target follows with their rest
        offset (Auto-Rig Pro's FK foot control is turned 30 degrees from its foot). Empty: the target itself.
    palm: for a hand's ROLL pair, ((source index, source pinky), (target index, target pinky)): the knuckle bones whose
        heads, with the hand's, give the palm's normal on each side (the target's side read on the pivot when there
        is one). The roll is then measured on the palms, so the target's palm faces like the source's whatever the
        rest poses (an A-pose, a hand turned at rest), and the reverse pair's roll is its opposite. None: measured
        on the bones' X axes, which only holds when the two rest directions are the same.
    """
    source: str
    target: str
    offset_mode: str = "ROLL"
    use_translation: bool = False
    correction: tuple[float, float, float, float] | None = None
    pivot: str = ""
    palm: tuple[tuple[str, str], tuple[str, str]] | None = None

    def __post_init__(self):
        if self.offset_mode not in OFFSET_MODES:
            raise ValueError(f"Unknown offset mode '{self.offset_mode}' (expected one of {', '.join(OFFSET_MODES)}).")
        if self.correction is not None and len(self.correction) != 4:
            raise ValueError(f"The correction of '{self.target}' must be a quaternion (4 values).")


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
