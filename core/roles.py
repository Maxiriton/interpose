"""Humanoid roles. No bpy.

The user maps their rig once, to roles (hips, upper arm, shin...). Each motion model backend maps the roles
to its own joints. Composing both gives direct bone pairs (see core.profile.compose).

Side roles end with ".L" or ".R", like Blender's bone names. The fingers are roles too (the Hand group), all of them
optional: a model generating the fingers writes them, otherwise the add-on in-betweens them itself (fingers.py).
"""
from __future__ import annotations

from dataclasses import dataclass

# Groups, used for the default offset mode and to sort roles in the UI
SPINE = "SPINE"
ARM = "ARM"
LEG = "LEG"
HAND = "HAND"

# The fingers, thumb first. The thumb has three bones (the first one stands for its metacarpal, as in most rigs and in
# SOMA); the other fingers four: the metacarpal (0, inside the palm) and three phalanges (1 to 3)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_BONES = {"thumb": (1, 2, 3), "index": (0, 1, 2, 3), "middle": (0, 1, 2, 3), "ring": (0, 1, 2, 3),
                "pinky": (0, 1, 2, 3)}
SIDES = ("L", "R")
# The knuckles whose heads, with the hand's, give the palm's normal (the index's and the little finger's first phalanges)
PALM_KNUCKLES = ("index_1", "pinky_1")


@dataclass(frozen=True)
class Role:
    id: str
    label: str
    group: str
    # Limbs copy the direction of the bone (ROLL). The spine and the feet copy the rotation from rest (REST_OFFSET):
    # both rigs stand upright at rest, and those bones are laid out differently from rig to rig.
    default_offset_mode: str
    # Bones that carry the root motion
    default_use_translation: bool = False
    # A rig must map it for the motion to make sense: the rig check refuses to generate without it. The spine
    # roles are optional one by one, but at least one of them is needed (SPINE_BODY).
    required: bool = False


def _side_roles(base_id, label, group, required=False, offset_mode="ROLL"):
    return [Role(f"{base_id}.{side}", f"{label} ({side})", group, offset_mode, required=required)
            for side in SIDES]


def finger_role_id(finger, bone, side):
    """'index_1.L': the role of a finger's bone (0: its metacarpal, 1 to 3: its phalanges)"""
    return f"{finger}_{bone}.{side}"


def _finger_label(finger, bone):
    return f"{finger.capitalize()} {'Metacarpal' if bone == 0 else bone}"


def _finger_roles():
    # Fingers copy the direction, like the limbs
    return [Role(finger_role_id(finger, bone, side), f"{_finger_label(finger, bone)} ({side})", HAND, "ROLL")
            for side in SIDES for finger in FINGERS for bone in FINGER_BONES[finger]]


ROLES = (
    [
        Role("hips", "Hips", SPINE, "REST_OFFSET", default_use_translation=True, required=True),
        Role("spine", "Spine", SPINE, "REST_OFFSET"),
        Role("chest", "Chest", SPINE, "REST_OFFSET"),
        Role("upper_chest", "Upper Chest", SPINE, "REST_OFFSET"),
        Role("neck", "Neck", SPINE, "REST_OFFSET"),
        Role("upper_neck", "Upper Neck", SPINE, "REST_OFFSET"),
        Role("head", "Head", SPINE, "REST_OFFSET", required=True),
    ]
    + _side_roles("shoulder", "Shoulder", ARM)
    + _side_roles("upper_arm", "Upper Arm", ARM, required=True)
    + _side_roles("forearm", "Forearm", ARM, required=True)
    + _side_roles("hand", "Hand", ARM, required=True)
    + _side_roles("thigh", "Thigh", LEG, required=True)
    + _side_roles("shin", "Shin", LEG, required=True)
    # Feet copy the rotation from rest, like the spine: both rigs stand with their feet flat at rest, but a foot bone
    # goes from the ankle to the ball on one rig, to the toes or straight forward on another (Phase 6: copying the
    # direction put Auto-Rig Pro's and CloudRig's characters on tiptoe)
    + _side_roles("foot", "Foot", LEG, required=True, offset_mode="REST_OFFSET")
    + _side_roles("toes", "Toes", LEG, offset_mode="REST_OFFSET")
    + _finger_roles()
)

ROLES_BY_ID = {role.id: role for role in ROLES}
# The body's roles, and the fingers' (the Hand group)
BODY_ROLES = tuple(role for role in ROLES if role.group != HAND)
FINGER_ROLES = tuple(role for role in ROLES if role.group == HAND)

# Between the hips and the neck: a rig maps at least one of them
SPINE_BODY = ("spine", "chest", "upper_chest")


def missing_required(role_ids):
    """The required roles missing from `role_ids` (role ids), in the order of ROLES. The spine counts as one
    entry, "spine", when none of SPINE_BODY is there."""
    present = set(role_ids)
    missing = [role.id for role in ROLES if role.required and role.id not in present]
    if not present.intersection(SPINE_BODY):
        missing.insert(1 if "hips" in missing else 0, "spine")
    return missing


def _limb_chains():
    """The limbs' chains of base role ids, root first: the arm's ends at the middle finger's knuckle (the hand's
    direction), the fingers' are their own"""
    return ([("shoulder", "upper_arm", "forearm", "hand", "middle_1"), ("thigh", "shin", "foot", "toes")]
            + [tuple(f"{finger}_{bone}" for bone in FINGER_BONES[finger]) for finger in FINGERS])


# Along the limbs (BonePair.limb): {base role id: the next joint's}, whose head ends the role's limb (the forearm's
# for the upper arm, the middle finger's knuckle for the hand), and, for a role ending its chain, {base role id: the
# joint before}, where the limb goes on straight from it at rest: the forearm after the upper arm, the shin after the
# thigh, the hand after the forearm (a skeleton without fingers), a finger's bones. Not the shoulder's upper arm, the
# foot or the toes: they bend from the bone before (the toes 32 degrees from the foot on the Rigify test rig).
LIMB_NEXT = {chain[i]: chain[i + 1] for chain in _limb_chains() for i in range(len(chain) - 1)}
LIMB_PREVIOUS = {"forearm": "upper_arm", "hand": "forearm", "shin": "thigh"}
LIMB_PREVIOUS.update({chain[i + 1]: chain[i] for chain in _limb_chains()[2:] for i in range(len(chain) - 1)})


def limb_neighbours(role_id):
    """(the role before, the role after) a role along its limb: ('upper_arm.L', 'hand.L') for 'forearm.L'; None
    where there is none (LIMB_PREVIOUS: the toes' before, a finger's end after)"""
    base, dot, side = role_id.partition(".")
    previous, following = LIMB_PREVIOUS.get(base), LIMB_NEXT.get(base)
    return (f"{previous}{dot}{side}" if previous else None, f"{following}{dot}{side}" if following else None)


def is_finger_role(role_id):
    """Whether a role id is a finger's (the Hand group)"""
    role = ROLES_BY_ID.get(role_id)
    return role is not None and role.group == HAND


def finger_roles(side):
    """The finger roles of one side ("L" or "R"), thumb first, each finger from its base"""
    return [role for role in FINGER_ROLES if role.id.endswith(f".{side}")]


def get_role(role_id):
    """Return the Role with this id. Raises KeyError with an explicit message if it doesn't exist."""
    role = ROLES_BY_ID.get(role_id)
    if role is None:
        raise KeyError(f"Unknown humanoid role '{role_id}'.")
    return role
