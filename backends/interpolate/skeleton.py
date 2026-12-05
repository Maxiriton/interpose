"""The interpolation backend's skeleton: one joint per humanoid role, the fingers' included (moved only when it
generates them, like SOMA's in Kimodo's and ARDY's output), named after the role, in a T-pose.
Blender conventions: Z-up, meters, the character faces -Y, its left side is +X. No bpy."""
from core.skeleton import Joint, Skeleton

# name, parent, head, tail (left side and spine; the right side mirrors the left on X)
_BODY = [
    ("hips", None, (0.0, 0.0, 1.0), (0.0, 0.0, 1.1)),
    ("spine", "hips", (0.0, 0.0, 1.1), (0.0, 0.0, 1.25)),
    ("chest", "spine", (0.0, 0.0, 1.25), (0.0, 0.0, 1.38)),
    ("upper_chest", "chest", (0.0, 0.0, 1.38), (0.0, 0.0, 1.48)),
    ("neck", "upper_chest", (0.0, 0.0, 1.48), (0.0, 0.0, 1.55)),
    ("upper_neck", "neck", (0.0, 0.0, 1.55), (0.0, 0.0, 1.6)),
    ("head", "upper_neck", (0.0, 0.0, 1.6), (0.0, 0.0, 1.8)),
    ("shoulder.L", "upper_chest", (0.02, 0.0, 1.45), (0.17, 0.0, 1.45)),
    ("upper_arm.L", "shoulder.L", (0.17, 0.0, 1.45), (0.45, 0.0, 1.45)),
    ("forearm.L", "upper_arm.L", (0.45, 0.0, 1.45), (0.72, 0.0, 1.45)),
    ("hand.L", "forearm.L", (0.72, 0.0, 1.45), (0.9, 0.0, 1.45)),
    ("thigh.L", "hips", (0.1, 0.0, 1.0), (0.1, 0.0, 0.55)),
    ("shin.L", "thigh.L", (0.1, 0.0, 0.55), (0.1, 0.0, 0.1)),
    ("foot.L", "shin.L", (0.1, 0.0, 0.1), (0.1, -0.15, 0.02)),
    ("toes.L", "foot.L", (0.1, -0.15, 0.02), (0.1, -0.22, 0.02)),
]

# The left hand's fingers, palm down: (finger, first bone, its joints' heads then the tip), the thumb forward (-Y)
_FINGERS = [
    ("thumb", 1, [(0.735, -0.02, 1.44), (0.765, -0.045, 1.43), (0.79, -0.06, 1.425), (0.81, -0.07, 1.42)]),
    ("index", 0, [(0.73, -0.015, 1.45), (0.8, -0.025, 1.45), (0.845, -0.027, 1.45), (0.87, -0.028, 1.45),
                  (0.89, -0.029, 1.45)]),
    ("middle", 0, [(0.73, 0.0, 1.45), (0.805, 0.0, 1.45), (0.855, 0.0, 1.45), (0.882, 0.0, 1.45),
                   (0.902, 0.0, 1.45)]),
    ("ring", 0, [(0.73, 0.012, 1.45), (0.8, 0.02, 1.45), (0.845, 0.022, 1.45), (0.87, 0.023, 1.45),
                 (0.888, 0.024, 1.45)]),
    ("pinky", 0, [(0.73, 0.022, 1.45), (0.79, 0.04, 1.45), (0.825, 0.042, 1.45), (0.845, 0.043, 1.45),
                  (0.86, 0.044, 1.45)]),
]
_HAND = []
for _finger, _first, _points in _FINGERS:
    _parent = "hand.L"
    for _i, (_head, _tail) in enumerate(zip(_points, _points[1:])):
        _name = f"{_finger}_{_first + _i}.L"
        _HAND.append((_name, _parent, _head, _tail))
        _parent = _name


def _mirror(name):
    return name[:-2] + ".R" if name and name.endswith(".L") else name


def skeleton():
    entries = _BODY + _HAND
    joints = []
    for name, parent, head, tail in entries:
        joints.append(Joint(name, parent, head, tail))
    for name, parent, head, tail in entries:
        if name.endswith(".L"):
            joints.append(Joint(_mirror(name), _mirror(parent), (-head[0], head[1], head[2]),
                                (-tail[0], tail[1], tail[2])))
    return Skeleton(joints, root="hips")
