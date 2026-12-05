"""The SOMA skeleton (NVIDIA): humanoid role -> joint map and end-effectors, for the models generating on it
(Kimodo, ARDY's SOMA checkpoint). No bpy."""

ROOT_JOINT = "Hips"

# The end-effector constraints (constraints.py of Kimodo and ARDY), by constraint type: the joints of a partial
# pose each one stands for. Hands and feet use their named types: the models' post-processing only places those
# (a generic "end-effector" one is followed by the diffusion alone). "end-effector" pins the hips. Any other joint
# keyed (spine, neck, head) needs the whole body.
END_EFFECTORS = {
    "end-effector": {"Hips"},
    "left-hand": {"LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"},
    "right-hand": {"RightShoulder", "RightArm", "RightForeArm", "RightHand"},
    "left-foot": {"LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase"},
    "right-foot": {"RightLeg", "RightShin", "RightFoot", "RightToeBase"},
}

# Humanoid role -> SOMA joint (the 77-joint skeleton of the models' outputs). SOMA's "Leg" is the thigh.
JOINT_MAP = {
    "hips": "Hips",
    "spine": "Spine1",
    "chest": "Spine2",
    "upper_chest": "Chest",
    "neck": "Neck1",
    "upper_neck": "Neck2",
    "head": "Head",
}
for _side, _soma in (("L", "Left"), ("R", "Right")):
    JOINT_MAP.update({
        f"shoulder.{_side}": f"{_soma}Shoulder",
        f"upper_arm.{_side}": f"{_soma}Arm",
        f"forearm.{_side}": f"{_soma}ForeArm",
        f"hand.{_side}": f"{_soma}Hand",
        f"thigh.{_side}": f"{_soma}Leg",
        f"shin.{_side}": f"{_soma}Shin",
        f"foot.{_side}": f"{_soma}Foot",
        f"toes.{_side}": f"{_soma}ToeBase",
    })

# Finger role -> SOMA joint, for a hand model run after the body's (HandPrior, once licensed: ROADMAP.md, Phase 10). Not
# in JOINT_MAP: Kimodo and ARDY generate SOMASkeleton30, whose hand ends at the wrist (the 77-joint output fills the
# fingers with the same relaxed pose on every frame). SOMA's Index1 is the index's metacarpal, Index2 to 4 its
# phalanges; its thumb has three bones, like the roles'.
FINGER_JOINT_MAP = {}
for _side, _soma in (("L", "Left"), ("R", "Right")):
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        _bones = (1, 2, 3) if _finger == "thumb" else (0, 1, 2, 3)
        for _bone in _bones:
            _joint = _bone if _finger == "thumb" else _bone + 1
            FINGER_JOINT_MAP[f"{_finger}_{_bone}.{_side}"] = f"{_soma}Hand{_finger.capitalize()}{_joint}"
