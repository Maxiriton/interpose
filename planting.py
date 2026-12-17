# type: ignore
"""Feet planted on the rig after a generation, Blender side (see DESIGN.md, "Feet planted").

core/retarget/foot_plant.py corrects the model's motion in the rig's proportions; here the rig's legs are read
(`rig_legs`), the motion and the poses known on the rig are put on consecutive frames, and the correction is written
back into the motion before MotionWriter bakes it: the writers, the rig model and the IK snap are unchanged.
"""
import numpy as np
from mathutils import Vector

from .core.retarget import foot_plant
from .core.profile import FROM_MODEL, limb
from .core.retarget.snap import pair_rotation

SIDES = ("L", "R")
# Where the feet were planted, recorded on the character's state (an ID property, like path_track's): drawn by
# contact_draw. {side: {"frames": [...], "toe": [0 heel / 1 toe...], "xyz": [x, y, z...]}}, in the character's ground
# frame (the model armature's space, path_track.ground_matrix)
CONTACTS_PROPERTY = "foot_contacts"
# The roles foot_plant reads, besides the toes (optional)
ROLES = ("hips",) + tuple(f"{role}.{side}" for side in SIDES for role in ("thigh", "shin", "foot"))
# The prediction of the rig's legs must find them within this distance of where they are on the frames read on the
# rig (key poses, start frame, motion around a segment), else the rig doesn't move as foot_plant expects (a leg
# chain that isn't rigid, a stretchy leg...) and its feet aren't planted (m). Rigify's IK chain, read in IK on the
# key poses, is up to 0.6 cm off its FK snap.
TOLERANCE = 0.02
# The toes' tail is kept above the ground too when it is no higher than this above their head at rest (m)
TIP_HEIGHT = 0.02


def _quaternion(matrix):
    return tuple(matrix.to_3x3().normalized().to_quaternion())


def measured_bones(rig_profile):
    """The rig's read bones whose positions check the prediction: the hips, thighs, feet and toes"""
    names = []
    for role in ("hips",) + tuple(f"{r}.{s}" for s in SIDES for r in ("thigh", "foot", "toes")):
        binding = rig_profile.binding(role)
        if binding is not None and binding.read_bone:
            names.append(binding.read_bone)
    return names


def measure(rig, names):
    """{bone: (x, y, z)} the bones' heads in world space, as the rig is evaluated now"""
    return {name: tuple(rig.matrix_world @ rig.pose.bones[name].head) for name in names if name in rig.pose.bones}


def rig_legs(rig, model, rig_profile, backend, translation_scale):
    """(foot_plant.RigLegs, None), or (None, why) when the rig's legs can't be planted. translation_scale: rig ->
    model (build_request)."""
    joint_map = backend.joint_map
    joints = {**backend.rest_joint_map, **joint_map}
    bones = rig.data.bones
    model_bones = model.data.bones
    for role in ROLES:
        binding = rig_profile.binding(role)
        if binding is None or not binding.read_bone or not binding.write_bone or role not in joint_map:
            return None, f"no {role} written on the rig"
        if binding.read_bone not in bones or joint_map[role] not in model_bones:
            return None, f"the {role}'s bones are missing"
        if binding.corrections.get(backend.id):
            return None, f"the {role} has a correction"
    # The rig in the model armature's space (the character's ground frame), the rig object's scale included
    to_model = model.matrix_world.inverted() @ rig.matrix_world

    def head(role):
        return to_model @ bones[rig_profile.binding(role).read_bone].head_local

    def rig_rest(role):
        return (to_model.to_3x3() @ bones[rig_profile.binding(role).read_bone].matrix_local.to_3x3()).normalized()

    def bone(role):
        binding = rig_profile.binding(role)
        joint = joint_map[role]
        turn, roll = None, 0.0
        if binding.offset_mode == foot_plant.ROLL:
            # As the retargeting writes it (core.profile.compose): the limb's direction for a bone not along it
            turn, roll = pair_rotation(model, rig, joint, binding.read_bone,
                                       limb(rig_profile, binding, joints, FROM_MODEL))
            turn = tuple(turn)
        return foot_plant.Bone(joint, binding.offset_mode, _quaternion(model_bones[joint].matrix_local),
                               _quaternion(rig_rest(role)), roll, turn)

    def local(parent, child):
        """The child's head in the parent's rest frame"""
        return tuple(rig_rest(parent).transposed() @ (head(child) - head(parent)))

    hips = bone("hips")
    legs = []
    for side in SIDES:
        toes = f"toes.{side}"
        binding = rig_profile.binding(toes)
        has_toes = (binding is not None and binding.read_bone in bones and toes in joint_map
                    and joint_map[toes] in model_bones)
        foot = f"foot.{side}"
        toes_bone = bone(toes) if has_toes else None
        tip = tip_rest = None
        # The toes' tail is their tip when it lies on the ground at rest (an SMPL toe bone points up)
        if has_toes and (to_model @ bones[binding.read_bone].tail_local).z < head(toes).z + TIP_HEIGHT:
            read = bones[binding.read_bone]
            tip = tuple(rig_rest(toes).transposed() @ (to_model @ read.tail_local - head(toes)))
            tip_rest = tuple(to_model @ read.tail_local)
        legs.append(foot_plant.Leg(
            side=side, thigh=bone(f"thigh.{side}"), shin=bone(f"shin.{side}"), foot=bone(foot),
            hip=tuple(head(f"thigh.{side}") - head("hips")),
            knee=local(f"thigh.{side}", f"shin.{side}"), ankle=local(f"shin.{side}", foot),
            ball=local(foot, toes) if has_toes else None,
            ankle_rest=tuple(head(foot)), ball_rest=tuple(head(toes)) if has_toes else None,
            heel=joint_map[foot], toe=joint_map[toes] if has_toes else None,
            toes=toes_bone, tip=tip, tip_rest=tip_rest))
    return foot_plant.RigLegs(hips, tuple(head("hips")), tuple(model_bones[joint_map["hips"]].head_local),
                              1.0 / translation_scale, legs), None


def model_skeleton(model):
    """(names, parents, rest heads) of the model armature, parents first"""
    order = []
    stack = [bone for bone in model.data.bones if bone.parent is None][::-1]
    while stack:
        bone = stack.pop()
        order.append(bone)
        stack.extend(reversed(bone.children))
    index = {bone.name: i for i, bone in enumerate(order)}
    parents = [index[bone.parent.name] if bone.parent is not None else -1 for bone in order]
    return [bone.name for bone in order], parents, np.array([tuple(bone.head_local) for bone in order])


class Planted:
    """What plant_motion did: planted (bool), why not, the contacts planted per side, the hips lowered at most (m),
    the heels lifted at most for the legs to reach (radians), the largest correction of an ankle (m), how far the
    prediction was from the rig on the frames read (m), the contacts used: {side: {"heel", "toe": {frame: bool}}},
    and where the model's foot and toe joints are, scaled to the rig (model armature space): {side: {"heel", "toe":
    {frame: (x, y, z)}}} (the slide the rig adds to the model's is the difference of their steps), and where the
    rig's feet are planted: {side: {frame: ("heel" or "toe", (x, y, z))}} (ground frame, the frames in contact; "toe"
    where the heel was lifted for the leg to reach)"""

    def __init__(self, why="", stances=None, hips_drop=0.0, largest=0.0, prediction=0.0, contacts=None,
                 model_feet=None, points=None, heel_lift=0.0):
        self.planted = not why
        self.contacts = contacts or {}
        self.model_feet = model_feet or {}
        self.points = points or {}
        self.why = why
        self.stances = stances or {}
        self.hips_drop = hips_drop
        self.heel_lift = heel_lift
        self.largest = largest
        self.prediction = prediction

    @property
    def note(self):
        if not self.planted:
            return f"Feet not planted: {self.why}"
        lifted = ""
        if self.heel_lift > np.radians(1.0):
            lifted = f", heels lifted {np.degrees(self.heel_lift):.0f}° at most"
        lowered = f", hips lowered {self.hips_drop * 100:.1f} cm at most" if self.hips_drop > 0.001 else ""
        return (f"Feet planted ({sum(self.stances.values())} contacts){lifted}{lowered}; the ankles moved "
                f"{self.largest * 100:.1f} cm at most")


def plant_motion(motion, rig, model, rig_profile, backend, translation_scale, write_range, known, measured):
    """Plant the rig's feet: `motion` (core.motion.Motion, model armature space) corrected in place on the frames
    written (write_range: first, last) that aren't fixed. known: {frame: Pose} the poses known on the rig, read on the
    model: (fixed, read). fixed: {frame: Pose} the frames that must not change (key poses whose legs or hips are
    keyed, the frame before a chunk, the motion around a segment); read: {frame: Pose} every frame read on the rig.
    measured: {frame: {bone: world position}} the rig's read bones on the frames read (measured_bones), which the
    prediction must find. Returns a Planted."""
    legs, why = rig_legs(rig, model, rig_profile, backend, translation_scale)
    if legs is None:
        return Planted(why)
    fixed_poses, read_poses = known
    first = min([motion.start_frame] + [f for f in fixed_poses if f < motion.start_frame])
    last = max([motion.end_frame] + [f for f in fixed_poses if f > motion.end_frame])
    frames = list(range(first, last + 1))
    poses = []
    for frame in frames:
        pose = fixed_poses.get(frame)
        if pose is None and motion.start_frame <= frame <= motion.end_frame:
            pose = motion.pose_at(frame)
        if pose is None or pose.root_position is None:
            return Planted(f"no pose on frame {frame}")
        poses.append(pose)
    names, parents, rest_heads = model_skeleton(model)
    rotations = {name: np.array([p.rotations.get(name, (1.0, 0.0, 0.0, 0.0)) for p in poses]) for name in names}
    roots = np.array([p.root_position for p in poses])
    positions = foot_plant.model_positions(names, parents, rest_heads, rotations, roots)
    index = {name: i for i, name in enumerate(names)}
    hips_positions = positions[:, index[legs.hips.joint]]

    # The prediction, checked where the rig was read
    to_model = model.matrix_world.inverted()
    worst = 0.0
    for frame, pose in read_poses.items():
        points = measured.get(frame)
        if not points:
            continue
        single = {name: np.array([pose.rotations.get(name, (1.0, 0.0, 0.0, 0.0))]) for name in legs.joints}
        joint_positions = foot_plant.model_positions(
            names, parents, rest_heads, {n: np.array([pose.rotations.get(n, (1.0, 0.0, 0.0, 0.0))]) for n in names},
            np.array([pose.root_position]))
        predicted = legs.predict(single, joint_positions[:, index[legs.hips.joint]])
        for side in SIDES:
            for role, key in ((f"thigh.{side}", "hip"), (f"foot.{side}", "ankle"), (f"toes.{side}", "ball")):
                binding = rig_profile.binding(role)
                where = predicted[side][key]
                if binding is None or where is None or binding.read_bone not in points:
                    continue
                actual = np.array(to_model @ Vector(points[binding.read_bone]))
                worst = max(worst, float(np.linalg.norm(where[0] - actual)))
    if worst > TOLERANCE:
        return Planted(f"the rig's legs don't follow the model as expected ({worst * 100:.1f} cm off)",
                       prediction=worst)

    # Contacts: the model's on the frames it generated, found on the feet on the motion around a segment (an earlier
    # model motion, read on the rig). None from the model, none planted: found on the feet of a motion that isn't a
    # model's (the interpolation backend's feet glide slowly between key poses), contacts would pin feet that move
    if motion.contacts is None:
        return Planted(f"{backend.label} gives no foot contacts")
    fps = motion.fps
    contacts = {}
    feet = {}
    for leg in legs.legs:
        pair = []
        feet[leg.side] = {"toe": None}
        for key, joint in (("heel", leg.heel), ("toe", leg.toe)):
            if joint is None:
                pair.append(None)
                continue
            where = positions[:, index[joint]]
            rest = rest_heads[index[joint]][2]
            feet[leg.side][key], feet[leg.side][f"{key}_rest"] = where, rest
            given = motion.contacts.get(joint)
            if given is None:
                return Planted(f"{backend.label} gives no contacts for {joint}")
            found = foot_plant.infer_contacts(where, rest, fps)
            offset = motion.start_frame - first
            found[offset:offset + len(given)] = given
            pair.append(found)
        contacts[leg.side] = tuple(pair)

    fixed = np.array([f in fixed_poses or not write_range[0] <= f <= write_range[1] for f in frames])
    result = foot_plant.plant(legs, rotations, hips_positions, fps, contacts, fixed, feet)
    for i, frame in enumerate(frames):
        if fixed[i] or not motion.start_frame <= frame <= motion.end_frame:
            continue
        pose = motion.pose_at(frame)
        for joint, values in result.rotations.items():
            pose.rotations[joint] = tuple(values[i].tolist())
        if result.root_drop[i] > 0.0:
            x, y, z = pose.root_position
            pose.root_position = (x, y, z - float(result.root_drop[i]))
    used = {side: {key: dict(zip(frames, map(bool, values))) for key, values in zip(("heel", "toe"), pair)
                   if values is not None} for side, pair in contacts.items()}
    # Where the rig's feet are planted, with the corrected motion (the root's drop moves the hips joint as much)
    corrected = dict(rotations)
    corrected.update(result.rotations)
    lowered = hips_positions - np.outer(result.root_drop, (0.0, 0.0, 1.0))
    planted_points = foot_plant.planted_points(legs, corrected, lowered, contacts, result.lifted)
    points = {side: {frames[i]: (kind, tuple(float(v) for v in where))
                     for i, entry in enumerate(values) if entry is not None for kind, where in (entry,)}
              for side, values in planted_points.items()}
    scaled = {side: {key: dict(zip(frames, map(tuple, (np.asarray(where) * legs.scale).tolist())))
                     for key, where in values.items() if key in ("heel", "toe") and where is not None}
              for side, values in feet.items()}
    return Planted(stances=result.stances, hips_drop=result.hips_drop, largest=result.largest, prediction=worst,
                   contacts=used, model_feet=scaled, points=points, heel_lift=result.heel_lift)


### Recorded for the viewport

def recorded_contacts(state):
    """{side: {frame: ("heel" or "toe", (x, y, z))}} where the feet were planted, as recorded on the character
    (ground frame)"""
    data = state.get(CONTACTS_PROPERTY)
    result = {}
    if data is None:
        return result
    for side in SIDES:
        item = data.get(side)
        if item is None:
            continue
        frames, toes, xyz = list(item.get("frames", ())), list(item.get("toe", ())), list(item.get("xyz", ()))
        result[side] = {int(f): ("toe" if toes[i] else "heel", tuple(float(v) for v in xyz[3 * i:3 * i + 3]))
                        for i, f in enumerate(frames) if i < len(toes) and 3 * i + 2 < len(xyz)}
    return result


def record_contacts(rig, planted, first, last):
    """Record where the feet were planted on frames first to last (a Planted, or None when they weren't): what was
    recorded on those frames is replaced, the rest kept (a segment regenerated alone)"""
    recorded = recorded_contacts(rig.interpose)
    data = {}
    for side in SIDES:
        frames = {f: v for f, v in recorded.get(side, {}).items() if not first <= f <= last}
        if planted is not None and planted.planted:
            frames.update({f: v for f, v in planted.points.get(side, {}).items() if first <= f <= last})
        order = sorted(frames)
        data[side] = {"frames": order, "toe": [1 if frames[f][0] == "toe" else 0 for f in order],
                      "xyz": [v for f in order for v in frames[f][1]]}
    rig.interpose[CONTACTS_PROPERTY] = data
    from .path_track import tag_redraw
    tag_redraw()


def clear_contacts(rig):
    """Forget where the feet were planted (Clear Generated Keys)"""
    if CONTACTS_PROPERTY in rig.interpose:
        del rig.interpose[CONTACTS_PROPERTY]
    from .path_track import tag_redraw
    tag_redraw()
