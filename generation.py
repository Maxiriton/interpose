# type: ignore
"""Generating a character's in-betweens with a backend (see DESIGN.md, "Key poses and generated keys").

GenerationTask runs it step by step, so the operator can follow it from a timer without freezing Blender:
key poses on the rig -> the model's armature (its skeleton is asked to the backend once) -> the model snapped
to each key pose -> request to the worker -> the motion on the model's armature -> GENERATED keys on the rig.
"""
import re
import time

import bpy
import numpy as np
from mathutils import Matrix

from . import generated_keys, path_track, planting, segment_track
from .backends import process, protocol, registry
from .core import path as core_path
from .core import profile as core_profile
from .core.motion import GenerationRequest, Motion, RootPath
from .core.pose_io import read_pose, write_motion_fcurves
from .core.retarget.fk_snap import (ik_offsets, ik_read_bones, key_ik_controls, set_limbs_fk, set_rest_controls,
                                    snap_fk_keys, snap_ik_keys)
from .core.retarget.rig_model import RigModel, RigModelError
from .core.retarget.snap import Retargeter, compute_translation_scale
from .core.roles import is_finger_role
from .core.skeleton import Skeleton
from .core.skeleton_io import armature_backend, armature_skeleton, build_armature
from .preferences import active_backend

GENERATED = 'GENERATED'
# Value of the GENERATED item of Keyframe.type, for foreach_get
_GENERATED_VALUE = bpy.types.Keyframe.bl_rna.properties["type"].enum_items[GENERATED].value
MODELS_COLLECTION = "Interpose Models"
_BONE_PATH = re.compile(r'^pose\.bones\["((?:[^"\\]|\\.)*)"\]')


### Keys

def channelbag(obj):
    """The F-curves of the object's action (Blender 5 layered actions), or None"""
    anim = obj.animation_data
    if anim is None or anim.action is None:
        return None
    from bpy_extras.anim_utils import action_get_channelbag_for_slot
    return action_get_channelbag_for_slot(anim.action, anim.action_slot)


def _bone_name(data_path):
    match = _BONE_PATH.match(data_path)
    if match is None:
        return None
    return match.group(1).replace('\\"', '"').replace('\\\\', '\\')


def bone_fcurves(rig, bones=None):
    """F-curves animating the given pose bones (all F-curves if bones is None)"""
    bag = channelbag(rig)
    if bag is None:
        return []
    if bones is None:
        return list(bag.fcurves)
    names = set(bones)
    return [fc for fc in bag.fcurves if _bone_name(fc.data_path) in names]


def user_key_frames(rig, bones=None):
    """Sorted frames where the given bones (any F-curve if None) have a user key: any type but GENERATED"""
    frames = set()
    for fcurve in bone_fcurves(rig, bones):
        points = fcurve.keyframe_points
        count = len(points)
        if count == 0:
            continue
        co = np.empty(2 * count, dtype=np.float32)
        types = np.empty(count, dtype=np.int32)
        points.foreach_get("co", co)
        points.foreach_get("type", types)
        frames.update(np.round(co[0::2][types != _GENERATED_VALUE]).astype(int).tolist())
    return sorted(frames)


def _switch_fcurve(rig, limb):
    bag = channelbag(rig)
    if bag is None:
        return None
    data_path = f'pose.bones["{bpy.utils.escape_identifier(limb.switch_bone)}"]' \
                f'["{bpy.utils.escape_identifier(limb.switch_property)}"]'
    return bag.fcurves.find(data_path)


def limbs_in_ik(rig, rig_profile, start, end, key_frames):
    """The limbs of the profile in IK somewhere between start and end: ({key frame: limbs in IK on it},
    every limb in IK on the range). Raises ValueError if the IK/FK switch of a limb without IK snap has a key in
    IK inside the range, off the key poses: switching the limb to FK on the key poses and the range's ends wouldn't
    cover it (a limb with an IK snap plays the generated motion in IK and FK alike)."""
    by_frame = {}
    in_ik = []
    for limb in rig_profile.limbs:
        if not limb.switch_bone or not limb.switch_property:
            continue
        switch = rig.pose.bones.get(limb.switch_bone)
        if switch is None or limb.switch_property not in switch:
            continue
        fcurve = _switch_fcurve(rig, limb)
        if fcurve is not None:
            values = {frame: fcurve.evaluate(frame) for frame in range(start, end + 1)}
        else:
            values = dict.fromkeys(range(start, end + 1), float(switch[limb.switch_property]))
        if all(abs(value - limb.fk_value) <= 1e-3 for value in values.values()):
            continue
        if fcurve is not None and not limb.ik_snap:
            stray = [round(p.co.x) for p in fcurve.keyframe_points
                     if start < p.co.x < end and round(p.co.x) not in key_frames
                     and abs(p.co.y - limb.fk_value) > 1e-3]
            if stray:
                raise ValueError(f"The IK/FK switch of '{limb.name}' has keys in IK on frames "
                                 f"{', '.join(map(str, stray))}, between key poses. The motion is written to the FK "
                                 "controls: key the switch in FK there, or key a pose on these frames.")
        in_ik.append(limb)
        for frame in key_frames:
            if abs(values[frame] - limb.fk_value) > 1e-3:
                by_frame.setdefault(frame, []).append(limb)
    return by_frame, in_ik


def snap_limbs_to_fk(context, rig, by_frame, in_ik, start, end):
    """Snap the FK controls of the limbs in IK to their IK pose on the key frames (user keys, type Keyframe),
    then switch the limbs to FK. The user's IK keys are kept, and so are the FK controls that are IK controls too.
    A limb with an IK snap is in FK only while generating (its switch's animation muted, restore_switches puts it
    back): on the key frames its IK controls are keyed as they are (type Keyframe, where they have no user key), so
    its IK pose there stays the user's when the IK controls are snapped to the motion. A limb without IK snap is
    switched for good: an animated switch is keyed in FK on the key frames and the range's ends."""
    scene, view_layer = context.scene, context.view_layer
    # An FK control that is also an IK control (CloudRig's FK toe) is part of the IK pose kept: not snapped
    snap_fk_keys(rig, by_frame, scene, view_layer, keep_ik_pose=True)
    original_frame = scene.frame_current
    try:
        for frame in sorted(by_frame):
            limbs = [limb for limb in by_frame[frame] if limb.ik_snap]
            if limbs:
                scene.frame_set(frame)
                key_ik_controls(rig, limbs, frame, 'KEYFRAME', user_keys=True)
    finally:
        scene.frame_set(original_frame)
    synced = [limb for limb in in_ik if limb.ik_snap]
    for limb in synced:
        fcurve = _switch_fcurve(rig, limb)
        if fcurve is not None:
            fcurve.mute = True
    set_limbs_fk(rig, synced, view_layer)
    set_limbs_fk(rig, [limb for limb in in_ik if not limb.ik_snap], view_layer,
                 frames=sorted(set(by_frame) | {start, end}))


def save_switches(rig, limbs):
    """The IK/FK switches of the limbs as they are, for restore_switches: [(limb, value, keys, muted)]. keys: the
    keyframes of the switch's F-curve, None if it isn't animated."""
    saved = []
    for limb in limbs:
        value = float(rig.pose.bones[limb.switch_bone][limb.switch_property])
        fcurve = _switch_fcurve(rig, limb)
        keys, muted = None, False
        if fcurve is not None:
            keys = [(tuple(p.co), p.type, p.interpolation, p.easing, p.handle_left_type, p.handle_right_type,
                     tuple(p.handle_left), tuple(p.handle_right)) for p in fcurve.keyframe_points]
            muted = fcurve.mute
        saved.append((limb, value, keys, muted))
    return saved


def restore_switches(rig, saved, view_layer):
    """Put the IK/FK switches back as save_switches found them: value, keys, mute"""
    for limb, value, keys, muted in saved:
        switch = rig.pose.bones.get(limb.switch_bone)
        if switch is None:
            continue
        switch[limb.switch_property] = value
        fcurve = _switch_fcurve(rig, limb)
        if fcurve is None or keys is None:
            continue
        points = fcurve.keyframe_points
        points.clear()
        points.add(len(keys))
        for point, (co, keytype, interpolation, easing, left_type, right_type, left, right) in zip(points, keys):
            point.co = co
            point.type = keytype
            point.interpolation = interpolation
            point.easing = easing
            point.handle_left_type = left_type
            point.handle_right_type = right_type
            point.handle_left = left
            point.handle_right = right
        fcurve.mute = muted
        fcurve.update()
    rig.update_tag()
    view_layer.update()


POSE_CHANNELS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


def save_channels(rig):
    """Every pose bone's transform channels as they are, for restore_unanimated: {(bone, channel): values}"""
    return {(pb.name, channel): tuple(getattr(pb, channel)) for pb in rig.pose.bones for channel in POSE_CHANNELS}


def restore_unanimated(rig, saved):
    """Put back as save_channels found them the transform channels no F-curve animates. A pose written through
    matrices leaves float noise in the channels it doesn't key (a control's scale): kept, it would change the rig
    on every frame, the motion outside a regenerated segment too (an IK leg almost straight turns 1e-7 into 0.01 cm)."""
    animated = set()
    for fc in bone_fcurves(rig):
        name = _bone_name(fc.data_path)
        if name is not None:
            animated.add((name, fc.data_path.rsplit(".", 1)[-1], fc.array_index))
    for (name, channel), values in saved.items():
        pb = rig.pose.bones.get(name)
        if pb is None:
            continue
        current = getattr(pb, channel)
        for index, value in enumerate(values):
            if (name, channel, index) not in animated and current[index] != value:
                current[index] = value


def user_keys_by_bone(rig, bones):
    """{bone: set of frames where it has a user key}"""
    return {bone: set(user_key_frames(rig, [bone])) for bone in bones}


def keyed_roles(rig, rig_profile, frames):
    """{frame: ids of the roles the user keyed there}: a role is keyed when its write control has a user key on
    the frame, or an IK control of the limb it belongs to (a limb owns the roles written to its FK controls)."""
    write = {b.role: b.write_bone for b in rig_profile.roles if b.write_bone}
    keys = user_keys_by_bone(rig, set(write.values()) | {n for limb in rig_profile.limbs for n in limb.ik_controls})
    result = {}
    for frame in frames:
        keyed = {role for role, bone in write.items() if frame in keys[bone]}
        for limb in rig_profile.limbs:
            if any(frame in keys[name] for name in limb.ik_controls):
                fk = {pair.fk_control for pair in limb.controls}
                keyed |= {role for role, bone in write.items() if bone in fk}
        result[frame] = keyed
    return result


def limb_keyed(limb, rig_profile, keyed):
    """Whether a role of the limb is in the set of keyed roles"""
    fk = {pair.fk_control for pair in limb.controls}
    return any(b.role in keyed for b in rig_profile.roles if b.write_bone in fk)


def find_key_frames(rig, rig_profile):
    """The key poses: frames where a body control of the profile (a body role's write control, an IK control of one
    of its limbs) has a user key (sorted, maybe empty). The fingers' keys don't make key poses: the fingers are
    in-betweened on their own (fingers.py). Raises ValueError if the profile has no body control to write."""
    if not any(b.write_bone for b in rig_profile.roles if not is_finger_role(b.role)):
        raise ValueError(f"The rig profile of '{rig.name}' has no control to write: load a preset or map the roles.")
    return user_key_frames(rig, rig_profile.body_controls())


def generation_range(rig, rig_profile):
    """(start frame, end frame, key frames between them) of the character's next generation: its prompt segments'
    track, else from the first to the last key pose, or its custom range (key poses outside are ignored).
    Raises ValueError if the key poses don't make a range."""
    key_frames = find_key_frames(rig, rig_profile)
    state = rig.interpose
    if len(state.segments) > 0:
        start, end = state.segments[0].frame_start, state.segments[-1].frame_end
    elif state.range_mode == 'CUSTOM':
        start, end = state.range_start, state.range_end
    else:
        if len(key_frames) < 2:
            found = "No key pose" if not key_frames else f"One key pose (frame {key_frames[0]})"
            raise ValueError(f"{found}: the range goes from the first key pose to the last one. Use a custom "
                             "range, or key more poses on the controls of the rig profile.")
        start, end = key_frames[0], key_frames[-1]
    return start, end, [frame for frame in key_frames if start <= frame <= end]


def remove_generated_keys(rig, bones, start, end):
    """Remove the GENERATED keys of the given bones between start and end. Returns how many were removed."""
    removed = 0
    for fcurve in bone_fcurves(rig, bones):
        points = fcurve.keyframe_points
        doomed = [i for i, point in enumerate(points)
                  if point.type == GENERATED and start - 0.5 <= point.co.x <= end + 0.5]
        for i in reversed(doomed):
            points.remove(points[i], fast=True)
        if doomed:
            fcurve.update()
        removed += len(doomed)
    return removed


def fix_quaternion_signs(rig, bones):
    """Make the quaternion curves of the bones continuous around the GENERATED keys: q and -q are the same
    rotation, but the curve between them spins the long way. A GENERATED key takes the sign of the key before
    it. A user key right after a GENERATED one may be opposite to it (the motion turned more than half a turn
    since the previous key pose): it is flipped, and so are the keys after it while they disagree. The pose
    never changes, only the stored signs."""
    bag = channelbag(rig)
    if bag is None:
        return
    for bone in bones:
        data_path = f'pose.bones["{bpy.utils.escape_identifier(bone)}"].rotation_quaternion'
        curves = [bag.fcurves.find(data_path, index=i) for i in range(4)]
        if any(fc is None for fc in curves):
            continue
        points = [{round(p.co.x): p for p in fc.keyframe_points} for fc in curves]
        previous = None
        follow = False  # the previous key was GENERATED or flipped: this one follows it
        flipped = False
        for frame in sorted(set().union(*points)):
            keys = [p.get(frame) for p in points]
            q = [key.co.y if key is not None else fc.evaluate(frame) for key, fc in zip(keys, curves)]
            complete = all(key is not None for key in keys)
            generated = complete and all(key.type == GENERATED for key in keys)
            flip = (complete and (generated or follow) and previous is not None
                    and sum(a * b for a, b in zip(q, previous)) < 0.0)
            if flip:
                for key in keys:
                    key.co.y = -key.co.y
                    key.handle_left.y = -key.handle_left.y
                    key.handle_right.y = -key.handle_right.y
                q = [-v for v in q]
                flipped = True
            follow = generated or flip
            previous = q
        if flipped:
            for fc in curves:
                fc.update()


### The model's armature

def models_collection(context):
    """The collection holding the models' armatures, linked to the scene"""
    collection = bpy.data.collections.get(MODELS_COLLECTION)
    if collection is None:
        collection = bpy.data.collections.new(MODELS_COLLECTION)
    if collection not in context.scene.collection.children_recursive:
        context.scene.collection.children.link(collection)
    return collection


def model_armature(context, rig, backend, skeleton=None):
    """The character's armature for this backend's skeleton. Reused if it was built from that skeleton;
    otherwise rebuilt from `skeleton` (the previous one is deleted). None if it must be built and no skeleton
    is given."""
    state = rig.interpose
    current = state.model_armature
    if (current is not None and armature_backend(current) == backend.skeleton_id
            and (skeleton is None or armature_skeleton(current) == skeleton)
            and current.name in context.view_layer.objects):
        return current
    if skeleton is None:
        return None
    if current is not None and armature_skeleton(current) is not None:
        remove_model_armature(current)
    obj = build_armature(context, skeleton, f"{rig.name}_{backend.id}", models_collection(context),
                         backend.skeleton_id)
    obj.show_in_front = True
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj.hide_set(True)
    state.model_armature = obj
    return obj


def remove_model_armature(obj):
    data = obj.data
    action = obj.animation_data.action if obj.animation_data else None
    bpy.data.objects.remove(obj)
    if data.users == 0:
        bpy.data.armatures.remove(data)
    if action is not None and action.users == 0:
        bpy.data.actions.remove(action)


def body_rotation(rig, rig_profile):
    """The rig's body frame at rest in its armature space (core.rig_detect.body_axes) as a rotation: identity for
    a rig standing on Z and facing -Y, a quarter turn for an FBX import (bones Y-up), a half turn for a skeleton
    facing +Y. Identity when it can't be measured."""
    from .core.rig_detect import body_axes
    bones = rig.data.bones

    def head(role_id):
        binding = rig_profile.binding(role_id) if rig_profile is not None else None
        bone = bones.get(binding.read_bone) if binding is not None and binding.read_bone else None
        return bone.head_local if bone is not None else None

    hips, top = head("hips"), head("head")
    sides = [(head(f"{role}.L"), head(f"{role}.R")) for role in ("upper_arm", "thigh")]
    sides = [(left, right) for left, right in sides if left is not None and right is not None]
    if hips is None or top is None or not sides:
        return Matrix.Identity(3)
    try:
        axes = body_axes(tuple(top - hips), tuple(sides[0][0] - sides[0][1]))
    except ValueError:
        return Matrix.Identity(3)
    return Matrix(axes).transposed()


def place_model(model, rig, view_layer, rig_profile=None):
    """Where the rig is, turned like it (not scaled), at rest and without animation. The model's poses are read
    and written in its own armature space: the motion is generated in the character's space, so moving or
    turning the rig object moves or turns the result the same way. The model also stands like the rig's body
    at rest (body_rotation): upright for an FBX import whose bones are Y-up, turned around for a rig facing +Y."""
    if model.animation_data is not None and model.animation_data.action is not None:
        action = model.animation_data.action
        model.animation_data.action = None
        if action.users == 0:
            bpy.data.actions.remove(action)
    for pose_bone in model.pose.bones:
        pose_bone.rotation_mode = 'QUATERNION'
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.location = (0.0, 0.0, 0.0)
    # The character's ground frame, where its path is (path_track)
    model.matrix_world = path_track.ground_matrix(rig, rig_profile)
    view_layer.update()


### Request and result

def _set_switches(rig, limbs, ik):
    """The limbs' IK/FK switches to IK or FK, of the property's own type (CloudRig's switches are integers)"""
    for limb in limbs:
        switch = rig.pose.bones[limb.switch_bone]
        value = 1.0 - limb.fk_value if ik else limb.fk_value
        switch[limb.switch_property] = round(value) if isinstance(switch[limb.switch_property], int) else value
    rig.update_tag()


def ground_map(rig, model, pairs, scale):
    """The core.path.GroundMap from the character's ground frame to the model armature's space (the model placed
    by place_model, so its space is the ground frame), or None without a pair moving the model's root"""
    root = armature_skeleton(model).root
    pair = next((p for p in pairs if p.target == root and p.source in rig.data.bones), None)
    if pair is None or root not in model.data.bones:
        return None
    rig_rest = path_track.on_ground(model.matrix_world, rig.matrix_world @ rig.data.bones[pair.source].head_local)
    model_rest = model.data.bones[root].head_local
    return core_path.GroundMap(scale, tuple(rig_rest), (model_rest.x, model_rest.y))


def request_root_path(mapping, waypoints, poses, start, end, key_frames, dense=True, lead=None):
    """The request's RootPath (model armature space) from the character's waypoints (core.path.Waypoint, ground
    frame), or None without a waypoint in the range. The path starts where the model's root is on the start frame
    (poses: {frame: Pose} read on the model), through the key poses' roots. lead: (first frame, key frames) of the
    track before the request (a segment regenerated alone, or generated after another one): the path then starts
    there, through those key poses too, so each part of the track follows the same path; only its frames from start
    are sent."""
    model_points = [core_path.Waypoint(p.frame, *mapping.to_model((p.x, p.y)).tolist()) for p in waypoints]
    anchor = lead[0] if lead is not None else start
    frames = set(key_frames) | set(lead[1] if lead is not None else ())
    keys = {f: poses[f].root_position[:2] for f in frames if poses[f].root_position is not None}
    points = core_path.request_points(model_points, anchor, poses[anchor].root_position[:2], end, keys, dense)
    if points is None:
        return None
    kept = points[0] >= start
    if not kept.any():
        return None
    return RootPath(points[0][kept].tolist(), [tuple(p) for p in points[1][kept].tolist()], dense)


def build_request(context, rig, model, backend, rig_profile, start, end, key_frames, prompt="", seed=None,
                  keyed=None, segments=None, context_before=None, context_after=None, read_in_ik=None,
                  waypoints=None, dense=True, path_lead=None, measured=None, measured_bones=()):
    """Snap the model to the rig on each key frame, and on the start frame (the request's origin), and read
    its poses. keyed: {frame: ids of the roles keyed there}, for a backend taking partial poses (None: every
    key pose is whole). segments: prompt segments (core) covering start to end, for a backend generating them in
    one pass (prompt and seed unused). context_before / context_after: (first, last) frames of the motion around
    the range to send as it plays on the rig, for a backend continuing it (None: none). read_in_ik: {key frame:
    limbs posed in IK there, switched to FK while generating}: read in IK there, the pose the user made (their FK
    controls are snapped to it, but an FK control that is an IK control too keeps the user's IK value: CloudRig's
    FK toe with a foot roll). waypoints: the character's path (core.path.Waypoint, ground frame), for a backend
    following one (dense: the path on every frame, else the waypoints alone). path_lead: (first frame, key frames)
    of the track before the range, read too for the path (request_root_path). measured: a dict filled with
    {frame: {bone: world position}} of the rig's measured_bones on each frame read (planting.measure). Returns
    (GenerationRequest,
    translation scale rig -> model, retargeting errors, core.path.GroundMap or None)."""
    scene, view_layer = context.scene, context.view_layer
    skeleton = armature_skeleton(model)
    pairs = core_profile.compose(rig_profile, backend.joint_map, core_profile.TO_MODEL,
                                 rest_joint_map=backend.rest_joint_map)
    if not pairs:
        raise ValueError(f"No role of the rig profile has a bone to read for {backend.label}.")
    place_model(model, rig, view_layer, rig_profile)
    scale = compute_translation_scale(rig, model, pairs)
    if scale is None:
        raise ValueError(f"Unable to compare the sizes of '{rig.name}' and of the model: map more roles.")
    retargeter = Retargeter(rig, model, pairs, scale[0])

    poses = {}
    around = {}
    for side, frames in (("before", context_before), ("after", context_after)):
        if frames is not None:
            around[side] = list(range(frames[0], frames[1] + 1))
    caps = backend.capabilities
    follow = bool(waypoints) and caps.root_path
    lead_frames = {path_lead[0], *path_lead[1]} if follow and path_lead is not None else set()
    original_frame = scene.frame_current
    switched = []
    try:
        for frame in sorted(set(key_frames) | {start} | lead_frames
                            | {f for frames in around.values() for f in frames}):
            switched = list((read_in_ik or {}).get(frame, ())) if frame in key_frames else []
            if switched:
                _set_switches(rig, switched, ik=True)
            scene.frame_set(frame)
            retargeter.snap_pose(view_layer)
            poses[frame] = read_pose(model, skeleton.names, skeleton.root, world=False)
            if measured is not None:
                measured[frame] = planting.measure(rig, measured_bones)
            if switched:
                _set_switches(rig, switched, ik=False)
                switched = []
    finally:
        if switched:
            _set_switches(rig, switched, ik=False)
        scene.frame_set(original_frame)

    fps = scene.render.fps / scene.render.fps_base
    motions = {side: Motion(fps, frames[0], [poses[f] for f in frames]) for side, frames in around.items()}
    if keyed is not None and caps.partial_poses:
        # A key pose is whole when its body is keyed: the fingers are often keyed on fewer frames
        written = {b.role for b in rig_profile.roles
                   if b.write_bone and b.role in backend.joint_map and not is_finger_role(b.role)}
        for frame in key_frames:
            if not written <= keyed[frame]:
                poses[frame].constrained_joints = sorted(backend.joint_map[role] for role in keyed[frame]
                                                         if role in backend.joint_map)
    mapping = ground_map(rig, model, pairs, scale[0])
    root_path = None
    if follow and mapping is not None:
        root_path = request_root_path(mapping, waypoints, poses, start, end, key_frames, dense,
                                      path_lead if lead_frames else None)
    request = GenerationRequest(start, end, fps, {frame: poses[frame] for frame in key_frames},
                                prompt=prompt if caps.prompt else "", seed=seed if caps.seed else None,
                                origin=poses[start], segments=list(segments or []),
                                context_before=motions.get("before"), context_after=motions.get("after"),
                                root_path=root_path)
    backend.check_request(request)
    return request, scale[0], retargeter.errors, mapping


# Off: the writers read the rig through Blender's evaluation, a scene update after each level of controls (the
# tests compare both)
USE_RIG_MODEL = True


# Frames of the range, besides the current one, the rig model's relations are checked on
CHECKED_FRAMES = 6


def checked_frames(frames, key_frames=()):
    """A few frames of the range to check the rig model on: its ends, its middle, and key poses in it"""
    frames = sorted(frames)
    if not frames:
        return []
    picked = [frames[0], frames[-1], frames[len(frames) // 2]]
    inside = [f for f in sorted(key_frames) if frames[0] <= f <= frames[-1] and f not in picked]
    step = max(1, len(inside) // max(1, CHECKED_FRAMES - len(picked)))
    return picked + inside[::step][:CHECKED_FRAMES - len(picked)]


def probe_rig_model(context, rig, written, read=(), translated=(), prepare=None, frames=()):
    """(RigModel, None) probed on the rig as its animation makes it on the current frame, or (None, why) when the
    rig doesn't fit it (or USE_RIG_MODEL is off): the writer then reads the rig through Blender's evaluation.
    prepare(): called after each change of frame, before probing (the REST controls put to rest). frames: other
    frames the relations are checked on (see checked_frames)."""
    if not USE_RIG_MODEL:
        return None, "rig model off"
    scene = context.scene
    scene.frame_set(scene.frame_current)
    if prepare is not None and prepare():
        context.view_layer.update()
    model = RigModel(rig, written, read, translated)
    try:
        model.probe(context.view_layer, scene, frames, prepare)
    except RigModelError as e:
        print(f"Interpose: '{rig.name}' written through Blender's evaluation: {e}")
        return None, str(e)
    return model, None


class MotionWriter:
    """Writes a motion onto the rig in several steps, so Blender stays responsive. The rig's poses come from a
    RigModel (core/retarget/rig_model.py: none or a few scene updates per frame), else from Blender's evaluation
    (a scene update after each level of controls: about 22 ms per frame on Rigify, much more with the character's
    meshes). The motion goes on the model's armature first, then is baked onto
    the rig's write controls as GENERATED keys, from start to end. A control is never written on a frame where it
    has a user key (the other controls of that frame are, a partial key pose); the GENERATED keys already in the
    range are removed when the writer is made.
    step() until it returns True; then `frames`, `removed` and `errors` hold the result."""

    def __init__(self, context, rig, model, backend, rig_profile, motion, start, end, translation_scale):
        skeleton = armature_skeleton(model)
        if motion.start_frame > start or motion.end_frame < end:
            raise ValueError(f"The backend returned frames {motion.start_frame}-{motion.end_frame}, "
                             f"{start}-{end} were asked.")
        write_motion_fcurves(model, motion, root_joint=skeleton.root, action_name=f"{model.name}_motion",
                             world=False)
        context.view_layer.update()

        pairs = core_profile.compose(rig_profile, backend.joint_map, core_profile.FROM_MODEL, backend=backend.id,
                                     rest_joint_map=backend.rest_joint_map)
        # The inverse of the rig -> model scale, so a key pose comes back where it was
        self.retargeter = Retargeter(model, rig, pairs, 1.0 / translation_scale)
        self.rig = rig
        self.controls = [resolved.pair.target for resolved in self.retargeter.order]
        self.removed = remove_generated_keys(rig, self.controls, start, end)
        # The bones the user keyed are left alone on their frames; the rest of those frames is written
        user_keys = user_keys_by_bone(rig, self.controls)
        self.skip = {}
        for bone, frames in user_keys.items():
            for frame in frames:
                self.skip.setdefault(frame, set()).add(bone)
        self.frames = [frame for frame in range(start, end + 1)
                       if len(self.skip.get(frame, ())) < len(self.controls)]
        self.done = 0
        self._previous_rotations = {}
        self._chunk = 2  # frames per step, adjusted to the time budget after each step
        order = self.retargeter.order
        self.model, self.model_problem = probe_rig_model(
            context, rig, [r.pair.target for r in order], self.retargeter.pivots_read(),
            [r.pair.target for r in order if r.pair.use_translation],
            frames=checked_frames(self.frames, self.skip))

    @property
    def errors(self):
        return self.retargeter.errors

    @property
    def fraction(self):
        return self.done / len(self.frames) if self.frames else 1.0

    @property
    def finished(self):
        return self.done >= len(self.frames)

    def step(self, context, budget=0.1):
        """Write the next frames, about `budget` seconds of work. Returns True once every frame is written."""
        if not self.finished:
            chunk = self.frames[self.done:self.done + self._chunk]
            begin = time.perf_counter()
            self.retargeter.bake(context.scene, context.view_layer, chunk, keytype=GENERATED,
                                 previous_rotations=self._previous_rotations, skip=self.skip, model=self.model)
            per_frame = (time.perf_counter() - begin) / len(chunk)
            self._chunk = max(1, min(100, int(budget / max(per_frame, 1e-4))))
            self.done += len(chunk)
        if self.finished:
            fix_quaternion_signs(self.rig, self.controls)
            return True
        return False


def blend_offsets(before, after, t):
    """{control: matrix} between two ik_offsets results, t from 0 (before) to 1 (after): locations lerped,
    rotations slerped (scales kept from `before`)"""
    result = {}
    for control, first in before.items():
        second = after.get(control, first)
        loc_a, rot_a, scale = first.decompose()
        loc_b, rot_b, _scale = second.decompose()
        result[control] = Matrix.LocRotScale(loc_a.lerp(loc_b, t), rot_a.slerp(rot_b, t), scale)
    return result


class IkSnapWriter:
    """Snaps the IK controls of the limbs (LimbSnap.ik_snap) to the generated FK motion on every frame from start
    to end, in several steps like MotionWriter (one evaluation of the rig per frame), as GENERATED keys: the limbs
    play the motion in IK. The limbs must be in FK meanwhile. A limb is left alone on the frames where one of its
    IK controls has a user key (its IK pose there is the user's). How far the user's IK pose is from the FK one on
    those frames (Rigify's IK chain is a little shorter) is blended from one to the next, so the IK motion doesn't
    jump there. The GENERATED keys of the IK controls in the range are removed when the writer is made.
    offsets_range: (first, last) frames whose user IK keys the offsets are blended from (default: start to end);
    wider for a single segment, so its offsets are blended as they were when the whole track was generated.
    step() until it returns True."""

    def __init__(self, context, rig, limbs, start, end, offsets_range=None):
        self.rig = rig
        self.limbs = limbs
        self.controls = [snap.ik_control for limb in limbs for snap in limb.ik_snap]
        self.removed = remove_generated_keys(rig, self.controls, start, end)
        keys = user_keys_by_bone(rig, set(self.controls) | {n for limb in limbs for n in limb.ik_controls})
        self.by_frame = {}
        self.keyed = {}  # {limb name: frames where the limb has user IK keys, in the range}
        for limb in limbs:
            names = {s.ik_control for s in limb.ik_snap} | set(limb.ik_controls)
            keyed = set().union(*(keys[name] for name in names))
            low, high = offsets_range or (start, end)
            self.keyed[limb.name] = sorted(f for f in keyed if min(low, start) <= f <= max(high, end))
            for frame in range(start, end + 1):
                if frame not in keyed:
                    self.by_frame.setdefault(frame, []).append(limb)
        self.frames = sorted(self.by_frame)
        self.corrections = None  # {frame: {control: matrix}}, from the offsets on the keyed frames (first step)
        self.done = 0
        self._previous = {}
        self._chunk = 2
        written = [snap.ik_control for limb in limbs for snap in limb.ik_snap if snap.mode != core_profile.IK_REST]
        pose_bones = rig.pose.bones
        # Probed with the REST controls at rest, as they are while writing
        self.model, self.model_problem = probe_rig_model(
            context, rig, written, ik_read_bones(rig, limbs),
            [name for name in written if not all(pose_bones[name].lock_location)],
            prepare=lambda: set_rest_controls(rig, limbs),
            frames=checked_frames(self.frames, {f for frames in self.keyed.values() for f in frames}))

    def _measure_offsets(self, context):
        """The offsets of the user's IK pose on the keyed frames, blended on the frames to write"""
        scene = context.scene
        original_frame = scene.frame_current
        offsets = {}  # {limb name: {frame: {control: matrix}}}
        try:
            for limb in self.limbs:
                for frame in self.keyed[limb.name]:
                    scene.frame_set(frame)
                    offsets.setdefault(limb.name, {})[frame] = ik_offsets(self.rig, [limb], context.view_layer)
        finally:
            scene.frame_set(original_frame)
        self.corrections = {}
        for frame, limbs in self.by_frame.items():
            for limb in limbs:
                measured = offsets.get(limb.name)
                if not measured:
                    continue
                frames = sorted(measured)
                before = max((f for f in frames if f < frame), default=None)
                after = min((f for f in frames if f > frame), default=None)
                if before is None or after is None:  # outside the keyed frames: the nearest offset, held
                    blended = measured[after if before is None else before]
                else:
                    blended = blend_offsets(measured[before], measured[after], (frame - before) / (after - before))
                self.corrections.setdefault(frame, {}).update(blended)

    @property
    def fraction(self):
        return self.done / len(self.frames) if self.frames else 1.0

    @property
    def finished(self):
        return self.done >= len(self.frames)

    def step(self, context, budget=0.1):
        """Snap the next frames, about `budget` seconds of work. Returns True once every frame is done."""
        if not self.finished:
            chunk = self.frames[self.done:self.done + self._chunk]
            begin = time.perf_counter()
            if self.corrections is None:
                self._measure_offsets(context)
            snap_ik_keys(self.rig, {frame: self.by_frame[frame] for frame in chunk}, context.scene,
                         context.view_layer, GENERATED, self._previous, self.corrections, self.model)
            per_frame = (time.perf_counter() - begin) / len(chunk)
            self._chunk = max(1, min(100, int(budget / max(per_frame, 1e-4))))
            self.done += len(chunk)
        if self.finished:
            fix_quaternion_signs(self.rig, self.controls)
            return True
        return False


### The task

# Stages of a GenerationTask
SKELETON = "SKELETON"
GENERATING = "GENERATING"
WRITING = "WRITING"
FINISHED = "FINISHED"

# Share of the progress bar taken by the backend's generation; writing the keys takes the rest
GENERATION_SHARE = 0.8


class GenerationError(Exception):
    pass


class Chunk:
    """One request of a generation and the frames its result is written on.
    write_start / write_end: frames written. request_start: the request's first frame (its origin): the frame
    before write_start for a segment generated after another one, so it starts where that one ended.
    segments: prompt segments generated in one pass by the backend ([] for one prompt).
    context_before / context_after: (first, last) frames of the motion around it sent for the backend to continue
    (a single segment regenerated), or None."""

    def __init__(self, write_start, write_end, request_start, prompt="", seed=None, segments=None,
                 context_before=None, context_after=None):
        self.write_start, self.write_end, self.request_start = write_start, write_end, request_start
        self.prompt, self.seed = prompt, seed
        self.segments = list(segments or [])
        self.context_before, self.context_after = context_before, context_after


def generation_chunks(state, backend, start, end):
    """The Chunks of a character's generation (INTERPOSE_CharacterState): one for a prompt, or for prompt segments with
    a backend generating them in one pass; otherwise one per segment, one after the other, without transition"""
    track = segment_track.read_track(state)
    if not track:
        return [Chunk(start, end, start, state.prompt, state.seed)]
    if len(track) == 1:
        # One segment is one prompt: the same request as without segments (Kimodo's multi-prompt generation gives
        # another motion for the same prompt and seed)
        return [Chunk(start, end, start, track[0].prompt, track[0].seed)]
    if backend.capabilities.prompt_segments:
        return [Chunk(start, end, start, segments=track)]
    return [Chunk(s.start_frame, s.end_frame, s.start_frame - 1 if i > 0 else s.start_frame, s.prompt, s.seed)
            for i, s in enumerate(track)]


def segment_chunk(state, backend, index, fps):
    """The Chunk regenerating one prompt segment of a character (INTERPOSE_CharacterState), and notes about it.
    With a backend continuing the motion around a range, a neighbour already generated is sent as context (as
    many frames as the backend asks, within the neighbour): the segment joins it, the transition being the
    backend's. A neighbour never generated is left out: the segment starts where the character stands on its first
    frame, or ends freely. Otherwise the segment is generated from the previous segment's last frame (as in a track
    generated one segment at a time), without transition."""
    track = segment_track.read_track(state)
    if not 0 <= index < len(track):
        raise ValueError(f"No prompt segment {index + 1} on '{state.id_data.name}'.")
    segment = track[index]
    notes = []
    if not backend.capabilities.motion_context:
        notes.append(f"{backend.label} doesn't continue the motion around a segment: generated from the frame "
                     "before it, without transition (the pose may jump at its boundaries)")
        request_start = segment.start_frame - 1 if index > 0 else segment.start_frame
        return Chunk(segment.start_frame, segment.end_frame, request_start, segment.prompt, segment.seed), notes
    count = backend.context_frame_count(fps)
    before = after = None
    skipped = []
    if index > 0:
        if segment_track.segment_state(state.segments[index - 1]) != 'NEW':
            n = min(count, track[index - 1].frame_count)
            before = (segment.start_frame - n, segment.start_frame - 1)
        else:
            skipped.append(f"segment {index} (before)")
    if index < len(track) - 1:
        if segment_track.segment_state(state.segments[index + 1]) != 'NEW':
            n = min(count, track[index + 1].frame_count)
            after = (segment.end_frame + 1, segment.end_frame + n)
        else:
            skipped.append(f"segment {index + 2} (after)")
    if skipped:
        notes.append(f"Never generated, so not continued: {', '.join(skipped)}")
    return Chunk(segment.start_frame, segment.end_frame, segment.start_frame, segment.prompt, segment.seed,
                 context_before=before, context_after=after), notes


class GenerationTask:
    """One generation for one character. start(), then update() until it returns True.
    Raises ValueError / KeyError / GenerationError with an explicit message."""

    def __init__(self):
        self.rig_name = ""
        self.backend = None
        self.worker = None
        self.job = None
        self.stage = ""
        self.start_frame = self.end_frame = 0
        self.key_frames = []
        self.track_key_frames = []  # the key poses of the whole track (a segment regenerated alone: beyond it too)
        self.rig_profile = None
        self.translation_scale = 1.0
        self.errors = set()
        self.result = None  # (frames written, keys removed) once finished
        self.chunks = []  # the requests (Chunk), generated and written one after the other
        self.chunk_index = 0
        self.segment_count = 0  # prompt segments of the character (0: one prompt)
        self.segment_index = None  # the prompt segment regenerated alone, or None for the whole generation
        self.track_range = None  # (first, last) frames of the track, with a segment regenerated alone
        self._written = [0, 0]  # frames written and keys removed by the chunks already finished
        self.notes = []  # what was done to the rig besides the generated keys (FK snap...)
        self.writer = None
        self.ik_writer = None
        self.switches = []  # the IK/FK switches of the limbs in IK, as the user left them (save_switches)
        self.synced = []  # the limbs in IK snapped back to IK after the generation (they have an IK snap)
        self.read_in_ik = {}  # {key frame: limbs read in IK there} (build_request)
        self.keys_before = None  # generated_keys.snapshot() before the add-on makes user keys (FK snap...)
        self.channels = None  # the rig's transform channels before anything changes it (save_channels)
        self.request = None  # the GenerationRequest sent
        self.ground_map = None  # core.path.GroundMap of the last request (the paths shown in the viewport)
        self.frame_messages = 0  # "frames" messages the backend sent for the last request
        self.measured = {}  # {frame: {bone: world position}} the rig's legs on the frames read (planting)
        self.planted = []  # planting.Planted of each request: the feet planted on the rig
        self.hand_points = {}  # {side: {frame: (2, 3)}} the hands relative to the chest, from each request (fingers)
        self.partial = False
        self.cancel_requested = False
        # The rig was changed before the backend answered (FK snap...): a cancelled generation keeps it
        self.modified = False
        self.started = time.perf_counter()
        self.timings = {}

    @property
    def fraction(self):
        if self.stage == FINISHED:
            return 1.0
        if self.stage == WRITING:
            done, total = self.writer.done, len(self.writer.frames)
            if self.ik_writer is not None:
                done, total = done + self.ik_writer.done, total + len(self.ik_writer.frames)
            local = GENERATION_SHARE + (1.0 - GENERATION_SHARE) * (done / total if total else 1.0)
        elif self.stage == GENERATING and self.job is not None:
            local = GENERATION_SHARE * self.job.fraction
        else:
            local = 0.0
        return (self.chunk_index + local) / max(1, len(self.chunks))

    @property
    def message(self):
        if len(self.chunks) > 1 and self.stage in (GENERATING, WRITING):
            return f"Segment {self.chunk_index + 1}/{len(self.chunks)}: {self._stage_message}"
        return self._stage_message

    @property
    def _stage_message(self):
        if self.stage == SKELETON:
            return f"Starting {self.backend.label}"
        if self.stage == WRITING:
            if self.writer.finished and self.ik_writer is not None:
                return f"Snapping IK {self.ik_writer.done}/{len(self.ik_writer.frames)}"
            return f"Writing keys {self.writer.done}/{len(self.writer.frames)}"
        if self.job is not None and self.job.message:
            return self.job.message
        return "Generating"

    @property
    def cancelled(self):
        return self.job is not None and self.job.state == process.CANCELLED

    def _rig(self):
        rig = bpy.data.objects.get(self.rig_name)
        if rig is None or rig.type != 'ARMATURE':
            raise GenerationError(f"The character '{self.rig_name}' doesn't exist anymore.")
        return rig

    def start(self, context, rig, segment=None):
        """segment: index of the prompt segment to regenerate alone (the rest of the track is left as it is), or
        None for the whole generation"""
        self.rig_name = rig.name
        self.segment_index = segment
        self.channels = save_channels(rig)
        self.backend = active_backend(context)
        self.rig_profile = self._rig_profile(rig)
        self._check_rig(context, rig)
        # Generated keys edited since the last generation are user keys (the handler retypes them as soon as they
        # are edited; this catches what it couldn't see): they may be key poses
        retyped, _restored = generated_keys.retype_edited(rig)
        if retyped:
            self.modified = True
            self.notes.append(f"{retyped} edited Generated keys became Keyframes")
        self.start_frame, self.end_frame, self.key_frames = generation_range(rig, self.rig_profile)
        self.track_key_frames = list(self.key_frames)
        scene = context.scene
        fps = scene.render.fps / scene.render.fps_base
        state = rig.interpose
        self.segment_count = len(state.segments)
        if segment is not None:
            if not self.segment_count:
                raise ValueError(f"'{rig.name}' has no prompt segment to regenerate.")
            chunk, notes = segment_chunk(state, self.backend, segment, fps)
            self.notes += notes
            self.track_range = (self.start_frame, self.end_frame)
            self.start_frame, self.end_frame = chunk.write_start, chunk.write_end
            all_keys = self.key_frames
            self.key_frames = [f for f in all_keys if self.start_frame <= f <= self.end_frame]
            # Without context, a segment after another one is generated from that one's last frame
            from_before = chunk.context_before is not None or chunk.request_start < chunk.write_start
            problem = self.backend.segment_problem(segment_track.read_track(state)[segment], fps, all_keys,
                                                   before=from_before, after=chunk.context_after is not None)
            self.chunks = [chunk]
        elif self.segment_count:
            problem = self.backend.segments_problem(segment_track.read_track(state), fps, self.key_frames)
        else:
            problem = self.backend.range_problem(self.start_frame, self.end_frame, fps, len(self.key_frames))
        if problem:
            raise ValueError(problem)
        if segment is None:
            self.chunks = generation_chunks(state, self.backend, self.start_frame, self.end_frame)
        self.chunk_index = 0
        self._take_corrected_poses_whole(rig)
        snaps, in_ik = limbs_in_ik(rig, self.rig_profile, self.start_frame, self.end_frame, self.key_frames)
        self.partial = self.backend.capabilities.partial_poses
        if self.partial:
            # A partial key pose constrains what was keyed: limbs not keyed there aren't snapped (nor constrained)
            keyed = keyed_roles(rig, self.rig_profile, self.key_frames)
            snaps = {frame: [limb for limb in limbs if limb_keyed(limb, self.rig_profile, keyed[frame])]
                     for frame, limbs in snaps.items()}
            snaps = {frame: limbs for frame, limbs in snaps.items() if limbs}
        from . import model_setup
        self.worker = model_setup.worker_for(context, self.backend)
        # The key poses of the limbs in IK switched to FK while generating are read in IK (build_request)
        self.read_in_ik = {frame: [limb for limb in limbs if limb.ik_snap] for frame, limbs in snaps.items()}
        if in_ik:
            # Before anything else changes the rig: the generated motion is written to the FK controls
            self.switches = save_switches(rig, in_ik)
            self.synced = [limb for limb in in_ik if limb.ik_snap]
            self.keys_before = generated_keys.snapshot(rig)
            snap_limbs_to_fk(context, rig, snaps, in_ik, self.start_frame, self.end_frame)
            # The keys made there are the add-on's: Clear Generated Keys removes them too
            generated_keys.record_added(rig, self.keys_before)
            self.modified = True
            self.notes.append(f"FK snapped to IK on {len(snaps)} key poses ({', '.join(l.name for l in in_ik)})")
            unsynced = [limb.name for limb in in_ik if not limb.ik_snap]
            if unsynced:
                self.notes.append(f"{', '.join(unsynced)} switched to FK: the rig profile has no IK snap for "
                                  "them, so their IK controls can't follow the generated motion")
        elif generated_keys.has_added(rig):
            # The keys the add-on made before may change here (quaternion signs): followed by record_added
            self.keys_before = generated_keys.snapshot(rig)
        model = model_armature(context, rig, self.backend)
        if model is None:
            self.stage = SKELETON
            self.job = self.worker.submit("skeleton")
            self._check_job()
        else:
            self._send_request(context, rig, model)

    def _take_corrected_poses_whole(self, rig):
        """A pose the animator corrected on the generated motion is taken whole (the user's decision): on a key frame
        where they keyed over Generated keys of the body controls, the frame's other Generated keys on them become
        Keyframes (the add-on's: Clear Generated Keys removes them). The model gets the whole pose they saw there,
        and the motion goes exactly through it."""
        curves = bone_fcurves(rig, self.rig_profile.body_controls())
        frames = [frame for frame in generated_keys.keyed_over(rig, curves, self.start_frame, self.end_frame)
                  if frame in self.key_frames]
        if not frames:
            return
        before = generated_keys.snapshot(rig)
        promoted = generated_keys.promote(curves, frames)
        if promoted:
            generated_keys.record_added(rig, before)
            self.modified = True
            plural = "s" if len(frames) > 1 else ""
            self.notes.append(f"The pose{plural} corrected on frame{plural} {', '.join(map(str, frames))} taken "
                              f"whole: {promoted} Generated keys became Keyframes")

    def _check_rig(self, context, rig):
        """The rig check (rig_check.py), once per profile: an error stops the generation before anything changes,
        a warning is reported"""
        from . import rig_check
        from .profile_operators import checked
        problems = checked(rig, self.rig_profile, context.view_layer)
        errors = [p for p in problems if p.level == rig_check.ERROR]
        if errors:
            more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
            raise ValueError(f"The rig check found a problem{more}: {errors[0].message}. See the Rig Setup panel.")
        if problems:
            more = f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""
            self.notes.append(f"Rig check: {problems[0].message}{more}")

    def _rig_profile(self, rig):
        """The rig's profile; an empty one gets the preset matching the armature's bones (saved on the armature
        when it can be edited, used as is on a linked armature). Raises ValueError if none matches."""
        from .profile_operators import apply_detected_profile, describe_source, detect_profile
        armature = rig.data
        if len(armature.interpose_profile.roles) > 0:
            return armature.interpose_profile.to_core()
        source = apply_detected_profile(armature)
        if source:
            self.modified = True
            self.notes.append(f"Rig profile of '{armature.name}': {describe_source(source)}, applied")
            return armature.interpose_profile.to_core()
        detected = detect_profile(armature)
        if detected is not None:
            self.notes.append(f"Rig profile of '{armature.name}' (linked): {describe_source(detected[0])}, used")
            return detected[1]
        raise ValueError(f"The rig profile of '{armature.name}' is empty and its bones weren't recognized: set it "
                         "up in the Rig Setup panel.")

    def _send_request(self, context, rig, model):
        chunk = self.chunks[self.chunk_index]
        start = time.perf_counter()
        key_frames = [f for f in self.key_frames if chunk.request_start <= f <= chunk.write_end]
        keyed = keyed_roles(rig, self.rig_profile, key_frames) if self.partial else None
        state = rig.interpose
        waypoints = path_track.read_waypoints(state)
        self.measured = {}
        request, self.translation_scale, errors, self.ground_map = build_request(
            context, rig, model, self.backend, self.rig_profile, chunk.request_start, chunk.write_end, key_frames,
            chunk.prompt, chunk.seed, keyed, chunk.segments, chunk.context_before, chunk.context_after,
            self.read_in_ik, waypoints, state.path_mode == 'PATH', self._path_lead(chunk),
            self.measured if state.plant_feet else None, planting.measured_bones(self.rig_profile))
        self.request = request
        in_range = [p for p in waypoints if chunk.request_start < p.frame <= chunk.write_end]
        if in_range and not self.backend.capabilities.root_path:
            self.notes.append(f"{self.backend.label} doesn't follow a path: the character's waypoints were ignored")
        if self.ground_map is not None:
            # The roots shown with the path: on the range's first frame and the key poses
            roots = {frame: tuple(self.ground_map.to_ground(pose.root_position).tolist())
                     for frame, pose in request.key_poses.items() if pose.root_position is not None}
            roots[request.start_frame] = tuple(self.ground_map.to_ground(request.origin.root_position).tolist())
            first = self.track_range[0] if self.track_range else self.start_frame
            path_track.record_roots(rig, first, roots, request.key_poses,
                                    merge=self.track_range is not None or self.chunk_index > 0)
        self.timings["key poses"] = self.timings.get("key poses", 0.0) + time.perf_counter() - start
        self.errors |= errors
        self.stage = GENERATING
        self.job = self.worker.submit("generate", request=request.to_dict())
        self._check_job()

    def _path_lead(self, chunk):
        """(first frame, key frames) of the track before a chunk starting after its first frame, for its path
        (build_request), or None"""
        first = self.track_range[0] if self.track_range else self.start_frame
        if chunk.request_start <= first:
            return None
        return first, [f for f in self.track_key_frames if first <= f < chunk.request_start]

    def _known_poses(self, chunk):
        """(fixed, read) for planting.plant_motion: {frame: Pose} of the frames that must not change, and of every
        frame read on the rig, from the request sent"""
        request = self.request
        read = dict(request.key_poses)
        read[request.start_frame] = request.origin
        fixed = {}
        legs = {self.backend.joint_map[role] for role in planting.ROLES + ("toes.L", "toes.R")
                if role in self.backend.joint_map}
        for frame, pose in request.key_poses.items():
            # A partial key pose leaving the legs and the hips free doesn't fix them
            if pose.constrained_joints is None or legs & set(pose.constrained_joints):
                fixed[frame] = pose
        if request.start_frame < chunk.write_start:
            fixed[request.start_frame] = request.origin
        for around in (request.context_before, request.context_after):
            if around is not None:
                for frame, pose in zip(around.frames, around.poses):
                    read[frame] = fixed[frame] = pose
        return fixed, read

    def _check_job(self):
        if self.job.state == process.FAILED:
            raise GenerationError(f"{self.backend.label}: {self.job.error}")

    @property
    def cancellable(self):
        """Writing the keys can't be cancelled: it would leave the range half written"""
        return self.stage in (SKELETON, GENERATING)

    def update(self, context, budget=0.1):
        """Advance the generation. Returns True when it is finished (or cancelled: see `cancelled`).
        budget: seconds of work at most when writing the keys (a few frames per call)."""
        if self.stage == WRITING:
            return self._write(context, budget)
        self.worker.pump()
        if self.job.active:
            return False
        if self.job.state == process.CANCELLED:
            return True
        self._check_job()

        rig = self._rig()
        if self.stage == SKELETON:
            skeleton = Skeleton.from_dict(self.job.result)
            model = model_armature(context, rig, self.backend, skeleton)
            self._send_request(context, rig, model)
            return False

        if self.stage == GENERATING:
            self.timings["generation"] = self.timings.get("generation", 0.0) + self.job.duration
            model = rig.interpose.model_armature
            skeleton = armature_skeleton(model)
            if model is None or skeleton is None:
                raise GenerationError("The model's armature was deleted during the generation.")
            self._write_started = time.perf_counter()
            motion = protocol.motion_from_frames(self.job.frames, skeleton.names)
            # How many "frames" messages the backend sent (several when it streams)
            self.frame_messages = len(self.job.frames)
            self.worker.forget(self.job)
            chunk = self.chunks[self.chunk_index]
            if rig.interpose.plant_feet:
                begin = time.perf_counter()
                planted = planting.plant_motion(motion, rig, model, self.rig_profile, self.backend,
                                                self.translation_scale, (chunk.write_start, chunk.write_end),
                                                self._known_poses(chunk), self.measured)
                self.planted.append(planted)
                if planted.note not in self.notes:
                    self.notes.append(planted.note)
                planting.record_contacts(rig, planted, chunk.write_start, chunk.write_end)
                self.timings["planting"] = self.timings.get("planting", 0.0) + time.perf_counter() - begin
            else:
                planting.record_contacts(rig, None, chunk.write_start, chunk.write_end)
            if self._fingers_follow(rig):
                from . import fingers
                for side, points in fingers.hand_points(model, self.backend, motion,
                                                        fingers.finger_sides(self.rig_profile)).items():
                    known = self.hand_points.setdefault(side, {})
                    for frame, where in points.items():
                        # A request starting on the previous one's last frame: that frame is the previous one's
                        known.setdefault(frame, where)
            if self.ground_map is not None:
                # The generated root's path, shown with the character's path
                frames = [f for f in range(chunk.write_start, chunk.write_end + 1)
                          if motion.start_frame <= f <= motion.end_frame
                          and motion.pose_at(f).root_position is not None]
                if frames:
                    xy = self.ground_map.to_ground([motion.pose_at(f).root_position for f in frames])
                    path_track.record_generated(rig, {f: tuple(p) for f, p in zip(frames, xy.tolist())})
            self.writer = MotionWriter(context, rig, model, self.backend, self.rig_profile, motion,
                                       chunk.write_start, chunk.write_end, self.translation_scale)
            self.ik_writer = None
            if self.synced:
                self.ik_writer = IkSnapWriter(context, rig, self.synced, chunk.write_start, chunk.write_end,
                                              self.track_range)
            self.stage = WRITING
            return False
        return True

    def _write(self, context, budget):
        rig = self._rig()
        if not self.writer.finished or self.ik_writer is None:
            if not self.writer.step(context, budget):
                return False
            self.timings["writing"] = self.timings.get("writing", 0.0) + time.perf_counter() - self._write_started
            if self.ik_writer is not None:
                self._write_started = time.perf_counter()
                return False
        if self.ik_writer is not None:
            if not self.ik_writer.step(context, budget):
                return False
            self.timings["IK snap"] = self.timings.get("IK snap", 0.0) + time.perf_counter() - self._write_started
        self.errors |= self.writer.errors
        self._written[0] += len(self.writer.frames)
        self._written[1] += self.writer.removed
        if self.chunk_index < len(self.chunks) - 1:
            # The next segment starts from this one's last frame, now written
            self.chunk_index += 1
            self._send_request(context, rig, rig.interpose.model_armature)
            return False
        if self.ik_writer is not None:
            restore_switches(rig, [saved for saved in self.switches if saved[0].ik_snap], context.view_layer)
            self.notes.append(f"{', '.join(limb.name for limb in self.synced)}: IK controls snapped to the generated "
                              "motion, back in IK")
        self._write_fingers(context, rig)
        restore_unanimated(rig, self.channels)
        generated_keys.record(rig)
        if self.keys_before is not None:
            # fix_quaternion_signs may have flipped keys the add-on made (same rotations): still the add-on's
            generated_keys.record_added(rig, self.keys_before)
        if self.segment_count:
            segment_track.mark_generated(rig.interpose, self.segment_index)
        elif self.backend.capabilities.prompt and rig.is_editable:
            # The generation becomes the character's first prompt segment, shown in the timeline: its band is
            # edited and regenerated like the others (the user's request)
            from .core import segments as core_segments
            state = rig.interpose
            track = core_segments.append([], self.end_frame - self.start_frame + 1, state.prompt, state.seed,
                                         start_frame=self.start_frame)
            segment_track.write_track(state, track, active=0)
            segment_track.mark_generated(state)
            self.notes.append(f"Prompt segment 1 made from the prompt and frames {self.start_frame}-{self.end_frame}")
        self.result = tuple(self._written)
        self.stage = FINISHED
        return True

    def _fingers_follow(self, rig):
        """Whether the fingers are re-timed on the hands' motion (fingers.follow_hands)"""
        from . import fingers
        return (not self.backend.capabilities.fingers and rig.interpose.fingers_follow_hands
                and bool(fingers.finger_sides(self.rig_profile)))

    def _write_fingers(self, context, rig):
        """The fingers once every request is written (fingers.py): faded into the finger keys when the backend
        generated them, else re-timed on the hands' motion, or left to Blender's interpolation of the finger keys"""
        from . import fingers
        if not fingers.finger_sides(self.rig_profile):
            return
        begin = time.perf_counter()
        scene = context.scene
        fps = scene.render.fps / scene.render.fps_base
        first, last = self.start_frame, self.end_frame
        if self.backend.capabilities.fingers:
            faded = fingers.fade(rig, self.rig_profile, self.backend, fps, first, last)
            if faded:
                self.notes.append(f"The generated fingers fade into the finger keys ({faded} controls)")
        elif self._fingers_follow(rig):
            retimed = fingers.follow_hands(rig, self.rig_profile, self.hand_points, fps, first, last)
            if retimed:
                self.notes.append(f"Fingers follow the hands: {retimed} intervals between finger keys re-timed")
        else:
            fingers.clear(rig, self.rig_profile, first, last)
        self.timings["fingers"] = time.perf_counter() - begin

    def cancel(self):
        if self.cancellable and self.job is not None and self.job.active:
            self.worker.cancel(self.job)

    def abandon(self, context):
        """After a cancelled or failed generation: the limbs switched to FK go back to the switch the user left
        (their IK controls were kept), the channels no F-curve animates to their values."""
        rig = bpy.data.objects.get(self.rig_name)
        if self.switches and rig is not None:
            restore_switches(rig, self.switches, context.view_layer)
            self.switches = []
        if self.channels is not None and rig is not None and rig.type == 'ARMATURE':
            restore_unanimated(rig, self.channels)
            self.channels = None

    def run(self, context, rig, timeout=None, segment=None):
        """Run the whole generation, blocking (scripts, tests). Returns False if it was cancelled."""
        with generated_keys.suspended():
            self.start(context, rig, segment)
            limit = timeout or (self.backend.load_timeout + self.backend.generate_timeout)
            begin = time.perf_counter()
            while not self.update(context, budget=1.0):
                if time.perf_counter() - begin > limit:
                    self.cancel()
                    raise GenerationError(f"{self.backend.label} didn't finish within {limit:.0f} s.")
                time.sleep(0.01)
        return not self.cancelled


# The generation running from the panel, if any (read by the UI for its progress bar)
current_task = None
