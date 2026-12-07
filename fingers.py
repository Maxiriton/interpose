# type: ignore
"""The fingers after a generation, Blender side (see DESIGN.md, "Fingers"; core/fingers.py for the maths).

The hands' motion is measured on the model's motion of each request (`hand_points`). Once every request is written:
- a backend generating the fingers wrote them like the body: near the animator's finger keys they fade into them
  (`fade`);
- otherwise, with the character's Fingers Follow Hands on, the animator's finger curves are re-timed on the hands'
  motion and written as Generated keys between their keys (`follow_hands`);
- otherwise the fingers keep Blender's interpolation of the animator's keys (`clear`: the Generated keys of an
  earlier generation removed).
A hand's finger controls are its finger roles' write controls and the rig profile's hand controls (Rigify's finger
masters and palm, Auto-Rig Pro's fist...), with every F-curve of theirs. User keys are never changed.
"""
import bpy
import numpy as np

from . import planting
from .core import fingers as core_fingers
from .core.roles import SIDES, is_finger_role
from .generation import GENERATED, bone_fcurves, fix_quaternion_signs, remove_generated_keys

_GENERATED_VALUE = bpy.types.Keyframe.bl_rna.properties["type"].enum_items[GENERATED].value
# A curve moving less than this between two keys is held there (its unit's: radians, quaternion components...)
HELD = 1e-5
# Samples of the animator's curves per frame, to find the progress of a pose kept next to the frames written
SAMPLES_PER_FRAME = 4


def finger_sides(rig_profile):
    """{side: finger controls of the hand}, for the sides having some"""
    sides = {}
    for side in SIDES:
        controls = rig_profile.finger_controls(side)
        if controls:
            sides[side] = controls
    return sides


def hand_joints(backend, side):
    """(hand joint, chest joint) of the backend's skeleton for a side, or None"""
    joint_map = backend.joint_map
    chest = next((joint_map[role] for role in core_fingers.CHEST_ROLES if role in joint_map), None)
    hand = joint_map.get(f"hand.{side}")
    return (hand, chest) if hand and chest else None


def hand_points(model, backend, motion, sides):
    """{side: {frame: (2, 3) the hand's head and tail in the chest's frame}} on the frames of the model's motion
    (core.motion.Motion, model armature space), for the given sides"""
    poses = motion.poses
    if not poses or any(pose.root_position is None for pose in poses):
        return {}
    names, parents, rest_heads = planting.model_skeleton(model)
    rotations = {name: np.array([pose.rotations[name] for pose in poses]) for name in poses[0].rotations}
    roots = np.array([pose.root_position for pose in poses])
    bones = model.data.bones
    result = {}
    for side in sides:
        joints = hand_joints(backend, side)
        if joints is None or any(joint not in bones for joint in joints):
            continue
        hand, chest = joints
        points = core_fingers.hand_points(names, parents, rest_heads, rotations, roots, hand, chest,
                                          tuple(bones[hand].tail_local))
        result[side] = {motion.start_frame + i: points[i] for i in range(len(points))}
    return result


### Keys

def _user_frames(fcurve):
    """The frames (sorted ints) of an F-curve's user keys: any type but Generated"""
    points = fcurve.keyframe_points
    count = len(points)
    if count == 0:
        return []
    co = np.empty(2 * count, dtype=np.float32)
    types = np.empty(count, dtype=np.int32)
    points.foreach_get("co", co)
    points.foreach_get("type", types)
    return sorted(set(np.round(co[0::2][types != _GENERATED_VALUE]).astype(int).tolist()))


def _generated_frames(fcurve, first, last):
    """{frame: index of its Generated key} on an F-curve, between first and last"""
    points = fcurve.keyframe_points
    count = len(points)
    if count == 0:
        return {}
    co = np.empty(2 * count, dtype=np.float32)
    types = np.empty(count, dtype=np.int32)
    points.foreach_get("co", co)
    points.foreach_get("type", types)
    frames = np.round(co[0::2]).astype(int)
    return {int(f): i for i, f in enumerate(frames) if types[i] == _GENERATED_VALUE and first <= f <= last}


def add_generated_keys(fcurve, frames, values):
    """Add Generated keys to an F-curve in one go, on frames where it has no key. New keys are Bezier with
    auto-clamped handles, like those inserted from the interface."""
    if not len(frames):
        return
    points = fcurve.keyframe_points
    count = len(points)
    arrays = {}
    for name in ("co", "handle_left", "handle_right"):
        arrays[name] = np.empty(2 * count, dtype=np.float32)
        points.foreach_get(name, arrays[name])
    types = np.empty(count, dtype=np.int32)
    points.foreach_get("type", types)
    new = np.empty(2 * len(frames), dtype=np.float32)
    new[0::2] = frames
    new[1::2] = values
    points.add(len(frames))
    for name, array in arrays.items():
        points.foreach_set(name, np.concatenate((array, new)))
    points.foreach_set("type", np.concatenate((types, np.full(len(frames), _GENERATED_VALUE, dtype=np.int32))))
    fcurve.update()


def _set_values(fcurve, indices, values):
    """Change the values of keys (by index), their handles moved with them"""
    points = fcurve.keyframe_points
    count = len(points)
    arrays = {}
    for name in ("co", "handle_left", "handle_right"):
        arrays[name] = np.empty(2 * count, dtype=np.float32)
        points.foreach_get(name, arrays[name])
    indices = np.asarray(indices, dtype=int)
    delta = np.asarray(values, dtype=np.float32) - arrays["co"][2 * indices + 1]
    for name, array in arrays.items():
        array[2 * indices + 1] += delta
        points.foreach_set(name, array)
    fcurve.update()


class UserCurves:
    """The animator's curves: F-curves with their user keys alone (Generated keys left out), copied into a scratch
    action removed on exit. Their auto handles are computed again without the Generated keys: the curves Blender
    shows with the animator's keys alone."""

    _FLOAT2 = ("co", "handle_left", "handle_right")
    _ENUMS = ("interpolation", "easing", "handle_left_type", "handle_right_type", "type")
    _FLOATS = ("back", "amplitude", "period")

    def __init__(self, fcurves):
        self.sources = list(fcurves)
        self.action = None
        self.curves = []

    def __enter__(self):
        self.action = bpy.data.actions.new("Interpose scratch")
        try:
            strip = self.action.layers.new("Layer").strips.new(type='KEYFRAME')
            bag = strip.channelbag(self.action.slots.new(id_type='OBJECT', name="Scratch"), ensure=True)
            for source in self.sources:
                curve = bag.fcurves.new(source.data_path, index=source.array_index)
                curve.extrapolation = source.extrapolation
                curve.auto_smoothing = source.auto_smoothing
                self._copy_user_keys(source, curve)
                self.curves.append(curve)
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        if self.action is not None:
            bpy.data.actions.remove(self.action)
        self.action = None
        self.curves = []
        return False

    def _copy_user_keys(self, source, curve):
        points = source.keyframe_points
        count = len(points)
        arrays = {}
        for name in self._FLOAT2:
            arrays[name] = np.empty(2 * count, dtype=np.float32)
        for name in self._ENUMS:
            arrays[name] = np.empty(count, dtype=np.int32)
        for name in self._FLOATS:
            arrays[name] = np.empty(count, dtype=np.float32)
        for name, array in arrays.items():
            points.foreach_get(name, array)
        user = arrays["type"] != _GENERATED_VALUE
        kept = int(user.sum())
        if not kept:
            return
        curve.keyframe_points.add(kept)
        for name, array in arrays.items():
            mask = np.repeat(user, 2) if name in self._FLOAT2 else user
            curve.keyframe_points.foreach_set(name, array[mask])
        curve.update()

    def evaluate(self, index, times):
        """(n,) the animator's curve `index` at the given times (frames, maybe fractional)"""
        curve = self.curves[index]
        return np.array([curve.evaluate(float(t)) for t in times])


def _curves(rig, controls):
    """The controls' F-curves the fingers' pass handles: those without modifiers (a Cycles modifier...)"""
    return [fcurve for fcurve in bone_fcurves(rig, controls) if len(fcurve.modifiers) == 0]


def _flat(fcurve):
    """Whether the animator's curve is the same value everywhere: its user keys and their handles at one height"""
    points = fcurve.keyframe_points
    count = len(points)
    if count == 0:
        return True
    arrays = {}
    for name in ("co", "handle_left", "handle_right"):
        arrays[name] = np.empty(2 * count, dtype=np.float32)
        points.foreach_get(name, arrays[name])
    types = np.empty(count, dtype=np.int32)
    points.foreach_get("type", types)
    user = types != _GENERATED_VALUE
    heights = np.concatenate([array[1::2][user] for array in arrays.values()])
    return len(heights) == 0 or float(np.ptp(heights)) <= HELD


def _found_progress(curves, samples, grid, frame, expected):
    """The progress between two keys of the pose the curves have on `frame` (kept: next to the frames written)"""
    values = [fcurve.evaluate(frame) for fcurve in curves]
    return core_fingers.recover_progress(samples, values, grid, expected)


### Fingers following the hands

def follow_hands(rig, rig_profile, points, fps, first, last):
    """Re-time the animator's finger curves on the hands' motion between frames first and last: Generated keys on
    every frame between their keys, those of an earlier generation replaced. Between two keys, a curve follows the
    animator's curve, ahead where the hand moves and slower where it stays still (core.fingers.progress); held curves
    are left alone. A frame next to the range keeps its pose: the progress there is found from it. points: {side:
    {frame: (2, 3)}} (hand_points). Returns how many intervals between finger keys were re-timed."""
    retimed = 0
    for side, controls in finger_sides(rig_profile).items():
        remove_generated_keys(rig, controls, first, last)
        side_points = points.get(side)
        curves = [fcurve for fcurve in _curves(rig, controls) if not _flat(fcurve)]
        if not side_points or not curves:
            continue
        user_keys = [set(_user_frames(fcurve)) for fcurve in curves]
        intervals = core_fingers.key_intervals(set().union(*user_keys), first, last)
        if not intervals:
            continue
        speeds = core_fingers.frame_speeds(side_points, fps)
        written = [{} for _ in curves]  # {frame: value} per curve
        with UserCurves(curves) as user:
            for a, b in intervals:
                # The curves moving between the two keys; held ones (a hold, a Constant interpolation) stay as they are
                held_grid = np.linspace(a, b, SAMPLES_PER_FRAME * (b - a), endpoint=False)
                moving = [i for i in range(len(curves)) if np.ptp(user.evaluate(i, held_grid)) > HELD]
                if not moving:
                    continue
                lo, hi = core_fingers.span(a, b, first, last)
                start, end = 0.0, 1.0
                if lo > a or hi < b:
                    grid = np.linspace(0.0, 1.0, SAMPLES_PER_FRAME * (b - a) + 1)
                    samples = np.stack([user.evaluate(i, a + grid * (b - a)) for i in moving], axis=1)
                    kept = [curves[i] for i in moving]
                    if lo > a:
                        start = _found_progress(kept, samples, grid, lo, (lo - a) / (b - a))
                    if hi < b:
                        end = max(start, _found_progress(kept, samples, grid, hi, (hi - a) / (b - a)))
                frames = np.arange(lo, hi + 1)
                times = a + core_fingers.progress(core_fingers.speeds_on(speeds, frames), start, end) * (b - a)
                inside = (frames >= first) & (frames <= last)
                for i in moving:
                    keep = [(int(f), t) for f, t in zip(frames[inside], times[inside]) if int(f) not in user_keys[i]]
                    values = user.evaluate(i, [t for _f, t in keep])
                    written[i].update(zip((f for f, _t in keep), values.tolist()))
                retimed += 1
        for fcurve, keys in zip(curves, written):
            if keys:
                frames = sorted(keys)
                add_generated_keys(fcurve, frames, [keys[f] for f in frames])
    return retimed


def clear(rig, rig_profile, first, last):
    """Blender's interpolation of the animator's finger keys between first and last: the Generated keys of the finger
    controls removed. Returns how many."""
    return sum(remove_generated_keys(rig, controls, first, last) for controls in finger_sides(rig_profile).values())


### Fingers generated by the model

def _groups(curves):
    """The F-curves by channel: a bone's four quaternion curves together ([curves], True), each other alone"""
    groups = []
    quaternions = {}
    for fcurve in curves:
        if fcurve.data_path.endswith(".rotation_quaternion"):
            quaternions.setdefault(fcurve.data_path, {})[fcurve.array_index] = fcurve
        else:
            groups.append(([fcurve], False))
    for by_index in quaternions.values():
        if len(by_index) == 4:
            groups.append(([by_index[i] for i in range(4)], True))
        else:
            groups.extend(([fcurve], False) for fcurve in by_index.values())
    return groups


def fade(rig, rig_profile, backend, fps, first, last):
    """The fingers a backend generated (Generated keys between first and last) faded into the animator's finger keys:
    each finger control within core.fingers.FADE_TIME of its own user keys. The hand controls (Rigify's masters...)
    keep the animator's curves. Returns how many controls were faded."""
    width = core_fingers.FADE_TIME * fps
    generated = {binding.write_bone for binding in rig_profile.roles
                 if binding.write_bone and is_finger_role(binding.role) and binding.role in backend.joint_map}
    faded = []
    for controls in finger_sides(rig_profile).values():
        remove_generated_keys(rig, [name for name in controls if name not in generated], first, last)
        for bone in controls:
            if bone not in generated:
                continue
            changed = False
            for fcurves, quaternion in _groups(_curves(rig, [bone])):
                keys = sorted(set().union(*(_user_frames(fcurve) for fcurve in fcurves)))
                if not keys:
                    continue
                indices = [_generated_frames(fcurve, first, last) for fcurve in fcurves]
                frames = sorted(set(indices[0]).intersection(*indices[1:]))
                weights = core_fingers.fade_weights(frames, keys, width)
                near = [i for i, weight in enumerate(weights) if weight > 0.0]
                if not near:
                    continue
                frames = [frames[i] for i in near]
                current = np.stack([[fcurve.evaluate(f) for f in frames] for fcurve in fcurves], axis=1)
                with UserCurves(fcurves) as user:
                    target = np.stack([user.evaluate(i, frames) for i in range(len(fcurves))], axis=1)
                values = core_fingers.blend(current, target, weights[near], quaternion)
                for i, fcurve in enumerate(fcurves):
                    _set_values(fcurve, [indices[i][f] for f in frames], values[:, i])
                changed = True
            if changed:
                faded.append(bone)
    fix_quaternion_signs(rig, faded)
    return len(faded)
