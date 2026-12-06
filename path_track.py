# type: ignore
"""A character's path on the ground in Blender (object.interpose.path_points), read and written as core.path
waypoints, and what is shown with it: its key poses' roots and the path of the generated motion.

Everything is in the character's ground frame (ground_matrix): the rig object's position and turn without its scale,
standing like the rig's body (Z up, meters, z = 0 its ground). The model's armature is placed there when generating
(generation.place_model), so moving or turning the character moves its path, as it moves its generated motion.

Recorded on the character's state (object.interpose) as ID properties, like generated_keys' record (not shown in
the interface):
- ROOTS_PROPERTY: the root on the range's first frame and on the key poses, measured when generating and by Refresh
  (the path is drawn from them; the interface can't evaluate the rig on other frames while drawing).
- GENERATED_PROPERTY: the root's path in the generated motion, recorded when the keys are written.
"""
from mathutils import Matrix, Vector

from .core import path as core_path
from .core.path import Waypoint

ROOTS_PROPERTY = "path_roots"
GENERATED_PROPERTY = "generated_path"

# While True, the update callbacks of the waypoints do nothing (written from code)
_updating = False


class _ProfileView:
    """The bpy rig profile seen as core.profile.RigProfile.binding() (what body_rotation reads), without
    converting it"""

    def __init__(self, profile):
        self.profile = profile

    def binding(self, role_id):
        for binding in self.profile.roles:
            if binding.role == role_id:
                return binding
        return None


def ground_matrix(rig, rig_profile=None):
    """The character's ground frame in world space: the rig object's position and turn (not its scale), turned to
    stand like the rig's body at rest (generation.body_rotation). rig_profile: a core.profile.RigProfile, or None
    for the armature's own."""
    from .generation import body_rotation
    if rig_profile is None:
        rig_profile = _ProfileView(rig.data.interpose_profile)
    rotation = (rig.matrix_world.to_3x3().normalized() @ body_rotation(rig, rig_profile)).to_quaternion()
    return Matrix.LocRotScale(rig.matrix_world.to_translation(), rotation, None)


def root_bone(rig, rig_profile=None):
    """The rig's bone carrying the root motion (the hips role's read bone), or None"""
    binding = (rig_profile or _ProfileView(rig.data.interpose_profile)).binding("hips")
    if binding is None or not binding.read_bone or binding.read_bone not in rig.pose.bones:
        return None
    return binding.read_bone


def on_ground(ground, world_point):
    """(x, y) of a world point in the ground frame"""
    local = ground.inverted() @ Vector(world_point)
    return local.x, local.y


def to_world(ground, xy, z=0.0):
    return ground @ Vector((xy[0], xy[1], z))


### Waypoints

def read_waypoints(state):
    """The character's waypoints (INTERPOSE_CharacterState) as core.path.Waypoint, sorted by frame, one per frame
    (the last one listed wins)"""
    by_frame = {item.frame: Waypoint(item.frame, item.location[0], item.location[1]) for item in state.path_points}
    return [by_frame[f] for f in sorted(by_frame)]


def write_waypoints(state, waypoints, active_frame=None):
    """Make the character's waypoints match a list of core.path.Waypoint (sorted by frame). active_frame: the
    waypoint on that frame becomes the active one (None: the index kept, within the list)."""
    global _updating
    previous, _updating = _updating, True
    try:
        items = state.path_points
        waypoints = sorted(waypoints, key=lambda p: p.frame)
        while len(items) > len(waypoints):
            items.remove(len(items) - 1)
        while len(items) < len(waypoints):
            items.add()
        for item, point in zip(items, waypoints):
            if item.frame != point.frame:
                item.frame = point.frame
            if tuple(item.location) != (point.x, point.y):
                item.location = (point.x, point.y)
        index = state.path_points_active_index
        if active_frame is not None:
            index = next((i for i, p in enumerate(waypoints) if p.frame == active_frame), index)
        index = max(0, min(index, len(waypoints) - 1))
        if state.path_points_active_index != index:
            state.path_points_active_index = index
    finally:
        _updating = previous
    tag_redraw()


def update_point(item, _context):
    """A waypoint edited in the panel: the list stays sorted by frame, one waypoint per frame (the edited one
    replaces another one on its frame)"""
    if _updating:
        return
    state = item.id_data.interpose
    edited = item.frame
    points = [Waypoint(i.frame, i.location[0], i.location[1]) for i in state.path_points if i != item]
    points = [p for p in points if p.frame != edited] + [Waypoint(edited, item.location[0], item.location[1])]
    write_waypoints(state, points, active_frame=edited)


def update_redraw(_self, _context):
    tag_redraw()


def waypoints_signature(state, start, end):
    """The waypoints on frames start to end as text, for the prompt segments' generated state ("" without any)"""
    return ";".join(f"{p.frame}:{p.x:.4f},{p.y:.4f}" for p in read_waypoints(state) if start <= p.frame <= end)


### What is drawn with the path

def _read_frames(state, name):
    data = state.get(name)
    if data is None:
        return {}
    frames, xy = list(data.get("frames", ())), list(data.get("xy", ()))
    return {int(f): (float(xy[2 * i]), float(xy[2 * i + 1])) for i, f in enumerate(frames) if 2 * i + 1 < len(xy)}


def _write_frames(state, name, positions, extra=None):
    frames = sorted(positions)
    data = {"frames": frames, "xy": [float(v) for f in frames for v in positions[f]]}
    data.update(extra or {})
    state[name] = data


def recorded_roots(state):
    """(start frame or None, {key frame: (x, y)}, {frame: (x, y)} of every frame measured) recorded on the
    character"""
    data = state.get(ROOTS_PROPERTY)
    positions = _read_frames(state, ROOTS_PROPERTY)
    if data is None:
        return None, {}, positions
    keys = {int(f) for f in data.get("keys", ())}
    start = data.get("start")
    return (int(start) if start is not None else None), {f: p for f, p in positions.items() if f in keys}, positions


def record_roots(rig, start, positions, key_frames, merge=False):
    """Record the root's ground positions {frame: (x, y)} on the range's first frame (start) and on the key poses.
    merge: added to those recorded (a segment regenerated alone, the next request of a track), else replacing them."""
    keys = {int(f) for f in key_frames}
    if merge:
        _start, old_keys, old_positions = recorded_roots(rig.interpose)
        old_positions.update(positions)
        positions = old_positions
        keys |= set(old_keys)
    _write_frames(rig.interpose, ROOTS_PROPERTY, positions, {"start": int(start), "keys": sorted(keys)})
    tag_redraw()


def generated_path(state):
    """{frame: (x, y)} of the root in the generated motion, as recorded on the character"""
    return _read_frames(state, GENERATED_PROPERTY)


def record_generated(rig, positions):
    """The root's ground positions {frame: (x, y)} in a generated motion: they replace those recorded on the same
    frames (a segment regenerated alone keeps the rest)"""
    merged = generated_path(rig.interpose)
    merged.update(positions)
    _write_frames(rig.interpose, GENERATED_PROPERTY, merged)
    tag_redraw()


def clear_generated(rig):
    """Forget the generated root's path (Clear Generated Keys)"""
    if GENERATED_PROPERTY in rig.interpose:
        del rig.interpose[GENERATED_PROPERTY]
    tag_redraw()


def measure_roots(context, rig, start, key_frames, rig_profile=None):
    """{frame: (x, y)} of the rig's root on the ground on the range's first frame and on the key poses, measured on
    the rig (each frame evaluated). Empty without a root bone."""
    bone = root_bone(rig, rig_profile)
    if bone is None:
        return {}
    scene = context.scene
    ground = ground_matrix(rig, rig_profile)
    original = scene.frame_current
    positions = {}
    try:
        for frame in sorted(set(key_frames) | {start}):
            scene.frame_set(frame)
            positions[frame] = on_ground(ground, rig.matrix_world @ rig.pose.bones[bone].head)
    finally:
        scene.frame_set(original)
    return positions


def root_control(rig, rig_profile=None):
    """The rig's root control: the top of the hierarchy above the hips' control (Rigify's root, Auto-Rig Pro's
    c_traj...), the bone the animator moves to place the whole character. None when the hips' control has no parent
    (a skeleton: its hips are moved directly) or the profile has no hips."""
    binding = (rig_profile or _ProfileView(rig.data.interpose_profile)).binding("hips")
    name = (binding.write_bone or binding.read_bone) if binding is not None else ""
    if not name or name not in rig.data.bones:
        return None
    start, seen = name, set()
    while name is not None and name not in seen:
        seen.add(name)
        top, name = name, _parent_of(rig, name)
    return top if top != start else None


def _parent_of(rig, name):
    """The bone a bone follows: its parent, else the main target in the rig of its parenting constraint (Rigify's
    parent switches are Armature constraints: its torso follows the root through MCH-torso.parent), or None"""
    bone = rig.data.bones[name]
    if bone.parent is not None:
        return bone.parent.name
    for constraint in rig.pose.bones[name].constraints:
        if not constraint.enabled or constraint.influence <= 0.0:
            continue
        if constraint.type == 'ARMATURE':
            targets = [t for t in constraint.targets if t.target == rig and t.subtarget in rig.data.bones]
            if targets:
                return max(targets, key=lambda t: t.weight).subtarget
        elif constraint.type == 'CHILD_OF' and constraint.target == rig and constraint.subtarget in rig.data.bones:
            return constraint.subtarget
    return None


def root_key_waypoints(context, rig, rig_profile, skip=()):
    """Waypoints (core.path.Waypoint) on the frames where the rig's root control has a user key, but those in
    `skip` (the key poses, already on the path): where the root control puts the hips there, the body at rest
    relative to it (the animator's placement, whatever the pose or a generated motion does). Raises ValueError
    without a root control, or without keys on it."""
    from .generation import user_key_frames
    control = root_control(rig, rig_profile)
    hips = root_bone(rig, rig_profile)
    if control is None or hips is None:
        raise ValueError(f"'{rig.name}' has no root control above its hips (a skeleton's hips are moved directly: "
                         "they are on the path at its key poses).")
    frames = [f for f in user_key_frames(rig, [control]) if f not in set(skip)]
    if not frames:
        raise ValueError(f"The root control '{control}' of '{rig.name}' has no key outside the key poses: key it "
                         "where the character should be.")
    scene = context.scene
    ground = ground_matrix(rig, rig_profile)
    # The hips' rest head in the root control's rest space: carried by the control as it moves
    rest = rig.data.bones[control].matrix_local.inverted() @ rig.data.bones[hips].head_local
    original = scene.frame_current
    points = []
    try:
        for frame in frames:
            scene.frame_set(frame)
            placed = rig.matrix_world @ (rig.pose.bones[control].matrix @ rest)
            points.append(Waypoint(frame, *on_ground(ground, placed)))
    finally:
        scene.frame_set(original)
    return points


def refresh_roots(context, rig):
    """Measure and record the root on the range's first frame and the key poses (Refresh, and the Edit Path tool)"""
    from .generation import generation_range
    from .segment_operators import character_profile
    rig_profile = character_profile(rig)
    if rig_profile is None:
        return False
    try:
        start, _end, key_frames = generation_range(rig, rig_profile)
    except (KeyError, ValueError):
        return False
    positions = measure_roots(context, rig, start, key_frames, rig_profile)
    if not positions:
        return False
    record_roots(rig, start, positions, key_frames)
    return True


def display_anchors(state):
    """(anchors (core.path.path_anchors) or None, waypoints) of the path as it will be followed: through the
    recorded start and key poses (recorded_roots), or from the first waypoint when the start isn't recorded"""
    waypoints = read_waypoints(state)
    if not waypoints:
        return None, waypoints
    start, keys, positions = recorded_roots(state)
    if start is None or start not in positions or start >= waypoints[-1].frame:
        start, start_position = waypoints[0].frame, (waypoints[0].x, waypoints[0].y)
        keys = {f: p for f, p in keys.items() if f > start}
    else:
        start_position = positions[start]
    return core_path.path_anchors(waypoints, start, start_position, waypoints[-1].frame, keys), waypoints


def display_path(state, fps=None):
    """The path as it will be followed, for drawing: (frames, positions (n, 2)) through its anchors
    (display_anchors); None without a waypoint"""
    anchors, waypoints = display_anchors(state)
    if not waypoints:
        return None
    if anchors is None:
        return [waypoints[0].frame], [(waypoints[0].x, waypoints[0].y)]
    return core_path.dense_path(anchors)


def path_conflicts(state, fps):
    """The waypoints the character can't reach from the key pose next to them, or from where it starts
    (core.path.Conflict): the key pose wins, the path hooks through it. Messages for the interface."""
    anchors, waypoints = display_anchors(state)
    _start, keys, _positions = recorded_roots(state)
    messages = []
    for c in core_path.anchor_conflicts(anchors, [p.frame for p in waypoints], fps):
        what = f"the key pose on frame {c.other}" if c.other in keys else f"where the character is on frame {c.other}"
        messages.append(f"The waypoint on frame {c.waypoint} is {c.distance:.2f} m from {what}: {c.speed:.0f} m/s "
                        "to go from one to the other. The key pose wins: move the waypoint, or its frame.")
    return messages


def tag_redraw():
    from .segment_track import tag_redraw as redraw
    redraw()
