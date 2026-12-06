"""The add-on on real rigs other than the Phase 1 Rigify rig (not committed: see tests/fixtures/real_rigs.json).

    blender -b --factory-startup <rig.blend> --python tests/blender/test_rigs.py -- <object> <expected source>
            [<Kimodo venv python.exe>]
    blender -b --factory-startup --python tests/blender/test_rigs.py -- <object> <expected source> [...]
            --fbx <file.fbx>

<expected source>: the preset's name, or "detected" for a skeleton set up by the detection.
--pose <bone>: also turn that control 20 degrees on both key poses (Rigify's hips control, between the control
written for the hips and the bone read: it must not be counted twice).
--roll <bone>: also turn that REST IK control 40 degrees on the first key pose (CloudRig's foot roll): its limb's
IK foot follows the FK pose on the frames written next to it (the roll isn't taken for an offset of the IK foot),
and the key pose stays (an FK control that is an IK control too, CloudRig's FK toe, keeps the user's key).
Checks: chosen as the character, the rig sets itself up; the rig check finds no error; two key poses made with the
rig's own controls (an IK hand moved where the limb is in IK, else the FK controls turned), then Generate
In-betweens with the interpolation backend: the key poses stay (their bones turned as they were, the fingers too, the
hands turned by their palms), the motion goes between them. The fingers: keyed as they are on the key pose before
the last and curled on a new one after the last, the body holding still from the last, they follow the hand
(measured against Blender's interpolation of the same keys). With Kimodo's Python: the prompt alone, 2 s (the file's
keys there removed), the character walks; its feet and palms turn like the model's, its limbs point like the model's.
"""
import math
import os
import sys
import time

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap  # noqa: E402

KEY_FRAMES = (1, 41)


def include(obj):
    """Put the object's collections back in the view layer (a file may exclude them)"""
    def walk(layer_collection):
        if obj.name in layer_collection.collection.objects:
            layer_collection.exclude = False
            layer_collection.hide_viewport = False
            return True
        found = False
        for child in layer_collection.children:
            if walk(child):
                layer_collection.exclude = False
                found = True
        return found
    walk(bpy.context.view_layer.layer_collection)
    obj.hide_set(False)
    obj.hide_viewport = False


def in_ik(rig, limb):
    if not limb.switch_bone or not limb.switch_property:
        return False
    return abs(rig.pose.bones[limb.switch_bone][limb.switch_property] - limb.fk_value) > 0.5


def key_bone(pb, frame):
    from interpose.core.retarget.snap import rotation_data_path
    pb.keyframe_insert(rotation_data_path(pb), frame=frame)
    if not any(pb.lock_location):
        pb.keyframe_insert("location", frame=frame)


def pose_key_poses(rig, profile, extra=()):
    """Two key poses made with the rig's controls, and the `extra` controls turned on both; returns the bones
    keyed"""
    from interpose.core.retarget.snap import set_rotation
    limbs = {limb.name: limb for limb in profile.limbs}
    posed = []   # (pose bone, posed callback)

    def turn(name, euler):
        def apply(pb):
            set_rotation(pb, pb.rotation_mode, pb.matrix_basis.to_quaternion() @ Euler(euler).to_quaternion())
        return name, apply

    def move(name, offset):
        def apply(pb):
            target = pb.matrix.copy()
            target.translation += Vector(offset)
            pb.matrix = target
        return name, apply

    for role, limb_name, euler, offset in (("upper_arm.L", "arm.L", (math.radians(60), 0.0, math.radians(20)), (0.0, -0.25, 0.3)),
                                           ("thigh.R", "leg.R", (math.radians(-40), 0.0, 0.0), (0.0, -0.3, 0.15))):
        limb = limbs.get(limb_name)
        if limb is not None and in_ik(rig, limb):
            follow = next(s for s in limb.ik_snap if s.mode == 'FOLLOW')
            posed.append(move(follow.ik_control, offset))
        else:
            posed.append(turn(profile.binding(role).write_bone, euler))
    for role in ("upper_chest", "spine", "chest"):
        binding = profile.binding(role)
        if binding is not None and binding.write_bone:
            spine = limbs.get("spine")
            if spine is None or not in_ik(rig, spine):
                posed.append(turn(binding.write_bone, (math.radians(20), 0.0, 0.0)))
            break

    scene = bpy.context.scene
    for name in extra:
        pb = rig.pose.bones[name]
        set_rotation(pb, pb.rotation_mode, pb.matrix_basis.to_quaternion() @ Euler((math.radians(20), 0.0, 0.0)).to_quaternion())
        for frame in KEY_FRAMES:
            key_bone(pb, frame)
    for frame in KEY_FRAMES:
        scene.frame_set(frame)
        for name, apply in posed:
            pb = rig.pose.bones[name]
            if frame != KEY_FRAMES[0]:
                apply(pb)
                bpy.context.view_layer.update()
            key_bone(pb, frame)
    return [name for name, _apply in posed] + list(extra)


def roll_key_pose(rig, profile, rolls):
    """Turn each of the `rolls` REST IK controls 40 degrees around X on the first key pose, and key it. Returns
    [(limb, bone its FOLLOW control follows)] for the limbs in IK"""
    from interpose.core.retarget.snap import set_rotation
    scene = bpy.context.scene
    scene.frame_set(KEY_FRAMES[0])
    rolled = []
    for name in rolls:
        limb = next(l for l in profile.limbs if any(s.ik_control == name and s.mode == 'REST' for s in l.ik_snap))
        pb = rig.pose.bones[name]
        set_rotation(pb, pb.rotation_mode, pb.matrix_basis.to_quaternion() @ Euler((math.radians(40), 0.0, 0.0)).to_quaternion())
        key_bone(pb, KEY_FRAMES[0])
        bpy.context.view_layer.update()
        if in_ik(rig, limb):
            follow = next(s for s in limb.ik_snap if s.mode == 'FOLLOW')
            rolled.append((limb, follow.followed_bone))
    return rolled


def ik_fk_gap(rig, limb, bone, frame):
    """How far the bone's head and tail are in IK from where they are in FK on that frame (the switch put back)"""
    scene = bpy.context.scene
    switch = rig.pose.bones[limb.switch_bone]
    value = switch[limb.switch_property]
    points = []
    for fk in (False, True):
        fk_value = round(limb.fk_value) if isinstance(value, int) else limb.fk_value
        switch[limb.switch_property] = fk_value if fk else value
        rig.update_tag()
        scene.frame_set(frame)
        pb = rig.pose.bones[bone]
        points.append((rig.matrix_world @ pb.head, rig.matrix_world @ pb.tail))
    switch[limb.switch_property] = value
    rig.update_tag()
    scene.frame_set(frame)
    return max((points[0][i] - points[1][i]).length for i in range(2))


def finger_curves(rig, profile, side="L"):
    """The F-curves of a hand's finger controls"""
    from interpose import generation
    return generation.bone_fcurves(rig, profile.finger_controls(side))


def curve_values(curves, frames):
    import numpy as np
    return np.array([[fc.evaluate(f) for fc in curves] for f in frames])


def hand_speeds(rig, profile, frames, side="L"):
    """The hand's speed relative to the chest (the first spine role mapped) on consecutive frames, on the rig"""
    import numpy as np
    from interpose.core import fingers as core_fingers
    scene = bpy.context.scene
    chest = next(profile.binding(r).read_bone for r in core_fingers.CHEST_ROLES
                 if profile.binding(r) is not None and profile.binding(r).read_bone)
    hand = profile.binding(f"hand.{side}").read_bone
    points = []
    for frame in frames:
        scene.frame_set(frame)
        local = ((rig.matrix_world @ rig.pose.bones[chest].matrix).inverted()
                 @ (rig.matrix_world @ rig.pose.bones[hand].matrix))
        length = rig.pose.bones[hand].length
        points.append([tuple(local.translation), tuple(local @ Vector((0.0, length, 0.0)))])
    fps = scene.render.fps / scene.render.fps_base
    return core_fingers.hand_speed(np.array(points), fps)


def curl_fingers(rig, profile, start, frame, side="L", degrees=40.0):
    """Key the hand's finger controls as they are on `start` and turned about their X axis on `frame`. Returns the
    controls keyed."""
    from interpose.core.retarget.snap import set_rotation
    from interpose.core.roles import is_finger_role
    scene = bpy.context.scene
    names = [b.write_bone for b in profile.roles if is_finger_role(b.role) and b.role.endswith(f".{side}")
             and b.write_bone]
    scene.frame_set(start)
    for name in names:
        key_bone(rig.pose.bones[name], start)
    scene.frame_set(frame)
    for name in names:
        pb = rig.pose.bones[name]
        set_rotation(pb, pb.rotation_mode,
                     pb.matrix_basis.to_quaternion() @ Euler((math.radians(degrees), 0.0, 0.0)).to_quaternion())
        key_bone(pb, frame)
    return names


def check_fingers(checks, rig, profile):
    """The fingers keyed open on the key pose before the last, curled on a new key pose after the last, where the
    body holds the last one's pose: generated, they move with the hand and settle when it stops"""
    from interpose import generation
    from interpose.core import fingers as core_fingers
    keys = generation.find_key_frames(rig, profile)
    start, held = keys[-2], keys[-1]
    last = 2 * held - start
    for fc in generation.bone_fcurves(rig, profile.body_controls()):
        if any(round(p.co.x) == held and p.type != 'GENERATED' for p in fc.keyframe_points):
            fc.keyframe_points.insert(last, fc.evaluate(held))
    keyed = curl_fingers(rig, profile, start, last)
    frames = list(range(start, last + 1))
    before = curve_values(finger_curves(rig, profile), frames)
    task = generation.GenerationTask()
    checks.check(task.run(bpy.context, rig) and task.end_frame == last,
                 f"fingers: generated to the new key pose ({last}, the body held from {held})")
    after = curve_values(finger_curves(rig, profile), frames)
    speeds = hand_speeds(rig, profile, frames)
    shares = core_fingers.still_share(before, speeds), core_fingers.still_share(after, speeds)
    print(f"FINDING fingers ({len(keyed)} controls keyed): {shares[0]:.1%} of their motion while the hand is still "
          f"with Blender's interpolation, {shares[1]:.1%} following the hand ({task.timings.get('fingers', 0):.2f} s)")
    checks.check(shares[0] > 0.25 and shares[1] < 0.5 * shares[0], "fingers: they follow the hand")


def palm_gaps(rig, profile, model, joint_map, frames, side="L"):
    """[(twist, angle)]: degrees between the rig's palm and the model's on each frame, around the rig's hand (what
    its roll sets) and in all (the hands' directions are the same: the palm's tilt from its bone may differ). Each
    hand's rest palm (the normal from the hand's head to its index's and pinky's knuckles) turned with it, so the
    model's relaxed fingers don't count."""
    from interpose.core.retarget.snap import palm_normal
    scene = bpy.context.scene

    def turned(obj, bones):
        rest = Vector(palm_normal(obj, bones[0], bones[1:]))
        return (obj.matrix_world @ obj.pose.bones[bones[0]].matrix).to_quaternion() @ rest

    gaps = []
    rig_bones = [profile.binding(f"{r}.{side}").read_bone for r in ("hand", "index_1", "pinky_1")]
    model_bones = [joint_map[f"{r}.{side}"] for r in ("hand", "index_1", "pinky_1")]
    for frame in frames:
        scene.frame_set(frame)
        rig_normal, model_normal = turned(rig, rig_bones), turned(model, model_bones)
        axis = (rig.matrix_world @ rig.pose.bones[rig_bones[0]].matrix).to_quaternion() @ Vector((0.0, 1.0, 0.0))
        across = [normal - normal.dot(axis) * axis for normal in (rig_normal, model_normal)]
        gaps.append((math.degrees(across[0].angle(across[1], 0.0)), math.degrees(rig_normal.angle(model_normal, 0.0))))
    return gaps


def limb_gaps(rig, profile, model, joint_map, frames):
    """{role: [degrees]}: between the rig's limb and the model's on each frame, a limb going from its role's head to
    the next role's (the read bones', the joints'), whatever way the bones point (an SMPL skeleton's all point up)"""
    from interpose.core.roles import limb_neighbours
    scene = bpy.context.scene
    limbs = []
    for binding in profile.roles:
        following = limb_neighbours(binding.role)[1]
        after = profile.binding(following) if following else None
        if (binding.offset_mode == 'ROLL' and binding.read_bone and after is not None and after.read_bone
                and binding.role in joint_map and following in joint_map):
            limbs.append((binding.role, (binding.read_bone, after.read_bone),
                          (joint_map[binding.role], joint_map[following])))
    gaps = {role: [] for role, _rig, _model in limbs}

    def direction(obj, bones):
        heads = [obj.matrix_world @ obj.pose.bones[name].head for name in bones]
        return heads[1] - heads[0]
    for frame in frames:
        scene.frame_set(frame)
        for role, rig_bones, model_bones in limbs:
            gaps[role].append(math.degrees(direction(rig, rig_bones).angle(direction(model, model_bones), 0.0)))
    return gaps


def remove_keys(rig, first, last):
    """Remove the rig's keys on frames first to last"""
    from interpose import generation
    bag = generation.channelbag(rig)
    for fcurve in bag.fcurves if bag is not None else ():
        for point in reversed([p for p in fcurve.keyframe_points if first <= round(p.co.x) <= last]):
            fcurve.keyframe_points.remove(point, fast=True)
        fcurve.update()


def read_points(rig, profile, frames, fingers=False):
    """{frame: {read bone: world head}}: the body roles' read bones, or the fingers' (fingers=True)"""
    from interpose.core.roles import is_finger_role
    scene = bpy.context.scene
    names = [b.read_bone for b in profile.roles if b.read_bone and is_finger_role(b.role) == fingers]
    result = {}
    for frame in frames:
        scene.frame_set(frame)
        result[frame] = {n: (rig.matrix_world @ rig.pose.bones[n].head).copy() for n in names}
    return result


def read_turns(rig, profile, frames):
    """{frame: {read bone: world orientation}}: the body roles' read bones"""
    from interpose.core.roles import is_finger_role
    scene = bpy.context.scene
    names = [b.read_bone for b in profile.roles if b.read_bone and not is_finger_role(b.role)]
    result = {}
    for frame in frames:
        scene.frame_set(frame)
        result[frame] = {n: (rig.matrix_world @ rig.pose.bones[n].matrix).to_quaternion() for n in names}
    return result


def turn_deg(a, b):
    """Degrees between two orientations, from the vector part of their difference (its acos(w) reads 0.04 degrees off
    for a difference in the last bit of a float32 w)"""
    d = a.rotation_difference(b)
    return math.degrees(2.0 * math.atan2(Vector((d.x, d.y, d.z)).length, abs(d.w)))


def main():
    args = bootstrap.script_args()
    if "--fbx" in args:
        fbx = args[args.index("--fbx") + 1]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=fbx)
    name, expected = args[0], args[1]
    kimodo_python = args[2] if len(args) > 2 and not args[2].startswith("--") else None
    extra = [args[i + 1] for i, arg in enumerate(args) if arg == "--pose"]
    rolls = [args[i + 1] for i, arg in enumerate(args) if arg == "--roll"]
    checks = bootstrap.Checks(f"test_rigs {name}")
    bootstrap.register_addon()
    bootstrap.set_backend("interpolate", developer=True)
    from interpose import profile_operators, rig_check
    scene, view_layer = bpy.context.scene, bpy.context.view_layer
    rig = bpy.data.objects[name]
    include(rig)
    if rig.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    view_layer.objects.active = rig
    scene.interpose_target = rig
    profile = rig.data.interpose_profile
    want = profile_operators.DETECTED_SOURCE if expected == "detected" else expected
    checks.check(profile.source == want, f"set up when chosen: {profile_operators.source_label(profile.source)}")
    rig_profile = profile.to_core()
    print(f"FINDING {len(rig_profile.roles)} roles, {len(rig_profile.limbs)} IK/FK limbs")

    start = time.perf_counter()
    problems = profile_operators.run_check(rig, rig_profile, view_layer)
    print(f"FINDING rig check: {time.perf_counter() - start:.1f} s")
    for problem in problems:
        print(f"FINDING check {problem.level}: {problem.message}")
    checks.check(not any(p.level == rig_check.ERROR for p in problems), "the rig check finds no error")

    posed = pose_key_poses(rig, rig_profile, extra)
    print(f"FINDING key poses made with {', '.join(posed)}")
    rolled = roll_key_pose(rig, rig_profile, rolls)
    before = read_points(rig, rig_profile, KEY_FRAMES)
    before_turns = read_turns(rig, rig_profile, KEY_FRAMES)
    before_fingers = read_points(rig, rig_profile, KEY_FRAMES, fingers=True)
    halfway = (KEY_FRAMES[0] + KEY_FRAMES[1]) // 2
    scene.frame_set(KEY_FRAMES[0])
    from interpose import generation
    task = generation.GenerationTask()
    start = time.perf_counter()
    ok = task.run(bpy.context, rig)
    checks.check(ok and task.result is not None, f"Generate In-betweens ({time.perf_counter() - start:.1f} s)")
    for note in getattr(task, "notes", []):
        print(f"FINDING note: {note}")
    # The interpolation backend gives no foot contacts: nothing planted, the motion as it is
    planted = task.planted[-1] if task.planted else None
    checks.check(planted is not None and not planted.planted,
                 f"no foot contacts, no planting: {planted.note if planted else 'no planting'}")
    after = read_points(rig, rig_profile, KEY_FRAMES)
    worst = max((after[f][n] - p).length for f in KEY_FRAMES for n, p in before[f].items()) * 100
    print(f"FINDING key poses moved at most {worst:.2f} cm")
    for frame in KEY_FRAMES:
        moved = sorted(((after[frame][n] - p).length * 100, n) for n, p in before[frame].items())[-4:]
        print(f"FINDING frame {frame}: most moved " + ", ".join(f"{n} {d:.2f} cm" for d, n in reversed(moved)))
    checks.below(worst, 1.0, "the key poses stay (cm)")
    # Their bones turn back as they were: a Roll bone's roll measured on the bones' X axes turned the limbs of a rig
    # whose rest pose isn't the model's (the A-pose Mixamo skeleton's forearms 17 degrees, Rigify's 1.9), which the
    # heads don't show
    after_turns = read_turns(rig, rig_profile, KEY_FRAMES)
    turned = max((turn_deg(q, after_turns[f][n]), f, n) for f in KEY_FRAMES for n, q in before_turns[f].items())
    print(f"FINDING the key poses' bones turned {turned[0]:.4f} deg at most ({turned[2]} on frame {turned[1]})")
    checks.below(turned[0], 0.01, "the key poses' bones turn back as they were, worst (deg)")
    # The fingers, not keyed, turn with the hand: they show how far its roll is from the key pose's. Turned by its
    # palm, the hand's roll comes back from the model as it went; measured on the bones' X axes, a rest pose far from
    # the model's (an A-pose) turned it on the key poses (19 degrees on a Mixamo skeleton)
    after_fingers = read_points(rig, rig_profile, KEY_FRAMES, fingers=True)
    moved = [((after_fingers[f][n] - p).length * 100, f, n) for f in KEY_FRAMES for n, p in before_fingers[f].items()]
    if moved:
        distance, frame, bone = max(moved)
        print(f"FINDING the fingers on the key poses moved at most {distance:.2f} cm ({bone} on frame {frame})")
        from interpose.core.roles import PALM_KNUCKLES, SIDES
        palms = all(rig_profile.binding(f"{r}.{side}") is not None and rig_profile.binding(f"{r}.{side}").read_bone
                    for r in PALM_KNUCKLES for side in SIDES)
        if palms:
            checks.below(distance, 0.1, "the fingers on the key poses stay, the hands turned by their palms (cm)")
    hand = rig_profile.binding("hand.L").read_bone
    mid = read_points(rig, rig_profile, [halfway])[halfway][hand]
    a, b = before[KEY_FRAMES[0]][hand], before[KEY_FRAMES[1]][hand]
    print(f"FINDING the left hand halfway: {(mid - a).length * 100:.1f} cm from the first key pose, "
          f"{(mid - b).length * 100:.1f} cm from the second ({(b - a).length * 100:.1f} cm apart)")
    checks.check((mid - a).length > 0.02 and (mid - b).length > 0.02, "the left hand moves between the key poses")

    for limb, followed in rolled:
        gap = ik_fk_gap(rig, limb, followed, KEY_FRAMES[0] + 1)
        print(f"FINDING {limb.name} rolled on frame {KEY_FRAMES[0]}: on the next frame, {followed} in IK "
              f"{gap * 100:.2f} cm from its FK pose")
        checks.below(gap * 100, 1.0, f"{limb.name}: the IK foot follows the FK pose next to a rolled key pose (cm)")

    # The writers' rig model gives the keys Blender's evaluation gives
    # The file is opened again: look the objects up again
    rig = bootstrap.check_rig_model(checks, rig, name)
    scene, view_layer = bpy.context.scene, bpy.context.view_layer

    from interpose.core.roles import is_finger_role
    mapped = [b.role for b in rig_profile.roles if is_finger_role(b.role) and b.read_bone]
    written = [b.role for b in rig_profile.roles if is_finger_role(b.role) and b.write_bone]
    print(f"FINDING fingers: {len(mapped)} finger roles read, {len(written)} written, hand controls "
          f"{sum(len(v) for v in rig_profile.hand_controls.values())}")
    if any(role.endswith(".L") for role in written):
        check_fingers(checks, rig, rig_profile)

    if kimodo_python:
        bootstrap.set_backend("kimodo", python=kimodo_python)
        state = rig.interpose
        state.prompt = "A person walks forward"
        state.range_mode = 'CUSTOM'
        state.range_start, state.range_duration = 100, 60
        # The file's own keys there (the SMPL skeleton's, on every frame) would make every frame a key pose
        remove_keys(rig, 100, 159)
        hips = rig_profile.binding("hips").read_bone
        scene.frame_set(100)
        origin = rig.matrix_world @ rig.pose.bones[hips].head
        task = generation.GenerationTask()
        start = time.perf_counter()
        ok = task.run(bpy.context, rig)
        checks.check(ok and task.result is not None, f"Kimodo, the prompt alone ({time.perf_counter() - start:.1f} s)")
        scene.frame_set(159)
        walked = ((rig.matrix_world @ rig.pose.bones[hips].head) - origin) * Vector((1.0, 1.0, 0.0))
        print(f"FINDING Kimodo: walked {walked.length:.2f} m in 2 s")
        checks.check(walked.length > 0.5, "Kimodo: the character walks")
        # Its feet planted on Kimodo's contacts, whatever the rig's proportions
        # (no contact on the SMPL skeleton, whose root motion doesn't follow: the rig check says so)
        bootstrap.check_feet(checks, rig, task, "Kimodo", require_contacts=False)
        # The feet turn from their rest pose like the model's (on tiptoe when a flat foot control was given the
        # direction of a sloping foot)
        from interpose.backends.kimodo.joints import JOINT_MAP
        model = state.model_armature

        def from_rest(obj, name):
            pb = obj.pose.bones[name]
            return ((obj.matrix_world @ pb.matrix).to_quaternion()
                    @ (obj.matrix_world @ pb.bone.matrix_local).to_quaternion().inverted())
        gaps = []
        for frame in range(100, 160, 3):
            scene.frame_set(frame)
            for side in ("L", "R"):
                foot = rig_profile.binding(f"foot.{side}").read_bone
                gap = from_rest(rig, foot).rotation_difference(from_rest(model, JOINT_MAP[f"foot.{side}"])).angle
                gaps.append(abs(math.degrees(min(gap, 2 * math.pi - gap))))
        mean_gap = sum(gaps) / len(gaps)
        print(f"FINDING Kimodo: the feet turn {mean_gap:.1f} deg away from the model's on average, "
              f"{max(gaps):.1f} at most")
        checks.below(mean_gap, 5.0, "Kimodo: the feet turn like the model's (deg)")

        # The limbs point like the model's, from joint to joint, whatever way the rig's bones point (an SMPL
        # skeleton's all point up: given the model bones' directions, its legs and arms pointed up, 175 degrees off).
        # A bone within pairs.ALONG_LIMB of its limb copies its own axis: the Mixamo FBX's shins, 4 degrees off theirs.
        gaps = limb_gaps(rig, rig_profile, model, JOINT_MAP, range(100, 160, 3))
        for group, roles, limit in (("arms", ("shoulder", "upper_arm", "forearm"), 7.0),
                                    ("legs", ("thigh", "shin"), 7.0)):
            found = [a for role, angles in gaps.items() if role.partition(".")[0] in roles for a in angles]
            if found:
                print(f"FINDING Kimodo: the {group} point {sum(found) / len(found):.2f} deg away from the model's "
                      f"on average, {max(found):.2f} at most")
                checks.below(max(found), limit, f"Kimodo: the {group} point like the model's, worst (deg)")

        # The palms turn like the model's: the hand copies the model hand's direction, and its roll measured at rest
        from interpose.backends.shared.soma import FINGER_JOINT_MAP
        if all(rig_profile.binding(f"{r}.L") is not None and rig_profile.binding(f"{r}.L").read_bone
               for r in ("index_1", "pinky_1")):
            gaps = palm_gaps(rig, rig_profile, model, {**JOINT_MAP, **FINGER_JOINT_MAP}, range(100, 160, 3))
            twists, angles = [g[0] for g in gaps], [g[1] for g in gaps]
            print(f"FINDING Kimodo: the left palm turns {max(twists):.2f} deg away from the model's around the hand "
                  f"at most, {max(angles):.1f} deg in all (tilted differently from its hand)")
            checks.below(max(twists), 1.0, "Kimodo: the palm faces like the model's around the hand, worst (deg)")
    checks.finish()


if __name__ == "__main__":
    main()
