"""Shared helpers for the headless Blender tests.

Each test runs in its own Blender process, always with --factory-startup (your Blender may already load the
repository as an extension), for example:
    blender -b --factory-startup [file.blend] --python tests/blender/test_panel.py -- [args]

The add-on is imported from this repository as the package "interpose", whatever the folder is called.
"""
import importlib.util
import json
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FIXTURES = os.path.join(REPO, "tests", "fixtures")
PRESETS = os.path.join(REPO, "presets")

# Spike outputs (not committed). Override with the INTERPOSE_SPIKES environment variable,
# pointing to a folder holding phase0/out and phase1/out.
SPIKES = os.environ.get("INTERPOSE_SPIKES", os.path.join(REPO, "spikes"))
PHASE0_OUT = os.path.join(SPIKES, "phase0", "out")
PHASE1_OUT = os.path.join(SPIKES, "phase1", "out")


def script_args():
    """Arguments after "--" on the Blender command line"""
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def register_addon():
    """Import the add-on from the repository as "interpose" and register it. Returns the package."""
    if "interpose" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "interpose", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO])
        package = importlib.util.module_from_spec(spec)
        sys.modules["interpose"] = package
        spec.loader.exec_module(package)
    package = sys.modules["interpose"]
    if not hasattr(bpy.types.Object, "interpose"):
        package.register()
    # The add-on isn't enabled through Blender here: give it an entry so its preferences exist
    if bpy.context.preferences.addons.get("interpose") is None:
        bpy.context.preferences.addons.new().module = "interpose"
    return package


def set_backend(backend_id, developer=False, python=None, **settings):
    """Choose the active backend in the add-on preferences, and set its settings. python: the model's existing
    environment (its Python executable), instead of one installed by the add-on; "managed": the one the add-on
    installed, in the models' folder given by the INTERPOSE_MODELS_FOLDER environment variable (else the default)."""
    prefs = bpy.context.preferences.addons["interpose"].preferences
    prefs.developer = developer
    prefs.backend = backend_id
    if python == "managed":
        getattr(prefs, f"setup_{backend_id}").environment = 'MANAGED'
        prefs.models_folder = os.environ.get("INTERPOSE_MODELS_FOLDER", "")
    elif python is not None:
        setup = getattr(prefs, f"setup_{backend_id}")
        setup.environment = 'EXISTING'
        setup.python = python
    backend_settings = getattr(prefs, f"settings_{backend_id}", None)
    for name, value in settings.items():
        setattr(backend_settings, name, value)
    return prefs


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def soma_fixture():
    """(role -> SOMA joint map, root joint) of the Kimodo backend"""
    from interpose.backends.kimodo.joints import JOINT_MAP, ROOT_JOINT
    return dict(JOINT_MAP), ROOT_JOINT


def rigify_profile():
    from interpose.core.profile import RigProfile
    return RigProfile.from_dict(load_json(os.path.join(PRESETS, "rigify_human.json")))


def require(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing test input: {path}\nRun the spike commands (spikes/*/README.md) or set INTERPOSE_SPIKES.")
    return path


def bone_direction(arm, name):
    return ((arm.matrix_world @ arm.pose.bones[name].matrix).to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()


def angle_deg(a, b):
    return math.degrees(a.angle(b, 0.0))


class Checks:
    """Collects test results; exits with code 1 at the end if one failed."""

    def __init__(self, name):
        self.name = name
        self.failures = []
        self.count = 0

    def check(self, condition, message):
        self.count += 1
        status = "ok  " if condition else "FAIL"
        print(f"[{status}] {message}")
        if not condition:
            self.failures.append(message)

    def close(self, value, expected, tolerance, message):
        self.check(abs(value - expected) <= tolerance, f"{message}: {value:.4f} (expected {expected:.4f} ± {tolerance})")

    def below(self, value, limit, message):
        self.check(value <= limit, f"{message}: {value:.4f} (limit {limit})")

    def finish(self):
        print(f"{self.name}: {self.count - len(self.failures)}/{self.count} checks passed")
        if self.failures:
            print(f"{self.name}: FAILED")
            sys.stdout.flush()
            os._exit(1)
        print(f"{self.name}: OK")
        sys.stdout.flush()


### A small test scene: two armatures with different rest poses and an animated source

SOURCE_BONES = [
    # name, head, tail, roll (degrees), parent
    ("Hips", (0.0, 0.0, 1.0), (0.0, 0.0, 1.1), 0.0, None),
    ("Spine", (0.0, 0.0, 1.1), (0.0, 0.0, 1.4), 0.0, "Hips"),
    ("Arm.L", (0.1, 0.0, 1.35), (0.4, 0.0, 1.35), 0.0, "Spine"),
    ("Forearm.L", (0.4, 0.0, 1.35), (0.7, 0.0, 1.35), 0.0, "Arm.L"),
    ("Leg.L", (0.1, 0.0, 1.0), (0.1, 0.0, 0.5), 0.0, "Hips"),
    ("Shin.L", (0.1, 0.0, 0.5), (0.1, 0.0, 0.05), 0.0, "Leg.L"),
]
# Bigger, arms sloping down (A-pose), other rolls, other names
TARGET_BONES = [
    ("hips", (0.0, 0.0, 1.2), (0.0, 0.05, 1.35), 30.0, None),
    ("spine", (0.0, 0.05, 1.35), (0.0, 0.0, 1.7), -20.0, "hips"),
    ("arm.L", (0.12, 0.0, 1.65), (0.4, 0.0, 1.4), 45.0, "spine"),
    ("forearm.L", (0.4, 0.0, 1.4), (0.68, 0.02, 1.15), 90.0, "arm.L"),
    ("leg.L", (0.12, 0.0, 1.2), (0.12, 0.02, 0.6), 10.0, "hips"),
    ("shin.L", (0.12, 0.02, 0.6), (0.12, 0.0, 0.06), -35.0, "leg.L"),
]


def make_armature(name, bones, location=(0.0, 0.0, 0.0)):
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    for bone_name, head, tail, roll, parent in bones:
        eb = data.edit_bones.new(bone_name)
        eb.head, eb.tail, eb.roll = head, tail, math.radians(roll)
        if parent:
            eb.parent = data.edit_bones[parent]
            eb.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return obj


def animate_source(source, frames=range(1, 11)):
    """Some motion on every bone of the source, and the hips moving forward"""
    from mathutils import Euler
    for frame in frames:
        t = (frame - 1) / 9.0
        for i, pb in enumerate(source.pose.bones):
            pb.rotation_quaternion = Euler((0.6 * t * (1 + i % 2), 0.3 * t * (i % 3 - 1), 0.4 * t), 'XYZ').to_quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=frame)
        hips = source.pose.bones["Hips"]
        hips.location = (0.0, 0.5 * t, 0.1 * t)
        hips.keyframe_insert("location", frame=frame)


def make_test_scene():
    """New empty scene with SRC (animated, frames 1-10) and TGT next to it. Returns (source, target)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 10
    source = make_armature("SRC", SOURCE_BONES)
    target = make_armature("TGT", TARGET_BONES, location=(2.0, 0.0, 0.0))
    animate_source(source)
    return source, target


### The rig model (core/retarget/rig_model.py) against Blender's evaluation

def rig_keys(rig):
    """{(data path, index, frame): value} of every key of the rig's action"""
    from interpose import generation
    bag = generation.channelbag(rig)
    keys = {}
    if bag is None:
        return keys
    for fcurve in bag.fcurves:
        for point in fcurve.keyframe_points:
            keys[(fcurve.data_path, fcurve.array_index, round(point.co.x, 3))] = point.co.y
    return keys


def _foot_bank(rig, bone_name, toes_name=None):
    """How far a foot's read bone is rolled on its side from its rest (deg): its crosswise axis on the ground at rest
    (across its heading: towards the toes' head, an SMPL foot bone pointing up; else along the bone), tilted out of
    level"""
    from mathutils import Vector
    import math
    rotation = rig.matrix_world.to_3x3().normalized()
    rest = rotation @ rig.data.bones[bone_name].matrix_local.to_3x3()
    turn = (rotation @ rig.pose.bones[bone_name].matrix.to_3x3()) @ rest.inverted()
    forward = rest @ Vector((0.0, 1.0, 0.0))
    if toes_name is not None:
        bones = rig.data.bones
        forward = rotation @ (bones[toes_name].head_local - bones[bone_name].head_local)
    crosswise = Vector((forward.x, forward.y, 0.0)).cross(Vector((0.0, 0.0, 1.0))).normalized()
    return math.degrees(math.asin(max(-1.0, min(1.0, (turn @ crosswise).z))))


def feet_on_contacts(rig, task, frames=None):
    """How the rig's feet stay on the ground during the contacts the last generation planted (task.planted):
    {"slide": the largest step of a planted point (cm per frame): of an ankle while its heel is down, of a ball of the
    foot while only its toes are and where the heel lifts or comes down (the foot turns around it), "drift": how far
    a planted point went from where it was planted at most (cm; it slides only towards a key pose where the foot is
    elsewhere), "sink": how far an ankle or a ball of the foot went below its rest height at most (cm), "roll": how
    far a foot rolled on its side during a contact at most (deg: one edge of the sole going into the ground),
    "hover": how far above its rest height a planted point stays during a whole contact at most (cm: the lowest it
    gets in the contact; a foot put on the ground gets there), "steps": contact steps measured}. frames: the frames
    to look at (default: those written)."""
    profile = rig.data.interpose_profile.to_core()
    planted = task.planted[-1]
    scene = bpy.context.scene
    if frames is None:
        frames = range(task.start_frame, task.end_frame + 1)
    frames = list(frames)
    bones = {}
    for side in ("L", "R"):
        for role, key in (("foot", "heel"), ("toes", "toe")):
            binding = profile.binding(f"{role}.{side}")
            if binding is not None and binding.read_bone:
                bones[(side, key)] = binding.read_bone
    rest = {k: (rig.matrix_world @ rig.data.bones[name].head_local).z for k, name in bones.items()}
    where = {k: [] for k in bones}
    banks = {side: [] for side in ("L", "R") if (side, "heel") in bones}
    original = scene.frame_current
    # In the model armature's space, where the model's joints are given
    to_model = rig.interpose.model_armature.matrix_world.inverted()
    for frame in frames:
        scene.frame_set(frame)
        for k, name in bones.items():
            where[k].append(to_model @ rig.matrix_world @ rig.pose.bones[name].head)
        for side in banks:
            banks[side].append(_foot_bank(rig, bones[(side, "heel")], bones.get((side, "toe"))))
    scene.frame_set(original)
    slide = sink = drift = roll = hover = 0.0
    steps = 0
    to_world = rig.interpose.model_armature.matrix_world
    for side, bank in banks.items():
        kinds = planted.points.get(side, {})
        run = []
        for i, frame in enumerate(frames + [None]):
            if frame in kinds:
                run.append(bank[i])
            elif run:
                roll = max(roll, max(run) - min(run))
                run = []
    for (side, key), points in where.items():
        sink = max(sink, max(rest[(side, key)] - (to_world @ p).z for p in points) * 100)
    for side in ("L", "R"):
        kinds = {frame: kind for frame, (kind, _where) in planted.points.get(side, {}).items()}
        run = []
        for i, frame in enumerate(frames + [None]):
            if frame in kinds and (side, "heel") in where:
                key = "toe" if kinds[frame] == "toe" and (side, "toe") in where else "heel"
                run.append((to_world @ where[(side, key)][i]).z - rest[(side, key)])
            elif run:
                hover = max(hover, min(run) * 100)
                run = []
    for side in ("L", "R"):
        # The point planted on each frame in contact: "heel" (the ankle) or "toe" (the ball of the foot)
        kinds = {frame: kind for frame, (kind, _where) in planted.points.get(side, {}).items()}
        ankle, ball = where.get((side, "heel")), where.get((side, "toe"))
        if ankle is None:
            continue
        since = None
        for i in range(1, len(frames)):
            a, b = frames[i - 1], frames[i]
            if a not in kinds or b not in kinds:
                since = None
                continue
            # The ankle between two frames with the heel down, else the ball of the foot
            points = ankle if (kinds[a] == kinds[b] == "heel" or ball is None) else ball
            steps += 1
            slide = max(slide, (points[i] - points[i - 1]).length * 100)
            if since is None or since[0] is not points:
                since = (points, i - 1)
            drift = max(drift, (points[i] - since[0][since[1]]).length * 100)
    return {"slide": slide, "drift": drift, "sink": sink, "roll": roll, "hover": hover, "steps": steps}


def check_feet(checks, rig, task, label, slide=1.0, sink=1.0, roll=1.0, hover=0.5, frames=None,
               require_contacts=True):
    """The feet planted by the last generation: they hold during the contacts (cm per frame), don't roll on their side
    (deg), are on the ground during each contact (cm above their rest height at the lowest) and don't go through it
    (cm below their rest height). require_contacts: off, a motion the model gives no contact in is only reported."""
    planted = task.planted[-1] if task.planted else None
    checks.check(planted is not None and planted.planted,
                 f"{label}: {planted.note if planted is not None else 'no planting'}")
    if planted is None or not planted.planted:
        return None
    feet = feet_on_contacts(rig, task, frames)
    print(f"FINDING {label}: during {feet['steps']} contact steps the planted points move {feet['slide']:.3f} cm "
          f"per frame at most, {feet['drift']:.2f} cm from where they were planted at most, {feet['sink']:.2f} cm "
          f"below their rest height at most, {feet['hover']:.2f} cm above the ground through a whole contact at "
          f"most, the feet roll {feet['roll']:.2f} deg at most; prediction "
          f"{planted.prediction * 100:.2f} cm from the rig")
    if not feet["steps"] and not require_contacts:
        print(f"FINDING {label}: the model gives no foot contact in this motion")
        return feet
    checks.check(feet["steps"] > 0, f"{label}: the feet have contacts")
    checks.below(feet["slide"], slide, f"{label}: the feet stay planted, the heel lifting or coming down too "
                 f"(cm per frame)")
    checks.below(feet["roll"], roll, f"{label}: the feet don't roll on their side during a contact (deg)")
    checks.below(feet["sink"], sink, f"{label}: the feet don't go through the ground (cm)")
    checks.below(feet["hover"], hover, f"{label}: the feet are on the ground during each contact (cm above it)")
    # Drawn in the viewport: on each contact frame, the bright ring under the planted heel or ball of the foot
    from interpose import contact_draw, path_track
    profile = rig.data.interpose_profile.to_core()
    ground = path_track.ground_matrix(rig)
    scene = bpy.context.scene
    original = scene.frame_current
    worst, shown = 0.0, 0
    for frame in range(task.start_frame, task.end_frame + 1, 3):
        layout = contact_draw.contact_layout(rig, frame)
        if not layout.active:
            continue
        scene.frame_set(frame)
        for contact in layout.active:
            role = "foot" if contact.kind == "heel" else "toes"
            bone = profile.binding(f"{role}.{contact.side}").read_bone
            foot = ground.inverted() @ (rig.matrix_world @ rig.pose.bones[bone].head)
            center = ground.inverted() @ contact.center
            worst = max(worst, (foot.xy - center.xy).length * 100)
            shown += 1
    scene.frame_set(original)
    checks.check(shown > 0, f"{label}: contacts drawn under the feet ({shown} on every third frame)")
    checks.below(worst, 0.5, f"{label}: the contacts drawn under the planted points (cm)")
    return feet


def check_rig_model(checks, rig, label, expect_model=True):
    """Generate In-betweens with the rig model, then again from the same file through Blender's evaluation (the
    writers' old way): the keys must be the same. The file is saved to a temporary copy and opened again (a
    generation changes what the next one starts from): the objects must be looked up again afterwards. Returns
    the rig of the file opened again, with the second generation's keys."""
    import tempfile
    from interpose import generation
    name = rig.name
    copy = os.path.join(tempfile.mkdtemp(prefix="interpose_"), "before.blend")
    bpy.ops.wm.save_as_mainfile(filepath=copy, copy=True)

    def generate(use_model):
        generation.USE_RIG_MODEL = use_model
        try:
            task = generation.GenerationTask()
            ok = task.run(bpy.context, bpy.data.objects[name])
        finally:
            generation.USE_RIG_MODEL = True
        how = "with the rig model" if use_model else "through Blender's evaluation"
        checks.check(ok and task.result is not None, f"{label}: generated {how}")
        return task, rig_keys(bpy.data.objects[name])

    # Both from the file as saved (what Blender keeps in memory besides, the rig check done once, is left out)
    bpy.ops.wm.open_mainfile(filepath=copy)
    task, fast = generate(True)
    if expect_model:
        for writer in (task.writer, task.ik_writer):
            if writer is None:
                continue
            updates = writer.model.updates if writer.model is not None else None
            checks.check(writer.model is not None, f"{label}: {type(writer).__name__} uses the rig model "
                                                   f"({writer.model_problem or f'{updates} scene updates per frame'})")
    bpy.ops.wm.open_mainfile(filepath=copy)
    reference, slow = generate(False)

    def timing(t):
        return ", ".join(f"{part} {seconds:.2f} s" for part, seconds in t.timings.items()
                         if part in ("writing", "IK snap"))
    print(f"FINDING {label}: with the rig model {timing(task)}; through Blender's evaluation {timing(reference)}")
    checks.check(set(fast) == set(slow), f"{label}: the same keys ({len(set(fast) ^ set(slow))} differ: "
                                         f"{sorted(set(fast) ^ set(slow))[:3]})")
    common = set(fast) & set(slow)
    worst = max((abs(fast[k] - slow[k]), k) for k in common) if common else (0.0, None)
    print(f"FINDING {label}: worst key difference {worst[0]:.2e} ({worst[1]})")
    for difference, key in sorted(((abs(fast[k] - slow[k]), k) for k in common), reverse=True)[:12]:
        if difference > 1e-4:
            print(f"   {difference:.2e} {key}: {fast[key]:.5f} with the model, {slow[key]:.5f} without")
    checks.below(worst[0], 1e-4, f"{label}: the rig model writes the same values as Blender's evaluation")
    return bpy.data.objects[name]
