# type: ignore
"""Where the add-on stores its data (see DESIGN.md, "Where data is stored").

- Armature data: the rig profile (armature.interpose_profile), shared by the objects using that armature.
- Object: the per-character state (object.interpose): prompt, seed, range, prompt segments, path, model armature.
- Scene: only which character the panels and editors work on (scene.interpose_target): the active armature, followed
  by follow_active_armature.

Every property can be edited in a library override (LIBRARY_OVERRIDABLE), and items can be added to the
collections of an override (USE_INSERTION).
"""
import bpy
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import PropertyGroup

from . import path_track, segment_track
from .core import profile as core_profile
from .core.retarget.pairs import IDENTITY_QUATERNION
from .core.roles import ROLES_BY_ID

OVERRIDABLE = {'LIBRARY_OVERRIDABLE'}
OVERRIDABLE_COLLECTION = {'LIBRARY_OVERRIDABLE', 'USE_INSERTION'}

# Stored as integers in the files: never change the numbers
offset_items = [
    ('ROLL', "Roll", "Copy the direction of the source bone and correct the twist around the bone's axis "
                     "(right for limbs)", 0),
    ('REST_OFFSET', "Offset", "Apply the full rotation difference between the two rest poses", 1),
]


def is_armature(_self, obj):
    return obj.type == 'ARMATURE'


def is_scene_armature(scene, obj):
    """An armature linked to this scene (the scene's pointer keeps a deleted object alive, out of every scene)"""
    return obj.type == 'ARMATURE' and scene in obj.users_scene


def is_model_armature(obj):
    """An armature the add-on built for a motion model (core.skeleton_io marks its data)"""
    from .core.skeleton_io import SKELETON_PROPERTY
    return obj.type == 'ARMATURE' and SKELETON_PROPERTY in obj.data


def is_character(scene, obj):
    """An armature of this scene that can be a character: not a motion model's armature"""
    return obj is not None and is_scene_armature(scene, obj) and not is_model_armature(obj)


# Stored as integers in the files: never change the numbers
range_items = [
    ('KEY_POSES', "Key Poses", "From the first key pose to the last one", 0),
    ('CUSTOM', "Custom", "From a start frame, for a given duration: with fewer key poses (or none: the prompt "
                         "alone), or to extend an animation. Key poses outside the range are ignored", 1),
]


def update_range_mode(self, context):
    """A custom range starts on the current frame"""
    if self.range_mode == 'CUSTOM' and context is not None and context.scene is not None:
        self.range_start = context.scene.frame_current


### Per-character state (Object)

class INTERPOSE_PromptSegment(PropertyGroup):
    """One prompt segment of a character's track (segment_track keeps the track contiguous)"""
    prompt: StringProperty(name="Prompt", description="Text describing the motion of this segment",
                           update=segment_track.update_redraw, override=OVERRIDABLE)
    seed: IntProperty(name="Seed", default=0, min=0, update=segment_track.update_redraw,
                      description="Same seed, same key poses and same prompt: same motion", override=OVERRIDABLE)
    frame_start: IntProperty(name="Start", description="First frame of the segment (the previous one ends before it)",
                             update=segment_track.update_start, override=OVERRIDABLE)
    frame_end: IntProperty(name="End", description="Last frame of the segment (the next one starts after it)",
                           update=segment_track.update_end, override=OVERRIDABLE)
    # segment_track.generated_signature() of the segment at its last generation ("" if never generated)
    generated: StringProperty(name="Generated", options={'HIDDEN'}, override=OVERRIDABLE)


# Stored as integers in the files: never change the numbers
path_mode_items = [
    ('PATH', "Path", "Follow the path on every frame: through each waypoint on its frame, along a smooth curve, at a "
                     "steady pace between two of them", 0),
    ('WAYPOINTS', "Waypoints", "Go through each waypoint on its frame, the motion free in between", 1),
]


class INTERPOSE_PathPoint(PropertyGroup):
    """One waypoint of a character's path: where its root is on the ground on a frame, in the character's ground
    frame (path_track.ground_matrix: the character's position and turn, Z up, meters)"""
    frame: IntProperty(name="Frame", description="Frame on which the character is on this waypoint",
                       update=path_track.update_point, override=OVERRIDABLE)
    location: FloatVectorProperty(name="Location", size=2, subtype='TRANSLATION', unit='LENGTH',
                                  description="Where the character's root is on the ground, relative to the "
                                              "character (its object's position and turn)",
                                  update=path_track.update_point, override=OVERRIDABLE)


class INTERPOSE_CharacterState(PropertyGroup):
    """Generation state of one character (its armature object)"""
    # Generation with one prompt (no prompt segments)
    prompt: StringProperty(name="Prompt", description="Text describing the motion to generate",
                           override=OVERRIDABLE)
    seed: IntProperty(name="Seed", default=0, min=0,
                      description="Same seed, same key poses and same prompt: same motion", override=OVERRIDABLE)
    range_mode: EnumProperty(items=range_items, name="Range", default='KEY_POSES', update=update_range_mode,
                             description="Frames to generate", override=OVERRIDABLE)
    range_start: IntProperty(name="Start", default=1, description="First frame of the custom range",
                             override=OVERRIDABLE)
    range_duration: IntProperty(name="Duration", default=120, min=2,
                                description="Number of frames of the custom range", override=OVERRIDABLE)
    # Prompt segments: a track generated as a whole (none: the prompt, seed and range above)
    segments: CollectionProperty(type=INTERPOSE_PromptSegment, name="Prompt Segments",
                                 override=OVERRIDABLE_COLLECTION)
    segments_active_index: IntProperty(name="Active Segment", default=0, min=0,
                                       update=segment_track.update_redraw, override=OVERRIDABLE)
    # The path on the ground (path_track): waypoints sorted by frame, one per frame at most
    path_points: CollectionProperty(type=INTERPOSE_PathPoint, name="Path", override=OVERRIDABLE_COLLECTION)
    path_points_active_index: IntProperty(name="Active Waypoint", default=0, min=0, update=path_track.update_redraw,
                                          override=OVERRIDABLE)
    path_mode: EnumProperty(items=path_mode_items, name="Follow", default='PATH', update=path_track.update_redraw,
                            description="How the motion follows the path", override=OVERRIDABLE)
    show_path: BoolProperty(name="Show Path", default=True, update=path_track.update_redraw,
                            description="Draw the character's path in the 3D viewport, with its key poses and the "
                                        "path of the generated motion", override=OVERRIDABLE)
    plant_feet: BoolProperty(name="Plant Feet", default=True,
                             description="Keep the feet planted while they are on the ground, and never through it: "
                                         "the legs bent and the hips lowered where the rig's proportions differ from "
                                         "the model's", override=OVERRIDABLE)
    fingers_follow_hands: BoolProperty(
        name="Fingers Follow Hands", default=True, override=OVERRIDABLE,
        description="Between the keys of the fingers, time their motion by the generated hands': they change while "
                    "the hand moves and settle when it stops (the rig's finger controls, written as Generated keys). "
                    "Off: Blender's interpolation of the finger keys. Not used with a model generating the fingers")
    show_contacts: BoolProperty(name="Foot Contacts", default=True, update=path_track.update_redraw,
                                description="Draw where the feet are planted in the 3D viewport: a ring at each "
                                            "footprint, brighter under the feet on the ground on the current frame",
                                override=OVERRIDABLE)
    model_armature: PointerProperty(type=bpy.types.Object, name="Model Armature", poll=is_armature,
                                    description="The motion model's skeleton, built by the add-on for this character",
                                    override=OVERRIDABLE)

    @property
    def range_end(self):
        """Last frame of the custom range"""
        return self.range_start + self.range_duration - 1


### Rig profile (Armature data)

class INTERPOSE_Correction(PropertyGroup):
    backend: StringProperty(name="Backend", description="Id of the motion model backend", override=OVERRIDABLE)
    rotation: FloatVectorProperty(name="Rotation", size=4, default=IDENTITY_QUATERNION, override=OVERRIDABLE)


class INTERPOSE_RoleBinding(PropertyGroup):
    """The rig bones playing one humanoid role"""
    role: StringProperty(name="Role", description="Humanoid role id", override=OVERRIDABLE)
    read_bone: StringProperty(
        name="Read", description="Bone whose pose is read (for example the ORG bone of a Rigify rig)",
        override=OVERRIDABLE)
    write_bone: StringProperty(
        name="Write", description="Control that receives the motion (for example the FK control of a Rigify rig). "
                                  "Empty: this role is not written",
        override=OVERRIDABLE)
    offset_mode: EnumProperty(items=offset_items, name="Offset Mode", override=OVERRIDABLE)
    use_translation: BoolProperty(name="Use Translation", description="This role carries the root motion",
                                  override=OVERRIDABLE)
    corrections: CollectionProperty(type=INTERPOSE_Correction, override=OVERRIDABLE_COLLECTION)

    @property
    def label(self):
        role = ROLES_BY_ID.get(self.role)
        return role.label if role else self.role


class INTERPOSE_FkPair(PropertyGroup):
    fk_control: StringProperty(name="FK Control", override=OVERRIDABLE)
    followed_bone: StringProperty(name="Followed Bone", description="Bone whose orientation the FK control takes",
                                  override=OVERRIDABLE)


class INTERPOSE_BoneRef(PropertyGroup):
    bone: StringProperty(name="Bone", override=OVERRIDABLE)


ik_snap_mode_items = (
    (core_profile.IK_FOLLOW, "Follow", "Takes the followed bone's transform, with the offset of their rest poses"),
    (core_profile.IK_POLE, "Pole", "Pole target: placed in the plane of the followed bone and its parent, on the "
                                   "side the joint bends"),
    (core_profile.IK_REST, "Rest", "Reset to its rest pose"),
)


class INTERPOSE_IkSnap(PropertyGroup):
    ik_control: StringProperty(name="IK Control", override=OVERRIDABLE)
    followed_bone: StringProperty(name="Followed Bone", description="Bone the IK control is snapped to",
                                  override=OVERRIDABLE)
    mode: EnumProperty(name="Mode", items=ik_snap_mode_items, default=core_profile.IK_FOLLOW, override=OVERRIDABLE)


class INTERPOSE_LimbSnap(PropertyGroup):
    """How to snap one limb's FK controls to its IK pose and switch it to FK"""
    name: StringProperty(name="Limb", override=OVERRIDABLE)
    switch_bone: StringProperty(name="Switch Bone", description="Bone holding the IK/FK switch property",
                                override=OVERRIDABLE)
    switch_property: StringProperty(name="Switch Property", description="Custom property switching IK/FK",
                                    override=OVERRIDABLE)
    fk_value: FloatProperty(name="FK Value", description="Value of the switch property in FK", default=1.0,
                            override=OVERRIDABLE)
    controls: CollectionProperty(type=INTERPOSE_FkPair, override=OVERRIDABLE_COLLECTION)
    ik_controls: CollectionProperty(type=INTERPOSE_BoneRef, override=OVERRIDABLE_COLLECTION,
                                    description="Controls posing the limb in IK: their keys make key poses")
    ik_snap: CollectionProperty(type=INTERPOSE_IkSnap, override=OVERRIDABLE_COLLECTION,
                                description="How the IK controls are snapped to the generated FK motion, in order")


side_items = (
    ('L', "Left", "The left hand"),
    ('R', "Right", "The right hand"),
)


class INTERPOSE_HandControl(PropertyGroup):
    """A control posing a hand's fingers besides the finger roles' (Rigify's finger masters, Auto-Rig Pro's fist)"""
    bone: StringProperty(name="Control", override=OVERRIDABLE)
    side: EnumProperty(name="Side", items=side_items, default='L', override=OVERRIDABLE)


class INTERPOSE_RigProfile(PropertyGroup):
    """How this armature maps to the humanoid roles"""
    roles: CollectionProperty(type=INTERPOSE_RoleBinding, override=OVERRIDABLE_COLLECTION)
    roles_active_index: IntProperty(default=0, override=OVERRIDABLE)
    limbs: CollectionProperty(type=INTERPOSE_LimbSnap, override=OVERRIDABLE_COLLECTION)
    limbs_active_index: IntProperty(default=0, override=OVERRIDABLE)
    hand_controls: CollectionProperty(type=INTERPOSE_HandControl, override=OVERRIDABLE_COLLECTION,
                                      description="Controls posing the fingers besides the finger roles': their keys "
                                                  "don't make key poses, and they are in-betweened with the fingers")
    hand_controls_active_index: IntProperty(default=0, override=OVERRIDABLE)
    source: StringProperty(name="Preset", description="Preset the profile was loaded from (empty: set up by hand "
                                                      "or imported)", override=OVERRIDABLE)
    use_controls: BoolProperty(
        name="Separate Controls", default=True, override=OVERRIDABLE,
        description="The rig reads one bone per role and writes another, its control (Rigify, Auto-Rig Pro, "
                    "CloudRig...). Off: each role's bone is read and written (a skeleton: Mixamo, a mocap import...)")

    def to_core(self):
        """The profile as a core.profile.RigProfile. Raises ValueError on an invalid profile."""
        result = core_profile.RigProfile()
        for b in self.roles:
            write_bone = b.write_bone if self.use_controls else b.read_bone
            try:
                result.roles.append(core_profile.RoleBinding(
                    role=b.role, read_bone=b.read_bone, write_bone=write_bone, offset_mode=b.offset_mode,
                    use_translation=b.use_translation,
                    corrections={c.backend: tuple(c.rotation) for c in b.corrections},
                ))
            except KeyError as e:
                raise ValueError(str(e.args[0])) from e
        for limb in self.limbs:
            result.limbs.append(core_profile.LimbSnap(
                name=limb.name, switch_bone=limb.switch_bone, switch_property=limb.switch_property,
                fk_value=limb.fk_value,
                controls=[core_profile.FkPair(p.fk_control, p.followed_bone) for p in limb.controls],
                ik_controls=[ref.bone for ref in limb.ik_controls if ref.bone],
                ik_snap=[core_profile.IkSnap(s.ik_control, s.followed_bone, s.mode)
                         for s in limb.ik_snap if s.ik_control],
            ))
        for item in self.hand_controls:
            if item.bone:
                result.hand_controls.setdefault(item.side, []).append(item.bone)
        return result

    def from_core(self, rig_profile):
        """Replace the whole profile with a core.profile.RigProfile"""
        self.roles.clear()
        self.limbs.clear()
        self.hand_controls.clear()
        self.roles_active_index = 0
        self.limbs_active_index = 0
        self.hand_controls_active_index = 0
        self.use_controls = bool(rig_profile.limbs) or any(b.write_bone != b.read_bone for b in rig_profile.roles)
        for b in rig_profile.roles:
            item = self.roles.add()
            item.role = b.role
            item.read_bone = b.read_bone
            item.write_bone = b.write_bone
            item.offset_mode = b.offset_mode
            item.use_translation = b.use_translation
            for backend, q in b.corrections.items():
                correction = item.corrections.add()
                correction.backend = backend
                correction.rotation = q
        for limb in rig_profile.limbs:
            item = self.limbs.add()
            item.name = limb.name
            item.switch_bone = limb.switch_bone
            item.switch_property = limb.switch_property
            item.fk_value = limb.fk_value
            for pair in limb.controls:
                control = item.controls.add()
                control.fk_control = pair.fk_control
                control.followed_bone = pair.followed_bone
            for name in limb.ik_controls:
                item.ik_controls.add().bone = name
            for snap in limb.ik_snap:
                entry = item.ik_snap.add()
                entry.ik_control = snap.ik_control
                entry.followed_bone = snap.followed_bone
                entry.mode = snap.mode
        for side, names in rig_profile.hand_controls.items():
            for name in names:
                item = self.hand_controls.add()
                item.bone = name
                item.side = side


classes = (
    INTERPOSE_PromptSegment,
    INTERPOSE_PathPoint,
    INTERPOSE_CharacterState,
    INTERPOSE_Correction,
    INTERPOSE_RoleBinding,
    INTERPOSE_FkPair,
    INTERPOSE_BoneRef,
    INTERPOSE_IkSnap,
    INTERPOSE_LimbSnap,
    INTERPOSE_HandControl,
    INTERPOSE_RigProfile,
)


def update_target(scene, _context):
    """A character whose rig profile is empty gets the preset matching its bones (Rigify...), or the roles found on
    its skeleton (Mixamo...)"""
    target = scene.interpose_target
    if target is not None and target.type == 'ARMATURE':
        from .profile_operators import apply_detected_profile
        apply_detected_profile(target.data)


def get_character(context):
    """(armature object, its INTERPOSE_CharacterState) for the character the panels and editors work on, or
    (None, None), also when it isn't in the scene anymore (deleted: the pointer alone keeps it alive)"""
    target = context.scene.interpose_target
    if target is None or not is_scene_armature(context.scene, target):
        return None, None
    return target, target.interpose


# The active object the follower saw last (its session_uid): the character changes only when the active object does,
# so a click on another character's band keeps that one until then
_last_active = None


def follow_active_armature(scene, view_layer):
    """The active object, when it changed and is an armature that can be a character, becomes the scene's character"""
    global _last_active
    obj = view_layer.objects.active if view_layer is not None else None
    uid = obj.session_uid if obj is not None else None
    if uid == _last_active:
        return
    _last_active = uid
    if is_character(scene, obj) and scene.interpose_target != obj:
        scene.interpose_target = obj


@persistent
def follow_active_handler(scene, _depsgraph):
    context = bpy.context
    if context.scene == scene:
        follow_active_armature(scene, getattr(context, "view_layer", None))


@persistent
def forget_active(_filepath):
    global _last_active
    _last_active = None


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Armature.interpose_profile = PointerProperty(type=INTERPOSE_RigProfile, override=OVERRIDABLE)
    bpy.types.Object.interpose = PointerProperty(type=INTERPOSE_CharacterState, override=OVERRIDABLE)
    bpy.types.Scene.interpose_target = PointerProperty(
        type=bpy.types.Object, name="Character", poll=is_character, update=update_target,
        description="Character the panels and the editors work on: the active armature. Its state is stored on the "
                    "object itself. An empty rig profile gets the preset matching the armature's bones, if there is "
                    "one")
    if follow_active_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(follow_active_handler)
    if forget_active not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(forget_active)


def unregister():
    if follow_active_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(follow_active_handler)
    if forget_active in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(forget_active)
    del bpy.types.Scene.interpose_target
    del bpy.types.Object.interpose
    del bpy.types.Armature.interpose_profile

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
