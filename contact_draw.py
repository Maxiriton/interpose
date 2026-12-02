# type: ignore
"""Where the panel's character's feet are planted, drawn in the 3D viewport on its ground (path_track.ground_matrix),
from what the last generations recorded (planting.recorded_contacts):
- a faint ring at each footprint of the motion (where a heel or the ball of a foot stays during a contact, its first
  frame's place), so the steps show along the motion;
- a bright ring with a dot under each foot planted on the current frame (under the ankle while the heel is down,
  under the ball of the foot while only the toes are).
The left foot in cyan, the right one in pink; a heel's ring larger than a ball's. Shown when the character's Foot
Contacts option is on (the viewport's Overlays popover, its Interpose section) and the viewport's overlays are.

What is drawn (ContactLayout) is computed by contact_layout, in world space; drawing only reads it.
"""
import math
from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from . import path_track, planting
from .properties import get_character

LIFT = 0.006
COLORS = {"L": (0.25, 0.85, 1.0), "R": (1.0, 0.4, 0.75)}
RADIUS = {"heel": 0.05, "toe": 0.035}
FOOTPRINT_ALPHA = 0.35
ACTIVE_ALPHA = 1.0
SEGMENTS = 24
LINE_WIDTH = 2.0
ACTIVE_WIDTH = 3.0
DOT_SIZE = 7.0


@dataclass
class Contact:
    side: str
    kind: str  # "heel" or "toe"
    center: Vector  # world point on the ground, under the planted point
    ring: list = field(default_factory=list)  # world points of its ring, closed


@dataclass
class ContactLayout:
    footprints: list = field(default_factory=list)  # Contact: the first frame of each run of a planted point
    active: list = field(default_factory=list)  # Contact: under the feet planted on the current frame


def _ring(ground, xy, radius):
    return [path_track.to_world(ground, (xy[0] + radius * math.cos(a), xy[1] + radius * math.sin(a)), LIFT)
            for a in (2.0 * math.pi * i / SEGMENTS for i in range(SEGMENTS + 1))]


def contact_layout(rig, frame):
    """The ContactLayout of a character on a frame, from the contacts recorded on it"""
    ground = path_track.ground_matrix(rig)
    layout = ContactLayout()
    for side, frames in planting.recorded_contacts(rig.interpose).items():
        previous = None
        for f in sorted(frames):
            kind, xyz = frames[f]
            # A footprint where a run of the same planted point starts (a new contact, or the heel lifting)
            if previous is None or f != previous[0] + 1 or kind != previous[1]:
                layout.footprints.append(Contact(side, kind, path_track.to_world(ground, xyz[:2], LIFT),
                                                 _ring(ground, xyz, RADIUS[kind])))
            previous = (f, kind)
        if frame in frames:
            kind, xyz = frames[frame]
            layout.active.append(Contact(side, kind, path_track.to_world(ground, xyz[:2], LIFT),
                                         _ring(ground, xyz, RADIUS[kind] * 1.3)))
    return layout


def shown_character(context):
    """The panel's character, if its contacts are shown: its Foot Contacts option on, and the viewport's overlays"""
    space = getattr(context, "space_data", None)
    if space is not None and space.type == 'VIEW_3D' and not space.overlay.show_overlays:
        return None
    rig, state = get_character(context)
    if rig is None or not state.show_contacts or planting.CONTACTS_PROPERTY not in state:
        return None
    return rig


def draw_view():
    """POST_VIEW: the rings and dots"""
    import gpu
    from .path_draw import _lines, _points
    context = bpy.context
    rig = shown_character(context)
    if rig is None:
        return
    layout = contact_layout(rig, context.scene.frame_current)
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    scale = context.preferences.system.ui_scale
    for contact in layout.footprints:
        _lines(contact.ring, COLORS[contact.side] + (FOOTPRINT_ALPHA,), LINE_WIDTH * scale)
    for contact in layout.active:
        color = COLORS[contact.side] + (ACTIVE_ALPHA,)
        _lines(contact.ring, color, ACTIVE_WIDTH * scale)
        _points([contact.center], color, DOT_SIZE * scale)
    gpu.state.point_size_set(1.0)
    gpu.state.blend_set('NONE')


_handlers = []


def register():
    _handlers.append(bpy.types.SpaceView3D.draw_handler_add(draw_view, (), 'WINDOW', 'POST_VIEW'))


def unregister():
    for handler in _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    _handlers.clear()
