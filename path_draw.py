# type: ignore
"""The panel's character's path drawn in the 3D viewport, on its ground (path_track.ground_matrix):
- the path it will follow (through the waypoints and the key poses, from where it stands on the range's first frame),
  in orange, and its waypoints with their frame (the active one larger, the one under the mouse in the Edit Path
  tool highlighted);
- the key poses' roots, in blue with their frame, as recorded when generating or by Refresh;
- the root's path in the generated motion, in green, to compare with the path;
- the root on the current frame, in white.
Shown when the character's Show Path is on (the Path panel's header, or the viewport's Overlays popover: its Interpose
section) and the viewport's overlays are.

What is drawn (PathLayout) is computed by path_layout, in world space; drawing only reads it.
"""
from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from . import path_track
from .properties import get_character

# Above the ground, so the lines aren't hidden in a floor at z = 0
LIFT = 0.005
PATH_COLOR = (1.0, 0.55, 0.1, 0.9)
WAYPOINT_COLOR = (1.0, 0.65, 0.2, 1.0)
HOVER_COLOR = (1.0, 1.0, 0.4, 1.0)
KEY_COLOR = (0.35, 0.6, 1.0, 1.0)
GENERATED_COLOR = (0.35, 0.9, 0.45, 0.8)
CURRENT_COLOR = (1.0, 1.0, 1.0, 1.0)
STROKE_COLOR = (1.0, 0.9, 0.3, 0.9)
POINT_SIZE = 9.0
ACTIVE_SIZE = 13.0
KEY_SIZE = 8.0
LINE_WIDTH = 2.5
FONT = 11.0

# The Edit Path tool's state, drawn here: {"character": name, "hover": waypoint index or None, "stroke": [world
# points]} or None
editing = None


@dataclass
class PathLayout:
    path: list = field(default_factory=list)  # world points of the path to follow
    waypoints: list = field(default_factory=list)  # (world point, frame)
    active: int = -1  # index of the active waypoint
    keys: list = field(default_factory=list)  # (world point, frame) of the key poses' roots
    generated: list = field(default_factory=list)  # [world points], one list per run of contiguous frames
    current: object = None  # world point of the root on the current frame, or None


def _runs(positions):
    """{frame: xy} -> [[xy...]] of contiguous frames"""
    runs, last = [], None
    for frame in sorted(positions):
        if last is None or frame != last + 1:
            runs.append([])
        runs[-1].append(positions[frame])
        last = frame
    return [run for run in runs if len(run) > 1]


def path_layout(rig, current_root=None):
    """The PathLayout of a character (its waypoints, recorded roots and generated path, on its ground frame).
    current_root: world position of its root on the current frame, or None."""
    state = rig.interpose
    ground = path_track.ground_matrix(rig)
    layout = PathLayout()

    def world(xy):
        return path_track.to_world(ground, xy, LIFT)

    shown = path_track.display_path(state)
    if shown is not None:
        layout.path = [world(p) for p in list(shown[1])]
    layout.waypoints = [(world((p.x, p.y)), p.frame) for p in path_track.read_waypoints(state)]
    if 0 <= state.path_points_active_index < len(state.path_points):
        active = state.path_points[state.path_points_active_index]
        layout.active = next((i for i, (_w, frame) in enumerate(layout.waypoints) if frame == active.frame), -1)
    _start, keys, _positions = path_track.recorded_roots(state)
    layout.keys = [(world(keys[f]), f) for f in sorted(keys)]
    layout.generated = [[world(p) for p in run] for run in _runs(path_track.generated_path(state))]
    if current_root is not None:
        layout.current = world(path_track.on_ground(ground, current_root))
    return layout


def shown_character(context):
    """The panel's character, if its path is shown: its Show Path option on (the Path panel's header, the viewport's
    Overlays popover), and the viewport's overlays on"""
    space = getattr(context, "space_data", None)
    if space is not None and space.type == 'VIEW_3D' and not space.overlay.show_overlays:
        return None
    rig, state = get_character(context)
    if rig is None or not state.show_path:
        return None
    return rig


class INTERPOSE_PT_PathOverlay(bpy.types.Panel):
    """In the viewport's Overlays popover: the panel's character's path shown or hidden"""
    bl_label = "Interpose"
    bl_idname = "INTERPOSE_PT_path_overlay"
    bl_parent_id = "VIEW3D_PT_overlay"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'

    def draw(self, context):
        layout = self.layout
        layout.active = context.space_data.overlay.show_overlays
        rig, state = get_character(context)
        if rig is None:
            layout.label(text="No character")
            return
        layout.prop(state, "show_path", text="Character Path")
        layout.prop(state, "show_contacts")


### Drawing

def _lines(points, color, width, strip=True):
    import gpu
    from gpu_extras.batch import batch_for_shader
    if len(points) < 2:
        return
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    shader.bind()
    region = bpy.context.region
    shader.uniform_float("viewportSize", (region.width, region.height))
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch_for_shader(shader, 'LINE_STRIP' if strip else 'LINES', {"pos": [tuple(p) for p in points]}).draw(shader)


def _points(points, color, size):
    import gpu
    from gpu_extras.batch import batch_for_shader
    if not points:
        return
    gpu.state.point_size_set(size)
    shader = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, 'POINTS', {"pos": [tuple(p) for p in points]}).draw(shader)


def _current_root(rig):
    bone = path_track.root_bone(rig)
    return rig.matrix_world @ rig.pose.bones[bone].head if bone is not None else None


def draw_view():
    """POST_VIEW: the lines and points"""
    import gpu
    context = bpy.context
    rig = shown_character(context)
    if rig is None:
        return
    layout = path_layout(rig, _current_root(rig))
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    scale = context.preferences.system.ui_scale
    for run in layout.generated:
        _lines(run, GENERATED_COLOR, 1.5 * scale)
    _lines(layout.path, PATH_COLOR, LINE_WIDTH * scale)
    edit = editing if editing is not None and editing.get("character") == rig.name else None
    if edit is not None and edit.get("stroke"):
        _lines(edit["stroke"], STROKE_COLOR, LINE_WIDTH * scale)
    _points([p for p, _f in layout.keys], KEY_COLOR, KEY_SIZE * scale)
    hover = edit.get("hover") if edit is not None else None
    plain = [p for i, (p, _f) in enumerate(layout.waypoints) if i not in (layout.active, hover)]
    _points(plain, WAYPOINT_COLOR, POINT_SIZE * scale)
    if 0 <= layout.active < len(layout.waypoints) and layout.active != hover:
        _points([layout.waypoints[layout.active][0]], WAYPOINT_COLOR, ACTIVE_SIZE * scale)
    if hover is not None and 0 <= hover < len(layout.waypoints):
        _points([layout.waypoints[hover][0]], HOVER_COLOR, ACTIVE_SIZE * scale)
    if layout.current is not None:
        _points([layout.current], CURRENT_COLOR, 6.0 * scale)
    gpu.state.point_size_set(1.0)
    gpu.state.blend_set('NONE')


def draw_labels():
    """POST_PIXEL: the frames of the waypoints and key poses"""
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    context = bpy.context
    rig = shown_character(context)
    if rig is None:
        return
    region, rv3d = context.region, context.region_data
    if rv3d is None:
        return
    layout = path_layout(rig)
    scale = context.preferences.system.ui_scale
    font = 0
    blf.size(font, FONT * scale)
    offset = Vector((8.0, 6.0)) * scale
    for points, color in ((layout.keys, KEY_COLOR), (layout.waypoints, WAYPOINT_COLOR)):
        for point, frame in points:
            screen = location_3d_to_region_2d(region, rv3d, point)
            if screen is None:
                continue
            blf.color(font, *color)
            blf.position(font, screen.x + offset.x, screen.y + offset.y, 0.0)
            blf.draw(font, str(frame))


def waypoints_on_screen(rig, region, rv3d):
    """[(region x, y) or None] of the character's waypoints in a 3D viewport's region, in read_waypoints' order (the
    Edit Path tool's hit test)"""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    layout = path_layout(rig)
    result = []
    for point, _frame in layout.waypoints:
        screen = location_3d_to_region_2d(region, rv3d, point)
        result.append(None if screen is None else (screen.x, screen.y))
    return result


_handlers = []


def register():
    bpy.utils.register_class(INTERPOSE_PT_PathOverlay)
    space = bpy.types.SpaceView3D
    _handlers.append(space.draw_handler_add(draw_view, (), 'WINDOW', 'POST_VIEW'))
    _handlers.append(space.draw_handler_add(draw_labels, (), 'WINDOW', 'POST_PIXEL'))


def unregister():
    for handler in _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    _handlers.clear()
    bpy.utils.unregister_class(INTERPOSE_PT_PathOverlay)
