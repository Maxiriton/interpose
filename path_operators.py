# type: ignore
"""The character's path edited: waypoints added, removed, cleared from the panel, and the Edit Path tool in the 3D
viewport (click the ground to put a waypoint on the current frame, drag one to move it, Shift-drag to draw a stroke,
X or Delete to remove one), and the path made from the rig's root control's keys. Everything on the panel's
character; its waypoints live on object.interpose (path_track)."""
import bpy
from bpy.props import IntProperty
from bpy.types import Operator
from mathutils import Vector

from . import path_draw, path_track
from .core import path as core_path
from .properties import get_character

# Pixels within which a click picks a waypoint, at UI scale 1
PICK_RADIUS = 12.0
# Pixels the mouse moves before a press becomes a drag
DRAG_THRESHOLD = 4.0


def _editable_character(context):
    rig, state = get_character(context)
    if rig is None or not rig.is_editable:
        return None, None
    return rig, state


def ground_hit(context, rig, mouse, region=None, rv3d=None):
    """(x, y) on the character's ground under a region point, or None"""
    from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
    region = region or context.region
    rv3d = rv3d or context.region_data
    origin = region_2d_to_origin_3d(region, rv3d, mouse)
    direction = region_2d_to_vector_3d(region, rv3d, mouse)
    inverse = path_track.ground_matrix(rig).inverted()
    return core_path.ray_ground(tuple(inverse @ origin), tuple(inverse.to_3x3() @ direction))


def stroke_range(context, rig):
    """(first, last) frames a stroke drawn now spans: from the current frame to the end of the character's range
    (the scene's end when the range is unknown or already passed)"""
    from . import generation
    from .segment_operators import character_profile
    scene = context.scene
    start = scene.frame_current
    end = scene.frame_end
    rig_profile = character_profile(rig)
    if rig_profile is not None:
        try:
            _first, last, _keys = generation.generation_range(rig, rig_profile)
            if last > start:
                end = last
        except ValueError:
            pass
    return start, max(end, start)


class INTERPOSE_OT_PathAdd(Operator):
    """Put a waypoint on the current frame, at the 3D cursor (on the character's ground): the character's root goes
    through it on that frame"""
    bl_idname = "interpose.path_add"
    bl_label = "Add Waypoint"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _editable_character(context)[0] is not None

    def execute(self, context):
        rig, state = _editable_character(context)
        frame = context.scene.frame_current
        x, y = path_track.on_ground(path_track.ground_matrix(rig), context.scene.cursor.location)
        path_track.write_waypoints(state, core_path.set_waypoint(path_track.read_waypoints(state), frame, x, y),
                                   active_frame=frame)
        return {'FINISHED'}


class INTERPOSE_OT_PathRemove(Operator):
    """Remove the active waypoint"""
    bl_idname = "interpose.path_remove"
    bl_label = "Remove Waypoint"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(name="Index", default=-1, description="Waypoint to remove (-1: the active one)",
                       options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        rig, state = _editable_character(context)
        return rig is not None and len(state.path_points) > 0

    def execute(self, context):
        _rig, state = _editable_character(context)
        index = self.index if self.index >= 0 else state.path_points_active_index
        if not 0 <= index < len(state.path_points):
            return {'CANCELLED'}
        state.path_points.remove(index)
        state.path_points_active_index = max(0, min(index, len(state.path_points) - 1))
        path_track.tag_redraw()
        return {'FINISHED'}


class INTERPOSE_OT_PathClear(Operator):
    """Remove every waypoint of the character's path"""
    bl_idname = "interpose.path_clear"
    bl_label = "Clear Path"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig, state = _editable_character(context)
        return rig is not None and len(state.path_points) > 0

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        _rig, state = _editable_character(context)
        path_track.write_waypoints(state, [])
        return {'FINISHED'}


class INTERPOSE_OT_PathFromRoot(Operator):
    """Make the path from the rig's root control (Rigify's root, Auto-Rig Pro's c_traj...): a waypoint on each frame
    where it is keyed (but the key poses, already on the path), where it puts the character's hips. Replaces the
    waypoints between the first and the last of those frames"""
    bl_idname = "interpose.path_from_root"
    bl_label = "Path from Root Keys"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from . import generation
        return _editable_character(context)[0] is not None and generation.current_task is None

    def execute(self, context):
        from . import generation
        from .segment_operators import character_profile
        rig, state = _editable_character(context)
        rig_profile = character_profile(rig)
        if rig_profile is None:
            self.report({'ERROR'}, f"'{rig.name}' isn't set up: see the Rig Setup panel")
            return {'CANCELLED'}
        try:
            key_frames = generation.find_key_frames(rig, rig_profile)
            points = path_track.root_key_waypoints(context, rig, rig_profile, skip=key_frames)
        except (KeyError, ValueError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        first, last = points[0].frame, points[-1].frame
        path_track.write_waypoints(state, core_path.replace_waypoints(path_track.read_waypoints(state), points,
                                                                      first, last), active_frame=last)
        state.show_path = True
        if generation.current_task is None:
            path_track.refresh_roots(context, rig)
        self.report({'INFO'}, f"{len(points)} waypoints from the root control's keys, frames {first}-{last}")
        return {'FINISHED'}


class INTERPOSE_OT_PathRefresh(Operator):
    """Measure the character's root on its range's first frame and on its key poses again: the path is drawn from
    them (it is done when generating and when the Edit Path tool starts)"""
    bl_idname = "interpose.path_refresh"
    bl_label = "Refresh Key Poses"

    @classmethod
    def poll(cls, context):
        from . import generation
        return get_character(context)[0] is not None and generation.current_task is None

    def execute(self, context):
        rig, _state = get_character(context)
        if not path_track.refresh_roots(context, rig):
            self.report({'WARNING'}, f"'{rig.name}' has no range or no root bone to measure")
            return {'CANCELLED'}
        return {'FINISHED'}


class INTERPOSE_OT_PathEdit(Operator):
    """Edit the character's path in the viewport: click the ground to put a waypoint on the current frame (or move
    the one there), drag a waypoint to move it, Shift-drag to draw the path from the current frame to the range's
    end, X or Delete removes the waypoint under the mouse. Esc, Enter, right click or this button again to finish"""
    bl_idname = "interpose.path_edit"
    bl_label = "Edit Path"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'VIEW_3D'
                and _editable_character(context)[0] is not None)

    def invoke(self, context, event):
        from . import generation
        if path_draw.editing is not None:
            # The button again while the tool runs: it finishes, as with Enter (on its next event: a timer's)
            path_draw.editing["finish"] = True
            path_track.tag_redraw()
            return {'FINISHED'}
        rig, state = _editable_character(context)
        region = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        self.rig_name = rig.name
        self.area = context.area
        self.region = region
        self.rv3d = context.space_data.region_3d
        self.press = None  # (mouse, shift) of a press on the ground
        self.drag = None  # (index, frame, the waypoints before) of a waypoint dragged
        self.stroke = None  # ground points of a stroke being drawn
        # The path shown while it is edited: the character's option and the viewport's overlays on
        state.show_path = True
        context.space_data.overlay.show_overlays = True
        if generation.current_task is None:
            path_track.refresh_roots(context, rig)
        path_draw.editing = {"character": rig.name, "hover": None, "stroke": None, "finish": False}
        # Ticks, so a finish asked by the button is seen without waiting for the mouse
        self.timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        self._header(context)
        return {'RUNNING_MODAL'}

    def _header(self, context):
        self.area.header_text_set("Edit Path: click the ground to put a waypoint on the current frame, drag one to "
                                  "move it, Shift-drag to draw, X to remove; Esc, Enter, right click or Edit Path to "
                                  "finish")

    def _rig(self):
        rig = bpy.data.objects.get(self.rig_name)
        return rig if rig is not None and rig.type == 'ARMATURE' else None

    def _mouse(self, event):
        return (event.mouse_x - self.region.x, event.mouse_y - self.region.y)

    def _inside(self, event):
        """The mouse is over the viewport's main region, not over its header, toolbar or sidebar"""
        x, y = event.mouse_x, event.mouse_y
        region = self.region
        if not (region.x <= x < region.x + region.width and region.y <= y < region.y + region.height):
            return False
        for other in self.area.regions:
            if other.type != 'WINDOW' and other.width > 1 and other.height > 1 and \
                    other.x <= x < other.x + other.width and other.y <= y < other.y + other.height:
                return False
        return True

    def _hit(self, context, rig, mouse):
        return ground_hit(context, rig, mouse, self.region, self.rv3d)

    def _hover(self, context, rig, mouse):
        screen = path_draw.waypoints_on_screen(rig, self.region, self.rv3d)
        points = [p if p is not None else (1e9, 1e9) for p in screen]
        return core_path.nearest(points, mouse, PICK_RADIUS * context.preferences.system.ui_scale)

    def _finish(self, context):
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        path_draw.editing = None
        self.area.header_text_set(None)
        path_track.tag_redraw()

    def modal(self, context, event):
        rig = self._rig()
        if rig is None or self.area.type != 'VIEW_3D':
            self._finish(context)
            return {'CANCELLED'}
        if path_draw.editing is None or path_draw.editing.get("finish"):
            self._finish(context)
            return {'FINISHED'}
        state = rig.interpose
        mouse = self._mouse(event)
        busy = self.drag is not None or self.stroke is not None or self.press is not None

        if event.type == 'MOUSEMOVE':
            if self.drag is not None:
                hit = self._hit(context, rig, mouse)
                if hit is not None:
                    index, frame, _before = self.drag
                    path_track.write_waypoints(state, core_path.set_waypoint(path_track.read_waypoints(state),
                                                                             frame, *hit), active_frame=frame)
                return {'RUNNING_MODAL'}
            if self.press is not None:
                start, shift = self.press
                moved = (Vector(mouse) - Vector(start)).length
                if shift and moved > DRAG_THRESHOLD * context.preferences.system.ui_scale:
                    first = self._hit(context, rig, start)
                    self.stroke = [first] if first is not None else []
                    self.press = None
            if self.stroke is not None:
                hit = self._hit(context, rig, mouse)
                if hit is not None:
                    self.stroke.append(hit)
                    ground = path_track.ground_matrix(rig)
                    path_draw.editing["stroke"] = [path_track.to_world(ground, p, path_draw.LIFT)
                                                   for p in self.stroke]
                    path_track.tag_redraw()
                return {'RUNNING_MODAL'}
            if self._inside(event):
                hover = self._hover(context, rig, mouse)
                if hover != path_draw.editing.get("hover"):
                    path_draw.editing["hover"] = hover
                    path_track.tag_redraw()
            return {'PASS_THROUGH'}

        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS' and self._inside(event):
                hover = self._hover(context, rig, mouse)
                if hover is not None:
                    points = path_track.read_waypoints(state)
                    self.drag = (hover, points[hover].frame, points)
                else:
                    self.press = (mouse, event.shift)
                return {'RUNNING_MODAL'}
            if event.value == 'RELEASE' and busy:
                return self._release(context, rig, mouse)
            return {'PASS_THROUGH'}

        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            if busy:
                # Cancel the drag or the stroke
                if self.drag is not None:
                    path_track.write_waypoints(state, self.drag[2])
                self.drag = self.press = self.stroke = None
                path_draw.editing["stroke"] = None
                path_track.tag_redraw()
                return {'RUNNING_MODAL'}
            self._finish(context)
            return {'FINISHED'}

        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS' and not busy:
            self._finish(context)
            return {'FINISHED'}

        if event.type in {'X', 'DEL'} and event.value == 'PRESS' and not busy and self._inside(event):
            hover = self._hover(context, rig, mouse)
            if hover is not None:
                points = path_track.read_waypoints(state)
                del points[hover]
                path_track.write_waypoints(state, points)
                path_draw.editing["hover"] = None
                bpy.ops.ed.undo_push(message="Remove Waypoint")
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}

        return {'RUNNING_MODAL'} if busy else {'PASS_THROUGH'}

    def _release(self, context, rig, mouse):
        state = rig.interpose
        if self.drag is not None:
            self.drag = None
            bpy.ops.ed.undo_push(message="Move Waypoint")
        elif self.stroke is not None:
            stroke, self.stroke = self.stroke, None
            path_draw.editing["stroke"] = None
            start, end = stroke_range(context, rig)
            points = core_path.stroke_waypoints(stroke, start, end, context.scene.render.fps /
                                                context.scene.render.fps_base)
            if points:
                path_track.write_waypoints(state, core_path.replace_waypoints(path_track.read_waypoints(state),
                                                                              points, start, end),
                                           active_frame=points[-1].frame)
                bpy.ops.ed.undo_push(message="Draw Path")
        elif self.press is not None:
            start, _shift = self.press
            self.press = None
            hit = self._hit(context, rig, start)
            if hit is not None:
                frame = context.scene.frame_current
                path_track.write_waypoints(state, core_path.set_waypoint(path_track.read_waypoints(state), frame,
                                                                         *hit), active_frame=frame)
                bpy.ops.ed.undo_push(message="Add Waypoint")
        path_track.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._finish(context)


classes = (
    INTERPOSE_OT_PathAdd,
    INTERPOSE_OT_PathRemove,
    INTERPOSE_OT_PathClear,
    INTERPOSE_OT_PathFromRoot,
    INTERPOSE_OT_PathRefresh,
    INTERPOSE_OT_PathEdit,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
