"""The Edit Path tool in the 3D viewport, through simulated events in Blender's interface (not headless).

    BLENDER_USER_RESOURCES=<scratch folder> blender --factory-startup -y --enable-event-simulate
        <rig_keyposes.blend> --python tests/blender/test_path_mouse.py

Opens a window for about half a minute. tests/run_tests.py --gui runs it with its own user folder, so nothing it does
can reach your preferences; --enable-event-simulate makes Blender ignore the real mouse and keyboard meanwhile.
Checks: a click on the ground puts a waypoint on the current frame (or moves the one there), a waypoint dragged,
a drag cancelled with Esc, X on a waypoint, a stroke drawn with Shift, each edit an undo step, the view's navigation
passing through (a middle mouse drag), Edit Path again (the panel's button) and right click leaving the tool.
Simulated keys don't reach Blender's own keymaps (Ctrl+Z or the numpad do nothing, with or without the tool): the
undo steps are checked with the Undo operator.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap  # noqa: E402

checks = bootstrap.Checks("test_path_mouse")
TICK = 0.05


class Ui:
    def __init__(self):
        self.window = bpy.context.window_manager.windows[0]
        self.area = max(self.window.screen.areas, key=lambda a: a.width * a.height)

    @property
    def region(self):
        return next(r for r in self.area.regions if r.type == 'WINDOW')

    @property
    def rv3d(self):
        return self.area.spaces.active.region_3d

    def override(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def screen(self, rig, xy):
        """Window (x, y) of a point on the character's ground"""
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        from interpose import path_track
        point = location_3d_to_region_2d(self.region, self.rv3d,
                                         path_track.to_world(path_track.ground_matrix(rig), xy))
        return self.region.x + point.x, self.region.y + point.y

    def event(self, kind, value, x, y, shift=False, ctrl=False):
        self.window.event_simulate(kind, value, x=int(x), y=int(y), shift=shift, ctrl=ctrl)


def near(point, xy, tolerance=0.03):
    return math.dist((point.x, point.y), xy) < tolerance


def steps():
    ui = Ui()
    scene = bpy.context.scene
    rig = bpy.data.objects["rig"]
    from interpose import path_draw, path_track
    state = rig.interpose
    scene.interpose_target = rig
    bpy.context.view_layer.objects.active = rig
    path_track.write_waypoints(state, [])
    ui.area.ui_type = 'VIEW_3D'
    space = ui.area.spaces.active
    space.show_region_ui = False
    space.show_region_toolbar = False
    yield 0.5
    with ui.override():
        bpy.ops.view3d.view_axis(type='TOP')
    ui.rv3d.view_location = (0.5, -1.0, 0.0)
    ui.rv3d.view_distance = 5.0
    yield 0.5

    def move(x, y, **modifiers):
        ui.event('MOUSEMOVE', 'NOTHING', x, y, **modifiers)
        yield TICK

    def press_release(kind, x, y, **modifiers):
        ui.event(kind, 'PRESS', x, y, **modifiers)
        yield TICK
        ui.event(kind, 'RELEASE', x, y, **modifiers)
        yield TICK

    def click(xy, button='LEFTMOUSE'):
        x, y = ui.screen(rig, xy)
        yield from move(x, y)
        yield from press_release(button, x, y)

    def drag(a, b, shift=False, cancel=False, count=8):
        (x0, y0), (x1, y1) = ui.screen(rig, a), ui.screen(rig, b)
        yield from move(x0, y0, shift=shift)
        ui.event('LEFTMOUSE', 'PRESS', x0, y0, shift=shift)
        yield TICK
        for k in range(1, count + 1):
            yield from move(x0 + (x1 - x0) * k / count, y0 + (y1 - y0) * k / count, shift=shift)
        if cancel:
            yield from press_release('ESC', x1, y1)
        ui.event('LEFTMOUSE', 'RELEASE', x1, y1, shift=shift)
        yield TICK

    # Warm-up (the first simulated events don't reach the editor, and the first view rotation does nothing): a few
    # moves and a middle mouse drag, then the top view again
    for k in range(6):
        yield from move(*ui.screen(rig, (0.1 * k, 0.5)))
    x, y = ui.screen(rig, (1.0, 0.3))
    ui.event('MIDDLEMOUSE', 'PRESS', x, y)
    yield TICK
    for k in range(1, 7):
        yield from move(x + 15 * k, y + 5 * k)
    ui.event('MIDDLEMOUSE', 'RELEASE', x + 90, y + 30)
    yield 0.3
    with ui.override():
        bpy.ops.view3d.view_axis(type='TOP')
    ui.rv3d.view_location = (0.5, -1.0, 0.0)
    ui.rv3d.view_distance = 5.0
    yield 0.3
    space.overlay.show_overlays = False
    with ui.override():
        result = bpy.ops.interpose.path_edit('INVOKE_DEFAULT')
    checks.check(result == {'RUNNING_MODAL'} and path_draw.editing is not None, f"Edit Path started ({result})")
    checks.check(space.overlay.show_overlays, "Edit Path turns the viewport's overlays on")
    yield 0.3

    # Clicks on the ground
    scene.frame_set(30)
    yield from click((0.5, -0.5))
    points = state.path_points
    checks.check(len(points) == 1 and points[0].frame == 30 and near(Vector(points[0].location), (0.5, -0.5)),
                 f"a click puts a waypoint on the current frame ({[(p.frame, tuple(p.location)) for p in points]})")
    scene.frame_set(60)
    yield from click((1.0, -1.0))
    scene.frame_set(30)
    yield from click((0.6, -0.4))
    checks.check([p.frame for p in points] == [30, 60] and near(Vector(points[0].location), (0.6, -0.4)),
                 "a click on a frame with a waypoint moves it")

    # Hover, drag, drag cancelled
    yield from move(*ui.screen(rig, (1.0, -1.0)))
    checks.check(path_draw.editing.get("hover") == 1, f"hover on a waypoint ({path_draw.editing.get('hover')})")
    yield from drag((1.0, -1.0), (1.5, -1.2))
    checks.check([p.frame for p in points] == [30, 60] and near(Vector(points[1].location), (1.5, -1.2)),
                 f"a waypoint dragged, its frame kept ({tuple(points[1].location)})")
    yield from drag((1.5, -1.2), (2.0, 0.0), cancel=True)
    checks.check(near(Vector(points[1].location), (1.5, -1.2)), "a drag cancelled with Esc puts it back")
    checks.check(path_draw.editing is not None, "Esc during a drag keeps the tool")

    # X on a waypoint removes it
    x, y = ui.screen(rig, (0.6, -0.4))
    yield from move(x, y)
    yield from press_release('X', x, y)
    checks.check([p.frame for p in points] == [60], f"X removes the waypoint under the mouse "
                                                    f"({[p.frame for p in points]})")

    # A stroke: from the current frame to the range's end (key poses 1 to 120)
    scene.frame_set(1)
    yield from drag((0.0, 0.0), (0.0, -2.0), shift=True, count=12)
    frames = [p.frame for p in points]
    fps = scene.render.fps / scene.render.fps_base
    step = round(0.5 * fps)
    checks.check(frames[0] == 1 and frames[-1] == 120 and frames[1] - frames[0] == step,
                 f"Shift-drag draws waypoints from the current frame to the range's end, every {step} frames "
                 f"({frames})")
    checks.check(all(abs(p.location[0]) < 0.03 for p in points) and near(Vector(points[-1].location), (0.0, -2.0)),
                 "the stroke's waypoints along it")
    checks.check(path_draw.editing.get("stroke") is None, "the stroke is done")

    # Each edit is an undo step: Undo goes back to before the stroke
    x, y = ui.screen(rig, (1.0, 0.3))
    with ui.override():
        bpy.ops.ed.undo()
    yield 0.3
    rig = bpy.data.objects["rig"]
    frames = [p.frame for p in rig.interpose.path_points]
    checks.check(frames == [60], f"Undo goes back to before the stroke ({frames})")
    checks.check(path_draw.editing is not None, "the tool still runs after Undo")

    # The view's navigation passes through: a middle mouse drag turns the view
    rotation = ui.rv3d.view_rotation.copy()
    yield from move(x, y)
    ui.event('MIDDLEMOUSE', 'PRESS', x, y)
    yield TICK
    for k in range(1, 7):
        yield from move(x + 15 * k, y + 5 * k)
    ui.event('MIDDLEMOUSE', 'RELEASE', x + 90, y + 30)
    yield 0.3
    turned = math.degrees(rotation.rotation_difference(ui.rv3d.view_rotation).angle)
    checks.check(turned > 1.0, f"a middle mouse drag turns the view ({turned:.1f} deg)")
    with ui.override():
        bpy.ops.view3d.view_axis(type='TOP')
    yield 0.3

    # Edit Path again (the panel's button, pressed while the tool runs) finishes it, as Enter does
    with ui.override():
        result = bpy.ops.interpose.path_edit('INVOKE_DEFAULT')
    yield 0.4
    checks.check(result == {'FINISHED'} and path_draw.editing is None, f"Edit Path again finishes the tool ({result})")
    count = len(rig.interpose.path_points)
    yield from click((2.0, 2.0))
    checks.check(len(rig.interpose.path_points) == count, "after it, a click doesn't add a waypoint")
    with ui.override():
        result = bpy.ops.interpose.path_edit('INVOKE_DEFAULT')
    yield 0.3
    checks.check(result == {'RUNNING_MODAL'} and path_draw.editing is not None, "and once more starts it again")

    # Right click leaves the tool
    yield from press_release('RIGHTMOUSE', x, y)
    yield 0.2
    checks.check(path_draw.editing is None, "right click leaves the tool")
    count = len(rig.interpose.path_points)
    yield from click((2.0, 2.0))
    checks.check(len(rig.interpose.path_points) == count, "after it, a click doesn't add a waypoint")


_steps = None


def tick():
    global _steps
    try:
        if _steps is None:
            _steps = steps()
        return next(_steps)
    except StopIteration:
        pass
    except Exception:  # noqa: BLE001 - reported as a failed check
        import traceback
        traceback.print_exc()
        checks.check(False, "the test ran to its end")
    sys.stdout.flush()
    checks.finish()
    bpy.ops.wm.quit_blender()
    return None


def main():
    if bpy.app.background:
        raise SystemExit("test_path_mouse needs Blender's interface (no -b)")
    bootstrap.register_addon()
    bootstrap.set_backend("interpolate", developer=True)
    bpy.app.timers.register(tick, first_interval=1.0)


main()
