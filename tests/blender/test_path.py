"""The character's path (trajectory control) on the Phase 1 Rigify rig (key poses on frames 1, 61, 120), with the
interpolation backend, which puts its root on the path: the whole chain without GPU.

    blender -b --factory-startup <rig_keyposes.blend> --python tests/blender/test_path.py

Checks: waypoints stored sorted, one per frame; the model placed on the character's ground frame; the rig's root
on the path after generating (dense path and waypoints alone), the character moved and turned; key poses untouched;
the roots and the generated path recorded for drawing; a waypoint edited in a segment makes it modified; Clear
Generated Keys forgets the generated path; a backend without paths says it ignores them; the operators and the
panel.
"""
import dataclasses
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap  # noqa: E402

KEY_FRAMES = [1, 61, 120]
# An L on the ground from where the character stands: 1 m to its side, then 1.5 m forward, the key pose of frame 61
# between them (it is on the path)
WAYPOINTS = [(31, 0.6, -0.1), (90, 1.0, -1.5)]


def root_on_ground(rig, frames):
    """{frame: (x, y)} of the rig's root (its hips read bone) on its ground frame, evaluated"""
    from interpose import path_track
    scene = bpy.context.scene
    bone = path_track.root_bone(rig)
    result = {}
    for frame in frames:
        scene.frame_set(frame)
        result[frame] = path_track.on_ground(path_track.ground_matrix(rig), rig.matrix_world @ rig.pose.bones[bone].head)
    return result


def worst_distance(a, b):
    return max(math.dist(a[f], b[f]) for f in a) * 100


def draw_panel(panel):
    from test_panel import CheckingLayout
    errors = []
    panel.draw(type("Panel", (), {"layout": CheckingLayout(errors)})(), bpy.context)
    return errors


def main():
    checks = bootstrap.Checks("test_path")
    bootstrap.register_addon()
    from interpose import generation, path_draw, path_track, segment_track, ui
    from interpose.core import path as core_path
    from interpose.core.path import Waypoint
    from interpose.preferences import active_backend

    bootstrap.set_backend("interpolate", developer=True)
    scene = bpy.context.scene
    rig = bpy.data.objects["rig"]
    bpy.context.view_layer.objects.active = rig
    scene.interpose_target = rig
    state = rig.interpose
    rig_profile = rig.data.interpose_profile.to_core()
    checks.check(generation.find_key_frames(rig, rig_profile) == KEY_FRAMES, "key poses on frames 1, 61, 120")

    # 1. Stored waypoints: sorted, one per frame
    path_track.write_waypoints(state, [Waypoint(90, 1.0, -1.5), Waypoint(31, 0.6, -0.1)])
    checks.check([p.frame for p in state.path_points] == [31, 90], "waypoints written sorted by frame")
    state.path_points[1].frame = 10
    checks.check([p.frame for p in state.path_points] == [10, 31] and state.path_points_active_index == 0,
                 "a frame edited in the panel: the list sorted again, the edited waypoint active")
    state.path_points[0].frame = 31
    checks.check([p.frame for p in state.path_points] == [31] and tuple(state.path_points[0].location) ==
                 (1.0, -1.5), "a waypoint moved onto another one's frame replaces it")
    path_track.write_waypoints(state, [Waypoint(*w) for w in WAYPOINTS])
    read = path_track.read_waypoints(state)
    checks.check([p.frame for p in read] == [w[0] for w in WAYPOINTS]
                 and all(math.dist((p.x, p.y), w[1:]) < 1e-6 for p, w in zip(read, WAYPOINTS)), "waypoints read back")
    checks.check(state.path_mode == 'PATH' and state.show_path, "dense path and shown by default")
    checks.check(active_backend(bpy.context).capabilities.root_path, "the interpolation backend follows a path")

    # 2. Generate along the path
    key_roots = root_on_ground(rig, KEY_FRAMES)
    checks.check(bpy.ops.interpose.generate_inbetweens('EXEC_DEFAULT') == {'FINISHED'}, "generation finished")
    model = state.model_armature
    ground = path_track.ground_matrix(rig)
    checks.below(max((model.matrix_world.col[i] - ground.col[i]).length for i in range(4)), 1e-6,
                 "the model armature is placed on the character's ground frame")
    start, keys, recorded = path_track.recorded_roots(state)
    checks.check(start == 1 and sorted(keys) == KEY_FRAMES, f"roots recorded on the start and key poses ({start}, "
                                                            f"{sorted(keys)})")
    checks.below(worst_distance(key_roots, {f: keys[f] for f in KEY_FRAMES}), 0.05,
                 "recorded key poses' roots = the rig's (cm)")
    frames = list(range(1, 91, 3)) + [90]
    expected = dict(zip(*[list(v) for v in core_path.dense_path(core_path.path_anchors(
        [Waypoint(*w) for w in WAYPOINTS], 1, key_roots[1], 120, {f: key_roots[f] for f in KEY_FRAMES}))]))
    rig_path = root_on_ground(rig, frames)
    checks.below(worst_distance(rig_path, {f: expected[float(f)] for f in frames}), 0.5,
                 "the rig's root follows the path, frames 1-90 (cm)")
    checks.below(worst_distance({f: rig_path[f] for f in (31, 90)}, {31: WAYPOINTS[0][1:], 90: WAYPOINTS[1][1:]}),
                 0.5, "the rig's root on the waypoints on their frames (cm)")
    after = root_on_ground(rig, KEY_FRAMES)
    checks.below(worst_distance(after, key_roots), 0.05, "key poses' roots untouched (cm)")
    shown = path_track.display_path(state)
    checks.below(worst_distance({f: tuple(p) for f, p in zip(shown[0], shown[1]) if f in frames},
                                {float(f): expected[float(f)] for f in frames}), 1e-3,
                 "the path drawn is the path followed (cm)")
    generated = path_track.generated_path(state)
    checks.check(sorted(generated) == list(range(1, 121)), f"generated path recorded on frames 1-120 "
                                                           f"({min(generated)}-{max(generated)})")
    checks.below(worst_distance({f: generated[f] for f in frames}, rig_path), 0.5,
                 "the generated path recorded = the rig's root (cm)")
    layout = path_draw.path_layout(rig, Vector((0.0, 0.0, 1.0)))
    checks.check(len(layout.path) == 90 and len(layout.waypoints) == 2 and len(layout.keys) == 3
                 and len(layout.generated) == 1 and layout.current is not None,
                 f"drawn: path {len(layout.path)} points, {len(layout.waypoints)} waypoints, {len(layout.keys)} key "
                 f"poses, {len(layout.generated)} generated run")
    checks.below(abs(layout.path[0].z - (ground @ Vector((0, 0, path_draw.LIFT))).z), 1e-6, "drawn on the ground")

    # 3. Waypoints alone
    state.path_mode = 'WAYPOINTS'
    checks.check(bpy.ops.interpose.generate_inbetweens('EXEC_DEFAULT') == {'FINISHED'}, "regenerated, waypoints")
    rig_path = root_on_ground(rig, [31, 90])
    checks.below(worst_distance(rig_path, {31: WAYPOINTS[0][1:], 90: WAYPOINTS[1][1:]}), 0.5,
                 "waypoints alone: the root on them on their frames (cm)")
    state.path_mode = 'PATH'

    # 4. The character moved and turned: its path goes with it
    rig.location = (2.0, 1.0, 0.0)
    rig.rotation_euler = (0.0, 0.0, 0.6)
    bpy.context.view_layer.update()
    checks.check(bpy.ops.interpose.generate_inbetweens('EXEC_DEFAULT') == {'FINISHED'}, "regenerated, moved")
    moved = root_on_ground(rig, frames)
    checks.below(worst_distance(moved, {f: expected[float(f)] for f in frames}), 0.5,
                 "moved and turned: the root follows the path on its ground (cm)")
    ground = path_track.ground_matrix(rig)
    world = ground @ Vector((WAYPOINTS[1][1], WAYPOINTS[1][2], 0.0))
    scene.frame_set(90)
    head = rig.matrix_world @ rig.pose.bones[path_track.root_bone(rig)].head
    checks.below(Vector((head.x - world.x, head.y - world.y)).length * 100, 0.5,
                 "the waypoint moved with the character in the world (cm)")

    # 5. Segments: a waypoint edited in a segment makes it modified
    # The interpolation backend takes no prompt, so its generation makes no prompt segment: one made here
    from interpose.core import segments as core_segments
    segment_track.write_track(state, core_segments.append([], 120, "walk", 0, start_frame=1))
    segment_track.mark_generated(state)
    item = state.segments[0]
    checks.check(segment_track.segment_state(item) == 'GENERATED', "segment generated")
    path_track.write_waypoints(state, core_path.set_waypoint(path_track.read_waypoints(state), 45, 0.8, -0.5))
    checks.check(segment_track.segment_state(item) == 'MODIFIED', "a waypoint added in the segment: modified")
    path_track.write_waypoints(state, [Waypoint(*w) for w in WAYPOINTS])
    checks.check(segment_track.segment_state(item) == 'GENERATED', "removed again: generated")
    path_track.write_waypoints(state, [Waypoint(*w) for w in WAYPOINTS] + [Waypoint(400, 0, 0)])
    checks.check(segment_track.segment_state(item) == 'GENERATED', "a waypoint outside the segment: still generated")
    path_track.write_waypoints(state, [Waypoint(*w) for w in WAYPOINTS])

    # 6. A segment regenerated alone keeps the waypoints in its frames: split at 61, regenerate the second one
    track = core_segments.split(segment_track.read_track(state), 0, 61)
    segment_track.write_track(state, track)
    segment_track.mark_generated(state)
    checks.check(bpy.ops.interpose.regenerate_segment('EXEC_DEFAULT', index=1) == {'FINISHED'},
                 "segment 2 regenerated alone")
    second = root_on_ground(rig, [75, 90])
    checks.below(worst_distance(second, {75: expected[75.0], 90: expected[90.0]}), 0.5,
                 "the regenerated segment follows its part of the path (cm)")

    # 7. The feet's contacts drawn in the viewport (the interpolation backend gives none: recorded by hand here,
    # as a model's generation records them): a footprint per run of a planted point, the current frame's under the foot
    from interpose import contact_draw, planting
    checks.check(not planting.recorded_contacts(state).get("L"), "no contact recorded without a model's contacts")
    planted = planting.Planted(points={"L": {f: ("heel", (0.1, 0.2, 0.08)) for f in range(10, 20)}
                                       | {f: ("toe", (0.1, 0.05, 0.02)) for f in range(20, 24)},
                                       "R": {f: ("heel", (-0.1, 0.6, 0.08)) for f in range(30, 40)}})
    planting.record_contacts(rig, planted, 1, 120)
    layout = contact_draw.contact_layout(rig, 15)
    ground = path_track.ground_matrix(rig)
    checks.check([(c.side, c.kind) for c in layout.footprints] == [("L", "heel"), ("L", "toe"), ("R", "heel")],
                 f"a footprint per planted run ({[(c.side, c.kind) for c in layout.footprints]})")
    checks.check(len(layout.active) == 1 and layout.active[0].side == "L"
                 and (layout.active[0].center - path_track.to_world(ground, (0.1, 0.2), contact_draw.LIFT)).length
                 < 1e-6, "frame 15: the left heel, under its planted point on the ground")
    checks.check(not contact_draw.contact_layout(rig, 25).active, "frame 25: no foot planted")
    # A segment regenerated keeps the contacts outside its frames
    planting.record_contacts(rig, planting.Planted(points={"R": {35: ("toe", (0.0, 0.0, 0.0))}}), 30, 40)
    recorded = planting.recorded_contacts(state)
    checks.check(len(recorded["L"]) == 14 and recorded["R"] == {35: ("toe", (0.0, 0.0, 0.0))},
                 "recorded again on frames 30-40 only")
    state.show_contacts = False
    checks.check(contact_draw.shown_character(bpy.context) is None, "Foot Contacts off: not drawn")
    state.show_contacts = True
    checks.check(contact_draw.shown_character(bpy.context) == rig, "Foot Contacts on: drawn")

    # 8. Clear Generated Keys forgets the generated path and the contacts
    checks.check(bpy.ops.interpose.clear_generated_keys('EXEC_DEFAULT') == {'FINISHED'}, "generated keys cleared")
    checks.check(not path_track.generated_path(state), "the generated path is gone")
    checks.check(not planting.recorded_contacts(state), "the contacts are gone")

    # 9. A backend that doesn't follow paths ignores them, and says so (one prompt again: no segments)
    segment_track.write_track(state, [])
    backend = active_backend(bpy.context)
    original = type(backend).capabilities
    type(backend).capabilities = dataclasses.replace(original, root_path=False)
    try:
        task = generation.GenerationTask()
        task.run(bpy.context, rig)
        checks.check(task.request.root_path is None, "no path sent to a backend without paths")
        checks.check(any("doesn't follow a path" in note for note in task.notes), "the report says the path is "
                                                                                   "ignored")
        checks.check(draw_panel(ui.INTERPOSE_PT_PathPanel) == [], "Path panel draws, path ignored")
    finally:
        type(backend).capabilities = original

    # 9. Operators and panel
    scene.frame_set(100)
    scene.cursor.location = ground @ Vector((0.3, 0.4, 0.0))
    checks.check(bpy.ops.interpose.path_add() == {'FINISHED'}, "Add Waypoint")
    added = path_track.read_waypoints(state)[-1]
    checks.check(added.frame == 100 and math.dist((added.x, added.y), (0.3, 0.4)) < 1e-5,
                 f"added on the current frame at the 3D cursor ({added})")
    checks.check(bpy.ops.interpose.path_remove() == {'FINISHED'} and len(state.path_points) == 2, "Remove Waypoint")
    checks.check(bpy.ops.interpose.path_refresh() == {'FINISHED'}, "Refresh Key Poses")
    checks.check(draw_panel(ui.INTERPOSE_PT_PathPanel) == [], "Path panel draws")
    fps = scene.render.fps / scene.render.fps_base
    checks.check(path_track.path_conflicts(state, fps) == [], "no waypoint conflicting with a key pose")
    # A waypoint 2 frames before the key pose on frame 61, a metre away from it: the key pose wins, the panel says so
    saved = path_track.read_waypoints(state)
    key_61 = path_track.recorded_roots(state)[1][61]
    path_track.write_waypoints(state, saved + [Waypoint(59, key_61[0] + 1.0, key_61[1])])
    conflicts = path_track.path_conflicts(state, fps)
    checks.check(len(conflicts) == 1 and "frame 59" in conflicts[0] and "key pose on frame 61" in conflicts[0],
                 f"a waypoint conflicting with a key pose is reported ({conflicts})")
    checks.check(draw_panel(ui.INTERPOSE_PT_PathPanel) == [], "Path panel draws, with the conflict")
    path_track.write_waypoints(state, saved)
    # Shown with the character's option and the viewport's overlays (a 3D viewport of the file's screens)
    from types import SimpleNamespace
    space = next(s for screen in bpy.data.screens for area in screen.areas for s in area.spaces if s.type == 'VIEW_3D')
    view = SimpleNamespace(scene=scene, space_data=space)
    space.overlay.show_overlays = True
    checks.check(path_draw.shown_character(view) == rig, "path shown: the character's option and the overlays on")
    space.overlay.show_overlays = False
    checks.check(path_draw.shown_character(view) is None, "overlays off: the path hidden")
    space.overlay.show_overlays = True
    state.show_path = False
    checks.check(path_draw.shown_character(view) is None, "Show Path off: the path hidden")
    state.show_path = True
    errors = []
    from test_panel import CheckingLayout
    path_draw.INTERPOSE_PT_PathOverlay.draw(type("Panel", (), {"layout": CheckingLayout(errors)})(), view)
    checks.check(errors == [], "the Overlays popover's Interpose section draws")
    checks.check(bpy.ops.interpose.path_clear('EXEC_DEFAULT') == {'FINISHED'} and len(state.path_points) == 0,
                 "Clear Path")
    checks.check(path_track.display_path(state) is None and path_draw.path_layout(rig).path == [],
                 "nothing drawn without waypoints")
    task = generation.GenerationTask()
    task.run(bpy.context, rig)
    checks.check(task.request.root_path is None, "no waypoint, no path sent")

    # 10. Path from Root Keys: the rig's root control keyed where the character should be
    checks.check(path_track.root_control(rig) == "root", f"Rigify's root control ({path_track.root_control(rig)})")
    try:
        refused = bpy.ops.interpose.path_from_root()
    except RuntimeError:
        refused = {'CANCELLED'}
    checks.check(refused == {'CANCELLED'}, "refused while the root control has no key")
    root = rig.pose.bones["root"]
    for frame, offset in ((1, (0.0, 0.0)), (30, (1.0, 0.0)), (90, (1.0, -2.0)), (120, (1.0, -2.0))):
        scene.frame_set(frame)
        root.matrix = Matrix.Translation((offset[0], offset[1], 0.0)) @ root.bone.matrix_local
        bpy.context.view_layer.update()
        root.keyframe_insert("location", frame=frame)
    checks.check(generation.find_key_frames(rig, rig_profile) == KEY_FRAMES, "the root's keys make no key pose")
    checks.check(bpy.ops.interpose.path_from_root() == {'FINISHED'}, "Path from Root Keys")
    ground = path_track.ground_matrix(rig)
    hips = path_track.on_ground(ground, rig.matrix_world @ rig.data.bones[path_track.root_bone(rig)].head_local)
    made = path_track.read_waypoints(state)
    wanted = {30: (hips[0] + 1.0, hips[1]), 90: (hips[0] + 1.0, hips[1] - 2.0)}
    checks.check([p.frame for p in made] == [30, 90], f"a waypoint on each root key but the key poses' "
                                                      f"({[p.frame for p in made]})")
    checks.below(max(math.dist((p.x, p.y), wanted[p.frame]) for p in made) * 100, 0.01,
                 "where the root puts the hips (cm)")
    checks.check(bpy.ops.interpose.generate_inbetweens('EXEC_DEFAULT') == {'FINISHED'}, "generated along it")
    followed = root_on_ground(rig, [30, 90])
    checks.below(worst_distance(followed, wanted), 0.5, "the hips on the root's waypoints (cm)")
    checks.finish()


main()
