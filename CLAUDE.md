# CLAUDE.md

## Project

Interpose is a Blender extension (Blender 5.2+): the user poses their own rig at a few key frames, an AI motion model generates the movement between the key poses, and the result comes back onto the rig's controls as keys. It started as a retargeting tool between armatures with different rest poses (called Retargetor until 0.1.0): the retargeting core (`core/retarget/`) carries the motion between the model's skeleton and the rig, its panel is gone. Read [ROADMAP.md](ROADMAP.md) for the goal, the architecture, the phases and the decisions.

## Architecture rules

- **The motion model must be swappable.** Kimodo and ARDY are two backends among others. No model's name, constant or convention (Y-up, axis-angle, SOMA joint names, 30 fps) outside its folder in `backends/`; what several backends share (NVIDIA's Y-up conventions, the SOMA skeleton) lives in `backends/shared/`, never in the add-on.
- **Blender never imports the model or torch.** Each backend runs as a worker process with its own Python, and talks to Blender over JSON.
- **A backend declares what its model needs** (`Backend.requirements()`: Python, packages, weights; `backends/setup/spec.py`); the add-on installs and checks it from that. Never ask for, read, store or send the user's Hugging Face token: huggingface_hub uses their own sign-in.
- **Blender-side data uses Blender conventions**: Z-up, meters, quaternions, Blender frame numbers and scene fps. The backend adapter converts.
- **Pure logic stays free of `bpy`** when it can (conversions, neutral types), so it can be tested with plain Python and numpy.

## Current layout

| File | Role |
|---|---|
| `__init__.py` | Entry point |
| `properties.py` | Stored data: rig profile on `Armature.interpose_profile` (with the hand controls per side), character state on `Object.interpose` (prompt, seed, custom range, prompt segments, path waypoints and mode, plant feet, contacts shown, fingers follow hands), `Scene.interpose_target` (the character the panels and editors work on: the active armature, followed by a depsgraph handler; a model armature never is one) |
| `migration.py` | `load_post` handler moving what Retargetor saved to Interpose's names (`RENAMED_PROPERTIES`), and giving the presets' old names (`RENAMED_PRESETS`) their current one |
| `profile_operators.py` | Rig profile: presets (fitted: optional roles whose bones are missing left out), skeleton detection (`detect_profile`: preset, else `core.rig_detect`; cached per armature), Detect / Assign / Select / Clear a role, Check Rig (`checked`: one check per profile, run by Generate), JSON, Snap FK to IK, hand controls added / removed |
| `rig_check.py` | The rig check: `profile_problems` (static) and `control_problems` (each write control turned, a finger's bent, each IK limb snapped and switched both ways; pose put back) |
| `ui.py` | Sidebar panels and lists (Rig Setup with its IK/FK Limbs, Hands and Advanced sub-panels, Generate); the animation editors' header (model state, Generate or progress or why it can't start (`rig_problem`: not in Pose Mode, rig not set up...) with Set Up Rig opening the Rig Setup panel as a popup, bands toggle, Interpose menu) |
| `preferences.py` | Add-on preferences: active backend (the first in `registry.BACKENDS`, ARDY, by default), models' folder, developer option (also shows the variants an animator doesn't need: `Backend.draw_settings(..., developer, gpu_memory_gb)`), each backend's settings (declared by the backend) and environment (`setup_<id>`: installed by the add-on or existing) |
| `model_setup.py` | The models' setup, Blender side: the environment's Python and paths (`worker_for`), install / check / remove / sign-in operators, a timer following them, the Models section of the preferences (`vram_status`: the setting's video memory against the GPU's), `setup_problem` for the headers |
| `generation.py` | Generate In-betweens step by step (`GenerationTask`): key poses, model armature, request (its root path: `ground_map`, `request_root_path`), the feet planted on the result (`planting`), result baked as `GENERATED` keys (`MotionWriter`), IK controls snapped back (`IkSnapWriter`), the fingers (`fingers.py`; the hand's points collected per chunk), the channels no F-curve animates put back as they were (`restore_unanimated`: the writers' matrices leave float noise in them); the whole track or one segment alone (`segment_chunk`: the motion around it as context) |
| `planting.py` | The feet planted, Blender side: the rig's legs read (`rig_legs`), the rig measured on the frames read (`measure`), `plant_motion` correcting the model's motion before it is written (prediction checked against the rig, the model's contacts, fixed frames); where the feet were planted recorded on the character for drawing (`record_contacts`, ID property) |
| `fingers.py` | The fingers between the animator's finger keys, Blender side (finger roles' write controls and hand controls, per hand: `finger_sides`): re-timed on the generated hands' motion with a backend not generating them (`follow_hands`: the user's curves copied to a scratch action and evaluated at the progress; held curves, flat ones and curves with modifiers left alone; the progress on the frames next to a regenerated segment found from the rig's values), faded into the finger keys with one that does (`fade`), their Generated keys removed when the option is off (`clear`) |
| `contact_draw.py` | The feet's contacts drawn in the 3D viewport (layout as a plain function, `contact_layout`): a ring per footprint, the current frame's brighter; the character's Foot Contacts toggle (Overlays popover, `path_draw.INTERPOSE_PT_path_overlay`) |
| `generated_keys.py` | Edited `GENERATED` keys become Keyframes as soon as they are edited: values recorded after each generation, compared by a depsgraph handler. Also records the user keys the add-on makes itself (FK snap...), and `clear()` removes both |
| `segment_track.py` | A character's prompt segments (`Object.interpose.segments`) read and written as a `core.segments` track, kept contiguous when a start or end is edited; generated state |
| `segment_operators.py` | Add, remove, split, select prompt segments, previous / next |
| `segment_draw.py` | Prompt segments drawn as bands in the Dope Sheet and Graph Editor (layout and hit test as plain functions), View menu toggle |
| `path_track.py` | The character's path (`Object.interpose.path_points`) read and written as `core.path` waypoints, in its ground frame (`ground_matrix`, where the model's armature is placed); the roots and the generated path recorded for drawing (ID properties); the anchors shown (`display_anchors`) and the waypoints conflicting with a key pose (`path_conflicts`) |
| `path_draw.py` | The path drawn in the 3D viewport (layout as a plain function, `path_layout`): waypoints, path, key poses' roots, generated root path, current root; hidden with the viewport's overlays; its toggle in the Overlays popover (`INTERPOSE_PT_path_overlay`) |
| `path_operators.py` | Add, remove, clear waypoints, Path from Root Keys (`path_track.root_key_waypoints`: the root control found above the hips' control, through parents and parenting constraints), Refresh Key Poses, the Edit Path tool (modal: click, drag, Shift-drag stroke, X; its button again finishes it) |
| `segment_mouse.py` | The bands handled with the mouse (keymap items passing the event through off the bands): hover, click, drag, popup, menu |
| `generate_operators.py` | Generate and Regenerate Segment (modal, Esc cancels; `execute` blocks, for scripts and tests), cancel, Clear Generated Keys, start / stop the model |
| `core/retarget/` | `foot_plant.py` (no `bpy`: where the rig's legs land for a model pose, `RigLegs.predict`; contacts; `plant`: planted targets, floor, hips lowered, two-bone IK), `pairs.py` (`BonePair`, a hand's with its palm's knuckles; `palm_roll`; no `bpy`), `snap.py` (`Retargeter`: snap and bake on given frames, offsets computed from the rigs (a hand's roll on the palms: `palm_normal`), each bone keyed in its own rotation mode), `fk_snap.py` (FK controls snapped to the IK pose before generating, IK controls snapped to the generated FK pose after), `rig_model.py` (`RigModel`: the rig's poses from the controls' basis values, its rigid relations probed once, so the writers need few or no scene updates per frame; `BlenderPoser` reads them through Blender) |
| `core/roles.py`, `core/profile.py` | Humanoid roles (required ones marked; the fingers' optional, in a Hand group: `FINGERS`, `FINGER_BONES`, `is_finger_role`) and the rig profile in neutral form (`hand_controls`, `body_controls()`, `finger_controls(side)`), `compose()` (a hand's pair with its palm when the index and little finger are mapped on both skeletons) (no `bpy`) |
| `core/rig_detect.py` | Roles found on a skeleton from its names and hierarchy (the fingers under each hand), the rig's body frame, swapped sides (no `bpy`) |
| `core/segments.py` | `PromptSegment` and the contiguous track: move a boundary or a segment, split, append, remove (no `bpy`) |
| `core/path.py` | The path: `Waypoint`, its anchors and smooth curve at a steady pace, what a request takes of it, waypoints too fast to reach from a key pose (`anchor_conflicts`), strokes, `GroundMap` (character's ground <-> model space) (no `bpy`) |
| `core/fingers.py` | The fingers' timing, no `bpy`: the hand's points relative to the chest from the model's motion (`hand_points`), its smoothed speed, the progress between two finger keys (`progress`: the hand's travel mixed with time), recovered from the rig's values (`recover_progress`), the fade into the finger keys (`fade_weights`, `blend`), `still_share` (the measure: the fingers' motion made while the hand is still) |
| `core/motion.py`, `core/pose_io.py` | `Pose` / `Motion` (with the model's foot contacts) / `RootPath` / `GenerationRequest` (no `bpy`), read and written on an armature; `write_motion_fcurves` writes a whole motion in bulk |
| `core/skeleton.py`, `core/skeleton_io.py` | A backend's skeleton in neutral form (no `bpy`), and the armature built from it |
| `core/quat.py` | Quaternion helpers on numpy arrays (no `bpy`) |
| `backends/` | `base.py` (what a backend declares; `Capabilities.fingers`: it generates the fingers; `rest_joint_map`: the fingers its skeleton has but doesn't move, which turn the hands by their palms), `protocol.py` (JSON lines protocol, shared with the workers), `process.py` (worker process), `registry.py` (backends list, running workers) |
| `backends/setup/` | Installing and checking a model (no `bpy`): `spec.py` (Requirements, Machine), `machine.py` (nvidia-smi), `paths.py` (models' folder, Hugging Face cache), `uv.py` (pinned uv download), `installer.py` (steps, `install.json`, resume, repair, remove), `weights.py` (weights on disk), `checks.py` (CheckItems with their fix), `signin.py`; `env_check.py` and `env_download.py` run with the model environment's Python |
| `backends/interpolate/` | Test backend: slerp between key poses, one joint per role, its root put on the path, the fingers as its developer setting says (not generated: in its skeleton but not moved, like SOMA's for Kimodo and ARDY; interpolated; or a stand-in hand model ignoring the keys); worker runs with Blender's Python |
| `backends/shared/` | What several backends share (no `bpy`): `convert.py` (Blender <-> Y-up model conversions, timing, canonical frame, constraint lists, `FrameStream` for streamed windows, the root path as a `root2d` constraint, the models' foot contacts on Blender frames (`contact_joints`, `contacts_to_blender`); Kimodo and ARDY), `soma.py` (SOMA's role map, its finger joints (`FINGER_JOINT_MAP`) and end-effectors), `messages.py` (the workers' progress messages, worded the same for every model), `errors.py` (the models' own errors made readable: video memory full, weights missing or damaged, a package missing, a GPU it can't use; each worker's `explain_error`, sent by `protocol.WorkerLoop` instead of the raw exception) |
| `backends/kimodo/` | Kimodo: constants (`joints.py`, SOMA from `shared/soma.py`), what it installs (`install.py`: Aero-Ex's fork, pinned), `worker.py` (runs in the Kimodo venv) |
| `backends/ardy/` | ARDY: its checkpoints (`models.py`: SOMA 30 fps or Core 20 fps, each with its joint map; its text encoders: 8-bit or 4-bit, the full one for developers, each with the video memory it needs; `backend.chosen_text_encoder`: the one the GPU fits until the user chooses), what it installs (`install.py`: pinned commit, its C++ post-processing built when a compiler is there), `backend.py` (capabilities per checkpoint: `configured(settings)`), `worker.py` (window by window, streamed) |
| `presets/` | Rig profile presets (JSON): Rigify, Auto-Rig Pro, CloudRig |
| `tests/` | `unit/` (Blender's Python, numpy, no `bpy`), `blender/` (headless), `kimodo/` (Kimodo venv), `fixtures/` (synthetic skeletons named like common rigs in `humanoids.py`, the real rigs' manifest `real_rigs.json`); `python tests/run_tests.py` runs them all |

The core takes its inputs as arguments; only the operators read the panel's character. Rest offsets are computed from the two rigs, not stored.

A backend is a folder in `backends/` with a `Backend` subclass (`backend.py`) and a worker script, listed in `backends/registry.py`; nothing outside `backends/` names a backend. Workers run with `python -I` and import only `backends.protocol`, `backends.shared.*`, their own backend's modules without `bpy`, and `core.*`: keep `backends/__init__.py`, `backends/shared/__init__.py` and `core/__init__.py` free of imports. A backend whose capabilities, joint map or skeleton depend on its settings returns a backend declaring them from `configured(settings)` (`preferences.active_backend` applies it), and names its skeleton with `skeleton_id` (the model's armature is rebuilt when it changes).

## Conventions

- Operators: `bl_idname = "interpose.<name>"`, classes prefixed `INTERPOSE_`.
- Helpers raise `KeyError` / `ValueError` with an explicit message; operators catch them and `self.report()` them.
- All UI text and messages in English.
- Target bones use quaternion rotation; keep quaternion signs continuous between keyframes.
- Keep the README up to date when a user-facing feature changes.

## Testing

- All tests: `python tests/run_tests.py --spikes <folder with phase0/out and phase1/out> [--kimodo-python <venv python.exe>] [--rigs <rigs.json>]` (the chain tests need the spike outputs, which are not committed; the Kimodo tests need the venv and a CUDA GPU, and take a few minutes; `--rigs` maps the files of `tests/fixtures/real_rigs.json` to the real rigs on this machine, which are not committed either).
- `--gui` also runs the tests needing Blender's interface (`test_segment_mouse.py`: the segment bands, `test_path_mouse.py`: the Edit Path tool, with simulated mouse events; simulated keys don't reach Blender's own keymaps). A window opens on the user's screen for about a minute: say so first. Never start a Blender with its interface without `BLENDER_USER_RESOURCES` pointed at a scratch folder (`run_tests.py` does it): a preference save in that session (the "scripts disabled" popup with "Permanently allow" does one) would overwrite the user's real preferences. The first simulated events after start don't reach the editor: the test warms up with a cancelled drag.
- Unit tests run with Blender's own Python (numpy included), found next to `blender.exe`.
- Headless: `"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup <file.blend> --python <script.py>`. The `blender` on PATH is 5.0, which is too old for this extension.
- The writers' rig model is checked against Blender's evaluation by `bootstrap.check_rig_model` (`test_rigs.py`, `test_generate_ik.py`): the same generation with `generation.USE_RIG_MODEL` off must give the same keys.
- `fcurve.update()` may move the keys in memory: look keyframe points up again after it (a kept reference reads and writes garbage).
- Setting a custom property from Python doesn't tag the object: call `obj.update_tag()` before reading anything driven by it (Rigify's IK/FK switch).
- Live inspection goes through the Blender MCP connector; it needs Blender running with the MCP add-on server started.
- Setting `pose_bone.matrix` ignores the bone's own constraints (Auto-Rig Pro's IK controls have Child Of constraints, CloudRig's FK toe an Armature one, and no parent): `fk_snap` places such controls again through them, and `BlenderPoser.set_matrix` takes Armature and Child Of constraints out, as the rig model does.
- Machine-specific paths (Kimodo venv, test files, real rigs) are in `CLAUDE.local.md`, which is not committed.
- `test_model_setup.py` uses the Kimodo venv as an existing environment when `--kimodo-python` is given; `--models-folder` (Kimodo installed by the add-on there) checks it and generates with it. Processes started from the Claude desktop app see `%LOCALAPPDATA%` redirected to the app's package folder: never install there for a test (Blender can't see it), use another folder. The install itself is tested with fake steps (`tests/unit/test_setup.py`); a real install downloads GB: ask the user first, and point `models_folder` and `HF_HOME` to a scratch folder for a throwaway one.

## Release

- Version in `blender_manifest.toml` only (`bl_info` is gone: an extension doesn't use it). Package: `"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --factory-startup --command extension validate` then `extension build --output-dir <folder>` in the repository; never commit the .zip. `paths_exclude_pattern` keeps the tests, spikes and project notes out of it. `run_tests.py` builds it and installs it in a Blender with a scratch user folder (`test_package.py`: registers, generates with the interpolation backend, holds only the add-on).
- Published on GitHub Releases, not on extensions.blender.org: its terms refuse an extension needing external components downloaded from elsewhere (the models).
- Stored names (`Object.interpose`, `Armature.interpose_profile`, the `interpose.` operators...) are part of users' files and scripts: renaming one needs a migration in `migration.py` and a test with a file from the version before (`tests/blender/retargetor_setup.py`).

## Git

- `main` always stays a working add-on.
- One short-lived branch per milestone (for example `refactor/retarget-core`, `backends/kimodo`), merged through a PR on `Maxiriton/interpose`.
