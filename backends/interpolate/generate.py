"""Interpolation between key poses: slerp of the rotations from rest, lerp of the root position. No bpy."""
import numpy as np

from core import quat

# A stand-in for a hand model run after the body's model (HandPrior...), to test that path without a model: the
# fingers half curled on every frame, following the hand, whatever the key poses' fingers. Degrees per bone, about
# the axis curling the fingers toward the palm at rest (palms down: +Y for the left hand, -Y for the right one)
STAND_IN_CURL = {"thumb": 15.0, "metacarpal": 5.0, "phalanx": 30.0}


def stand_in_fingers(rotations, joint_names, parents):
    """The fingers of `rotations` (frames, joints, 4: rotations from rest, world space) replaced by the stand-in hand
    model's, hung from the body's own hands. parents: {joint name: parent name}. Returns a new array."""
    rotations = np.array(rotations, dtype=np.float64)
    index = {name: i for i, name in enumerate(joint_names)}
    for name in joint_names:
        finger, _, rest = name.partition("_")
        if finger not in ("thumb", "index", "middle", "ring", "pinky") or not rest[:1].isdigit():
            continue
        bone, side = int(rest[0]), rest[-1]
        degrees = STAND_IN_CURL["thumb" if finger == "thumb" else "metacarpal" if bone == 0 else "phalanx"]
        axis = np.array((0.0, 1.0 if side == "L" else -1.0, 0.0))
        curl = quat.from_axis_angle(axis * np.radians(degrees))
        parent = rotations[:, index[parents[name]]]
        rotations[:, index[name]] = quat.multiply(parent, np.broadcast_to(curl, parent.shape))
    return rotations


def key_poses(request):
    """{frame: Pose}: the request's key poses, and the motion around its range (context_before / context_after) as
    key poses on the frames next to it, so the interpolation continues it"""
    poses = dict(request.key_poses)
    if request.context_before is not None:
        poses[request.start_frame - 1] = request.context_before.poses[-1]
    if request.context_after is not None:
        poses[request.end_frame + 1] = request.context_after.poses[0]
    return poses


def key_arrays(request, joint_names):
    """(sorted key frames, rotations (keys, joints, 4), root positions (keys, 3)) of a GenerationRequest, the motion
    around its range included (key_poses). Joints missing from a key pose stay at rest; a missing root position
    keeps the previous one (0 at first)."""
    poses = key_poses(request)
    frames = sorted(poses)
    rotations = np.tile((1.0, 0.0, 0.0, 0.0), (len(frames), len(joint_names), 1))
    roots = np.zeros((len(frames), 3))
    for k, frame in enumerate(frames):
        pose = poses[frame]
        for j, name in enumerate(joint_names):
            if name in pose.rotations:
                rotations[k, j] = pose.rotations[name]
        if pose.root_position is not None:
            roots[k] = pose.root_position
        elif k > 0:
            roots[k] = roots[k - 1]
    return frames, rotations, roots


def segments(request, joint_names):
    """Yield (first frame, rotations (frames, joints, 4), root positions (frames, 3)) for each segment between
    two key poses, covering request.start_frame to request.end_frame once. Before the first key pose and after
    the last one, the nearest key pose is held. With a root path, the root's ground position follows it
    (follow_path)."""
    for first, rotations, roots in _segments(request, joint_names):
        # The motion around the range only guides the interpolation
        low = max(0, request.start_frame - first)
        high = min(len(rotations), request.end_frame - first + 1)
        if low < high:
            yield first + low, rotations[low:high], follow_path(request, joint_names, first + low, roots[low:high])


def follow_path(request, joint_names, first, roots):
    """Root positions (frames, 3) from frame `first`, their ground position (x, y) on the request's root path: a
    dense path as it is, waypoints linearly between them and the key poses. Frames outside the path keep theirs."""
    path = request.root_path
    if path is None:
        return roots
    frames = np.arange(first, first + len(roots), dtype=np.float64)
    path_frames = np.asarray(path.frames, dtype=np.float64)
    points = np.asarray(path.points, dtype=np.float64)
    if not path.dense:
        key_frames, _rotations, key_roots = key_arrays(request, joint_names)
        chosen = {float(f): tuple(key_roots[k, :2]) for k, f in enumerate(key_frames)}
        chosen.update({float(f): tuple(p) for f, p in zip(path_frames, points)})
        path_frames = np.array(sorted(chosen))
        points = np.array([chosen[f] for f in path_frames])
    inside = (frames >= path_frames[0]) & (frames <= path_frames[-1])
    roots = roots.copy()
    roots[inside, 0] = np.interp(frames[inside], path_frames, points[:, 0])
    roots[inside, 1] = np.interp(frames[inside], path_frames, points[:, 1])
    return roots


def _segments(request, joint_names):
    frames, rotations, roots = key_arrays(request, joint_names)
    if frames[0] > request.start_frame:
        count = frames[0] - request.start_frame
        yield request.start_frame, np.repeat(rotations[:1], count, 0), np.repeat(roots[:1], count, 0)
    for k in range(len(frames) - 1):
        a, b = frames[k], frames[k + 1]
        # The segment's own frames: a included, b excluded (it starts the next segment)
        t = (np.arange(a, b) - a) / (b - a)
        rot = quat.slerp(rotations[k][None], rotations[k + 1][None], t[:, None, None])
        root = roots[k][None] + t[:, None] * (roots[k + 1] - roots[k])[None]
        yield a, rot, root
    count = request.end_frame - frames[-1] + 1
    yield frames[-1], np.repeat(rotations[-1:], count, 0), np.repeat(roots[-1:], count, 0)
