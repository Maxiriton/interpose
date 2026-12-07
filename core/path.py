"""A character's path on the ground (trajectory control): timed waypoints, the smooth path through them, and what a
generation request takes of it. numpy only, no bpy.

Blender conventions: positions (x, y) in meters on the character's ground (its ground frame, z = 0: see
path_track.ground_matrix), Blender frame numbers.

The path goes through its anchors: where the character stands when the path starts (the range's first frame, or
the last frame of the motion before a regenerated segment), the waypoints, and the key poses' roots between them;
it ends at the last waypoint. Between two anchors it follows a smooth curve (centripetal Catmull-Rom) at a steady
pace, so the character is on each anchor on its frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Waypoints made from a stroke drawn in the viewport: one every so many seconds
STROKE_INTERVAL = 0.5
# Samples per span when measuring its length (the steady pace)
_SPAN_SAMPLES = 48
_EPS = 1e-9
# A waypoint the character would have to sprint faster than this to reach from the key pose next to it (or from
# where it starts), even in a straight line, conflicts with it: the key pose wins and the path hooks through it (m/s)
CONFLICT_SPEED = 8.0


@dataclass(frozen=True)
class Waypoint:
    """Where the character's root is, on the ground, on a frame"""
    frame: int
    x: float
    y: float


def path_anchors(waypoints, anchor_frame, anchor_position, end, key_positions=None):
    """The points the path goes through, as an array (n, 3) of (frame, x, y) sorted by frame, or None if no waypoint
    falls in the range.
    anchor_frame / anchor_position: where the path starts (the character on the range's first frame, or on the
    frame before a regenerated segment). waypoints: Waypoint; those after anchor_frame up to end are used, except on
    a key pose's frame (the key pose wins). key_positions: {frame: (x, y)} of the key poses' roots; those between the
    anchor and the last waypoint are anchors too."""
    key_positions = key_positions or {}
    chosen = {}
    for point in waypoints:
        if anchor_frame < point.frame <= end and point.frame not in key_positions:
            chosen[point.frame] = (float(point.x), float(point.y))
    if not chosen:
        return None
    last = max(chosen)
    for frame, position in key_positions.items():
        if anchor_frame < frame < last:
            chosen[frame] = (float(position[0]), float(position[1]))
    chosen[anchor_frame] = (float(anchor_position[0]), float(anchor_position[1]))
    frames = sorted(chosen)
    return np.array([(f, *chosen[f]) for f in frames], dtype=np.float64)


@dataclass(frozen=True)
class Conflict:
    """A waypoint too far from the anchor next to it that the character fixes (a key pose's root, or where it
    starts): the speed needed to go straight from one to the other, at a steady pace"""
    waypoint: int  # the waypoint's frame
    other: int  # the key pose's frame, or the start's
    distance: float  # m
    speed: float  # m/s


def anchor_conflicts(anchors, waypoint_frames, fps, limit=CONFLICT_SPEED):
    """[Conflict] between neighbouring anchors (path_anchors) when one is a waypoint and the other isn't (a key pose,
    the start), and going straight from one to the other is faster than `limit` m/s"""
    if anchors is None:
        return []
    waypoint_frames = set(waypoint_frames)
    conflicts = []
    for (f0, x0, y0), (f1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        f0, f1 = int(round(f0)), int(round(f1))
        if (f0 in waypoint_frames) == (f1 in waypoint_frames):
            continue
        distance = float(np.hypot(x1 - x0, y1 - y0))
        speed = distance * fps / (f1 - f0)
        if speed > limit:
            waypoint, other = (f0, f1) if f0 in waypoint_frames else (f1, f0)
            conflicts.append(Conflict(waypoint, other, distance, speed))
    return conflicts

def _catmull_rom(p0, p1, p2, p3, u):
    """Points of the centripetal Catmull-Rom span p1 -> p2 at parameters u in [0, 1] (array (n,)): (n, 2)"""
    def knot(a, b):
        return max(float(np.linalg.norm(b - a)) ** 0.5, 1e-4)

    t0 = 0.0
    t1 = t0 + knot(p0, p1)
    t2 = t1 + knot(p1, p2)
    t3 = t2 + knot(p2, p3)
    t = (t1 + (t2 - t1) * np.asarray(u, dtype=np.float64))[:, None]
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    return (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2


def _span_points(points, i):
    """The four control points of the span from anchor i to anchor i + 1 (the ends mirrored)"""
    p1, p2 = points[i], points[i + 1]
    p0 = points[i - 1] if i > 0 else 2.0 * p1 - p2
    p3 = points[i + 2] if i + 2 < len(points) else 2.0 * p2 - p1
    return p0, p1, p2, p3


def path_positions(anchors, frames):
    """The path's positions (n, 2) on the given (possibly fractional) frames: on the curve through the anchors
    (path_anchors), at a steady pace along each span. Frames before the first anchor or after the last one get the
    end anchors' positions."""
    anchors = np.asarray(anchors, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.float64)
    points = anchors[:, 1:3]
    result = np.empty((len(frames), 2))
    if len(anchors) == 1:
        result[:] = points[0]
        return result
    span = np.clip(np.searchsorted(anchors[:, 0], frames, side="right") - 1, 0, len(anchors) - 2)
    for i in np.unique(span):
        chosen = span == i
        start, stop = anchors[i, 0], anchors[i + 1, 0]
        p0, p1, p2, p3 = _span_points(points, i)
        fraction = np.clip((frames[chosen] - start) / max(stop - start, _EPS), 0.0, 1.0)
        if np.linalg.norm(p2 - p1) < 1e-6:
            # The character stays on the spot
            result[chosen] = p1
            continue
        u = np.linspace(0.0, 1.0, _SPAN_SAMPLES + 1)
        samples = _catmull_rom(p0, p1, p2, p3, u)
        lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))))
        # The parameter reaching each fraction of the span's length, then the point there
        wanted = np.interp(fraction * lengths[-1], lengths, u)
        result[chosen] = _catmull_rom(p0, p1, p2, p3, wanted)
    return result


def dense_path(anchors):
    """(frames, positions (n, 2)): the path on every frame from its first anchor to its last one"""
    frames = np.arange(int(round(anchors[0, 0])), int(round(anchors[-1, 0])) + 1, dtype=np.float64)
    return frames, path_positions(anchors, frames)


def request_points(waypoints, anchor_frame, anchor_position, end, key_positions=None, dense=True):
    """What a generation request takes of a path: (frames, positions (n, 2)), or None without a waypoint in the
    range. dense: the path on every frame from the anchor to the last waypoint (path_anchors, dense_path);
    otherwise the waypoints alone (after anchor_frame up to end, none on a key pose's frame). All positions in the
    same space as anchor_position and key_positions."""
    anchors = path_anchors(waypoints, anchor_frame, anchor_position, end, key_positions)
    if anchors is None:
        return None
    if dense:
        return dense_path(anchors)
    key_positions = key_positions or {}
    chosen = sorted({p.frame: p for p in waypoints
                     if anchor_frame < p.frame <= end and p.frame not in key_positions}.values(),
                    key=lambda p: p.frame)
    return (np.array([p.frame for p in chosen], dtype=np.float64),
            np.array([(p.x, p.y) for p in chosen], dtype=np.float64))


### Editing

def stroke_waypoints(stroke, start, end, fps, interval=STROKE_INTERVAL):
    """Waypoints along a stroke drawn on the ground (points (n, 2), in drawing order), from frame start to frame
    end at a steady pace: one every `interval` seconds, the first on start, the last on end. A stroke without length
    gives []."""
    stroke = np.asarray(stroke, dtype=np.float64)
    if len(stroke) < 2 or end <= start:
        return []
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1))))
    if lengths[-1] < 1e-6:
        return []
    step = max(1, int(round(interval * fps)))
    frames = list(range(start, end + 1, step))
    if frames[-1] != end:
        if end - frames[-1] < step / 2 and len(frames) > 1:
            frames[-1] = end
        else:
            frames.append(end)
    distance = (np.asarray(frames, dtype=np.float64) - start) / (end - start) * lengths[-1]
    x = np.interp(distance, lengths, stroke[:, 0])
    y = np.interp(distance, lengths, stroke[:, 1])
    return [Waypoint(int(f), float(a), float(b)) for f, a, b in zip(frames, x, y)]


def replace_waypoints(waypoints, new, start, end):
    """The waypoints with those on frames start to end replaced by `new`, sorted by frame"""
    kept = [p for p in waypoints if not start <= p.frame <= end]
    return sorted(kept + list(new), key=lambda p: p.frame)


def set_waypoint(waypoints, frame, x, y):
    """The waypoints with one on `frame` at (x, y): the one there moved, or a new one. Sorted by frame."""
    kept = [p for p in waypoints if p.frame != frame]
    return sorted(kept + [Waypoint(frame, float(x), float(y))], key=lambda p: p.frame)


def nearest(points, position, radius):
    """Index of the point (n, 2) nearest to position within radius, or None (screen pixels, or meters)"""
    if len(points) == 0:
        return None
    distances = np.linalg.norm(np.asarray(points, dtype=np.float64) - np.asarray(position, dtype=np.float64),
                               axis=1)
    index = int(np.argmin(distances))
    return index if distances[index] <= radius else None


def ray_ground(origin, direction):
    """Where a ray (3D, in the ground frame) meets the ground (z = 0), as (x, y), or None if it never does"""
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if abs(direction[2]) < 1e-9:
        return None
    t = -origin[2] / direction[2]
    if t < 0.0:
        return None
    hit = origin + t * direction
    return float(hit[0]), float(hit[1])


### Between the character's ground and the model's space

@dataclass(frozen=True)
class GroundMap:
    """From the character's ground frame to the model armature's space, both upright and placed alike
    (generation.place_model): the rig's root moves are scaled by the translation scale (rig -> model) around their
    rest positions, as the retargeting does. rig_rest / model_rest: (x, y) of the rig's and the model's root at
    rest, each in its own frame."""
    scale: float
    rig_rest: tuple
    model_rest: tuple

    def to_model(self, points):
        points = np.asarray(points, dtype=np.float64)
        return np.asarray(self.model_rest) + self.scale * (points[..., :2] - np.asarray(self.rig_rest))

    def to_ground(self, points):
        points = np.asarray(points, dtype=np.float64)
        return np.asarray(self.rig_rest) + (points[..., :2] - np.asarray(self.model_rest)) / self.scale
