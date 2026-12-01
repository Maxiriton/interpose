"""Neutral types exchanged between Blender and the motion model backends. No bpy.

Blender conventions everywhere: Z-up, meters, quaternions (w, x, y, z), Blender frame numbers, scene fps.
Each backend adapter converts to and from its model's own conventions.

Joint rotations are expressed relative to the joint's rest orientation, in world space: the rotation that
takes the joint from its rest orientation to its posed orientation. This doesn't depend on bone rolls, so
it can be read from one armature and written to another one with the same joints. For a generation, "world"
is the model armature's own space (the character's space, see generation.place_model).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .segments import PromptSegment, check_track

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]


def _quat(values, what):
    if len(values) != 4:
        raise ValueError(f"{what} must be a quaternion (w, x, y, z).")
    return tuple(float(v) for v in values)


def _vec3(values, what):
    if len(values) != 3:
        raise ValueError(f"{what} must have 3 values (x, y, z).")
    return tuple(float(v) for v in values)


@dataclass
class Pose:
    """A full or partial pose of a skeleton.

    rotations: {joint name: rotation from rest, world space}. A partial pose only lists some joints.
    root_position: world position of the root joint's head, in meters, or None if not constrained.
    constrained_joints: in a key pose, the joints the animator keyed (a partial pose: a hand alone...), or None
    for all of them. The rotations still list every joint, so a backend can work out where the keyed ones are.
    """
    rotations: dict[str, Quat] = field(default_factory=dict)
    root_position: Vec3 | None = None
    constrained_joints: list[str] | None = None

    def to_dict(self):
        return {
            "rotations": {name: list(q) for name, q in self.rotations.items()},
            "root_position": list(self.root_position) if self.root_position is not None else None,
            "constrained_joints": list(self.constrained_joints) if self.constrained_joints is not None else None,
        }

    @classmethod
    def from_dict(cls, data):
        root = data.get("root_position")
        constrained = data.get("constrained_joints")
        return cls(
            rotations={name: _quat(q, f"The rotation of '{name}'") for name, q in data.get("rotations", {}).items()},
            root_position=_vec3(root, "The root position") if root is not None else None,
            constrained_joints=[str(name) for name in constrained] if constrained is not None else None,
        )


@dataclass
class Motion:
    """A pose on every frame, from start_frame, at the given fps (Blender frame numbers).
    contacts: {joint name: one bool per pose}, the frames where the model has that joint on the ground (its feet and
    toes), when the backend sends them; None otherwise."""
    fps: float
    start_frame: int
    poses: list[Pose] = field(default_factory=list)
    contacts: dict[str, list[bool]] | None = None

    @property
    def end_frame(self):
        """Last frame with a pose (start_frame - 1 if the motion is empty)."""
        return self.start_frame + len(self.poses) - 1

    @property
    def frames(self):
        return range(self.start_frame, self.start_frame + len(self.poses))

    def pose_at(self, frame):
        """The pose on a Blender frame. Raises KeyError outside the motion."""
        index = frame - self.start_frame
        if not 0 <= index < len(self.poses):
            raise KeyError(f"Frame {frame} is outside the motion ({self.start_frame}-{self.end_frame}).")
        return self.poses[index]

    def to_dict(self):
        data = {"fps": self.fps, "start_frame": self.start_frame, "poses": [p.to_dict() for p in self.poses]}
        if self.contacts is not None:
            data["contacts"] = {name: [bool(c) for c in values] for name, values in self.contacts.items()}
        return data

    @classmethod
    def from_dict(cls, data):
        contacts = data.get("contacts")
        return cls(fps=float(data["fps"]), start_frame=int(data["start_frame"]),
                   poses=[Pose.from_dict(p) for p in data.get("poses", [])],
                   contacts={name: [bool(c) for c in values] for name, values in contacts.items()}
                   if contacts is not None else None)


@dataclass
class RootPath:
    """The root's ground position on some frames, for a backend following a path (Capabilities.root_path).

    frames: Blender frames (sorted, increasing). points: (x, y) of the root on each one, in the model armature's
    space like Pose.root_position (its height is the model's to choose). dense: the path on every frame from the first
    to the last one (the backend samples it on each of its own frames between them); otherwise waypoints, each one
    on its frame only, the motion free in between.
    """
    frames: list[float] = field(default_factory=list)
    points: list[tuple[float, float]] = field(default_factory=list)
    dense: bool = True

    def __post_init__(self):
        if len(self.frames) != len(self.points):
            raise ValueError("The root path needs one point per frame.")
        if not self.frames:
            raise ValueError("The root path is empty.")
        if any(b <= a for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("The root path's frames must increase.")
        self.frames = [float(f) for f in self.frames]
        self.points = [(float(p[0]), float(p[1])) for p in self.points]

    def to_dict(self):
        return {"frames": list(self.frames), "points": [list(p) for p in self.points], "dense": self.dense}

    @classmethod
    def from_dict(cls, data):
        return cls(frames=list(data["frames"]), points=[tuple(p) for p in data["points"]],
                   dense=bool(data.get("dense", True)))


@dataclass
class GenerationRequest:
    """What a backend is asked to generate: a motion from start_frame to end_frame that hits the key poses.

    key_poses: {Blender frame: Pose}, in the model's skeleton (its joint names). May be empty (prompt only).
    origin: the character's pose on start_frame (a key pose there, or wherever the character stands), in the
    model's skeleton. Not a constraint: it tells where the motion starts and which way the character faces.
    segments: prompt segments (core.segments) covering start_frame to end_frame exactly, for a backend generating a
    track of prompts in one pass (Capabilities.prompt_segments); prompt and seed are then unused. Empty: one prompt.
    context_before / context_after: the motion already there just before start_frame (ending on start_frame - 1) and
    just after end_frame (starting on end_frame + 1), for a backend continuing it (Capabilities.motion_context): the
    result must join it without a jump, the transition being the backend's own. Never written back. None: free.
    root_path: where the root goes on the ground (RootPath), for a backend following a path (Capabilities.root_path).
    Its frames are in the range, or in the motion before it (where the path starts). None: no path.
    """
    start_frame: int
    end_frame: int
    fps: float
    key_poses: dict[int, Pose] = field(default_factory=dict)
    prompt: str = ""
    seed: int | None = None
    origin: Pose | None = None
    segments: list[PromptSegment] = field(default_factory=list)
    context_before: Motion | None = None
    context_after: Motion | None = None
    root_path: RootPath | None = None

    def __post_init__(self):
        if self.end_frame < self.start_frame:
            raise ValueError(f"The end frame ({self.end_frame}) is before the start frame ({self.start_frame}).")
        if self.fps <= 0:
            raise ValueError("The frame rate must be positive.")
        outside = sorted(f for f in self.key_poses if not self.start_frame <= f <= self.end_frame)
        if outside:
            raise ValueError(f"Key poses outside the range {self.start_frame}-{self.end_frame}: {outside}")
        if self.segments:
            check_track(self.segments)
            first, last = self.segments[0].start_frame, self.segments[-1].end_frame
            if (first, last) != (self.start_frame, self.end_frame):
                raise ValueError(f"The segments cover frames {first}-{last}, the request {self.start_frame}-"
                                 f"{self.end_frame}.")
        for context, frame, what in ((self.context_before, self.start_frame - 1, "before"),
                                     (self.context_after, self.end_frame + 1, "after")):
            if context is None:
                continue
            if not context.poses:
                raise ValueError(f"The motion {what} the range is empty.")
            if abs(context.fps - self.fps) > 1e-6:
                raise ValueError(f"The motion {what} the range is at {context.fps:g} fps, the request at {self.fps:g}.")
            edge = context.end_frame if what == "before" else context.start_frame
            if edge != frame:
                raise ValueError(f"The motion {what} the range must {'end' if what == 'before' else 'start'} on "
                                 f"frame {frame}, not {edge}.")

        if self.root_path is not None:
            first = self.context_before.start_frame if self.context_before is not None else self.start_frame
            if self.root_path.frames[0] < first - 1e-6 or self.root_path.frames[-1] > self.end_frame + 1e-6:
                raise ValueError(f"The root path (frames {self.root_path.frames[0]:g}-{self.root_path.frames[-1]:g}) "
                                 f"is outside the range {self.start_frame}-{self.end_frame}.")

    @property
    def duration(self):
        """Duration in seconds, from the first to the last frame included."""
        return (self.end_frame - self.start_frame + 1) / self.fps

    def to_dict(self):
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "fps": self.fps,
            "key_poses": {str(frame): pose.to_dict() for frame, pose in sorted(self.key_poses.items())},
            "prompt": self.prompt,
            "seed": self.seed,
            "origin": self.origin.to_dict() if self.origin is not None else None,
            "segments": [segment.to_dict() for segment in self.segments],
            "context_before": self.context_before.to_dict() if self.context_before is not None else None,
            "context_after": self.context_after.to_dict() if self.context_after is not None else None,
            "root_path": self.root_path.to_dict() if self.root_path is not None else None,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            fps=float(data["fps"]),
            key_poses={int(frame): Pose.from_dict(p) for frame, p in data.get("key_poses", {}).items()},
            prompt=data.get("prompt", ""),
            seed=data.get("seed"),
            origin=Pose.from_dict(data["origin"]) if data.get("origin") is not None else None,
            segments=[PromptSegment.from_dict(s) for s in data.get("segments") or []],
            context_before=Motion.from_dict(data["context_before"]) if data.get("context_before") else None,
            context_after=Motion.from_dict(data["context_after"]) if data.get("context_after") else None,
            root_path=RootPath.from_dict(data["root_path"]) if data.get("root_path") else None,
        )
