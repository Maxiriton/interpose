"""The interpolation backend's worker, run with Blender's Python (python -I worker.py)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backends import protocol  # noqa: E402
from backends.interpolate.generate import segments, stand_in_fingers  # noqa: E402
from backends.interpolate.skeleton import skeleton  # noqa: E402

BACKEND_ID = "interpolate"


class InterpolateHandler:
    """fingers: "NONE" or "INTERPOLATED" (the fingers interpolated like the other joints: the add-on writes them only
    when it asked for them), "HAND_MODEL" (the fingers from a stand-in hand model, after the body)"""

    def __init__(self, fingers="NONE"):
        self._skeleton = skeleton()
        self.fingers = fingers

    def skeleton(self):
        return self._skeleton

    def generate(self, request, context):
        total = request.end_frame - request.start_frame + 1
        done = 0
        names = self._skeleton.names
        parents = {joint.name: joint.parent for joint in self._skeleton.joints}
        for first, rotations, roots in segments(request, names):
            if self.fingers == "HAND_MODEL":
                rotations = stand_in_fingers(rotations, names, parents)
            context.send_frames(first, request.fps, rotations, roots)
            done += len(rotations)
            context.progress(done / total)


if __name__ == "__main__":
    fingers = sys.argv[sys.argv.index("--fingers") + 1] if "--fingers" in sys.argv else "NONE"
    protocol.WorkerLoop(BACKEND_ID, InterpolateHandler(fingers)).run()
