"""MediaPipe Pose Landmarker setup for the pose-only demo."""

import json

import mediapipe as mp
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from sigmate_ai.model_asset import DEMO_ROOT

RUNTIME_PATH = DEMO_ROOT / "configs" / "pose_runtime.json"


def load_runtime() -> dict:
    return json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))


def make_landmarker(model_path, runtime: dict, mode: RunningMode) -> PoseLandmarker:
    options = PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mode,
        num_poses=int(runtime["num_poses"]),
        min_pose_detection_confidence=float(runtime["min_pose_detection_confidence"]),
        min_pose_presence_confidence=float(runtime["min_pose_presence_confidence"]),
        min_tracking_confidence=float(runtime["min_tracking_confidence"]),
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(options)
