"""Download the pinned MediaPipe Pose Landmarker bundle outside git."""

import hashlib
import urllib.request
from pathlib import Path

DEMO_ROOT = Path(__file__).resolve().parents[2]
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_BYTES = 5777746
MODEL_MD5 = "04a75ddf7c811ac7a1a4523266dd7d88"
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
MODEL_PATH = DEMO_ROOT / "models" / "pose_landmarker_lite.task"


def _digest(path: Path) -> tuple[str, str, int]:
    data = path.read_bytes()
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest(), len(data)


def matches_pin(path: Path) -> bool:
    if not path.is_file():
        return False
    md5, sha256, size = _digest(path)
    return md5 == MODEL_MD5 and sha256 == MODEL_SHA256 and size == MODEL_BYTES


def ensure_model(destination: Path = MODEL_PATH) -> Path:
    if matches_pin(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".task.partial")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary)
        if not matches_pin(temporary):
            raise RuntimeError("다운로드한 Pose Landmarker 해시가 고정값과 다릅니다.")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination
