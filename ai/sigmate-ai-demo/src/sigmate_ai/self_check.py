"""Checks that do not require a webcam and do not invent model accuracy."""

import math
import sys
from pathlib import Path

import numpy as np

from sigmate_ai.counting import AngleGate, Phase, RepCounter, observe_phase
from sigmate_ai.exercises import update_push_up
from sigmate_ai.geometry import angle_degrees
from sigmate_ai.interfaces.dtw import DtwAligner
from sigmate_ai.interfaces.stgcn import StgcnEncoder
from sigmate_ai.landmarks import LANDMARK_NAMES, Joint
from sigmate_ai.model_asset import DEMO_ROOT, ensure_model
from sigmate_ai.pose_session import load_runtime, make_landmarker
from sigmate_ai.tcn.dataset import split_subjects
from sigmate_ai.tcn.evaluate import main as evaluate_main
from sigmate_ai.tcn.features import feature_matrix, load_contract, normalize_world, sliding_windows
from sigmate_ai.tcn.train import main as train_main


class _Landmark:
    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 1.0, presence: float = 1.0) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence


def _blank_pose() -> list[_Landmark]:
    return [_Landmark(0.0, 0.0, 0.0) for _ in LANDMARK_NAMES]


def _check_geometry() -> None:
    right = angle_degrees(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    if abs(right - 90.0) > 1e-6:
        raise AssertionError(f"직각 계산이 90도가 아닙니다: {right}")
    gate = AngleGate(95, 155)
    counter = RepCounter(confirm_frames=4)
    for _ in range(4):
        counter.update(stable=True, observed=observe_phase(170, gate, counter.phase))
    if counter.repetitions != 0 or counter.phase is not Phase.EXTENDED:
        raise AssertionError("시작 신전 구간에서 횟수가 늘었습니다.")
    for _ in range(4):
        counter.update(stable=True, observed=observe_phase(80, gate, counter.phase))
    for _ in range(4):
        counter.update(stable=True, observed=observe_phase(170, gate, counter.phase))
    if counter.repetitions != 1:
        raise AssertionError(f"한 번의 왕복이 1회로 세어지지 않았습니다: {counter.repetitions}")
    before = counter.repetitions
    counter.update(stable=False, observed=Phase.EXTENDED)
    if counter.repetitions != before:
        raise AssertionError("불안정 프레임에서 횟수가 증가했습니다.")


def _check_pushup_gate() -> None:
    runtime = load_runtime()
    pose = _blank_pose()
    pose[Joint.LEFT_SHOULDER] = _Landmark(0.0, 1.0, 0.0)
    pose[Joint.LEFT_ELBOW] = _Landmark(0.0, 0.0, 0.0)
    pose[Joint.LEFT_WRIST] = _Landmark(1.0, 0.0, 0.0)
    pose[Joint.RIGHT_SHOULDER] = _Landmark(0.0, 1.0, 0.0)
    pose[Joint.RIGHT_ELBOW] = _Landmark(0.0, 0.0, 0.0)
    pose[Joint.RIGHT_WRIST] = _Landmark(0.0, -1.0, 0.0)
    counter = RepCounter(confirm_frames=int(runtime["confirm_frames"]))
    decision = update_push_up(pose, pose, counter, runtime)
    if decision.stable or decision.repetitions != 0:
        raise AssertionError("좌우 팔 각도 불일치인데 카운트를 진행했습니다.")


def _check_contract_and_split() -> None:
    contract = load_contract(DEMO_ROOT / "configs" / "tcn_pushup_v1.json")
    load_contract(DEMO_ROOT / "configs" / "tcn_squat_v1.json")
    sequence = np.zeros((40, 33, 3), dtype=np.float64)
    sequence[:, Joint.LEFT_SHOULDER, 1] = 1.0
    sequence[:, Joint.RIGHT_SHOULDER, 1] = 1.0
    sequence[:, Joint.LEFT_HIP, 0] = -0.2
    sequence[:, Joint.RIGHT_HIP, 0] = 0.2
    normalized = normalize_world(sequence)
    hip = (normalized[:, Joint.LEFT_HIP, :] + normalized[:, Joint.RIGHT_HIP, :]) / 2.0
    if not np.allclose(hip, 0.0, atol=1e-6):
        raise AssertionError("엉덩이 중점 정규화가 0이 아닙니다.")
    windows = sliding_windows(feature_matrix(sequence, contract), contract["window"], contract["stride"])
    if windows.shape[0] != 2:
        raise AssertionError(f"윈도우 개수가 예상과 다릅니다: {windows.shape}")
    assignment = split_subjects(["a", "b", "c", "d", "e"], seed=1)
    groups = {}
    for subject, split in assignment.items():
        groups.setdefault(split, set()).add(subject)
    if set(groups) != {"train", "validation", "test"}:
        raise AssertionError("분할 이름이 빠졌습니다.")
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise AssertionError("참가자 분할이 겹칩니다.")


def _check_refuses_missing_training() -> None:
    missing = DEMO_ROOT / "data" / "missing-manifest.jsonl"
    code = train_main(["--manifest", str(missing), "--contract", str(DEMO_ROOT / "configs" / "tcn_pushup_v1.json"), "--out", str(DEMO_ROOT / "checkpoints" / "should-not-exist.pt")])
    if code != 2 or (DEMO_ROOT / "checkpoints" / "should-not-exist.pt").exists():
        raise AssertionError("라벨 없이 학습이 진행되었거나 체크포인트가 생겼습니다.")
    code = evaluate_main([
        "--manifest", str(missing),
        "--contract", str(DEMO_ROOT / "configs" / "tcn_pushup_v1.json"),
        "--checkpoint", str(DEMO_ROOT / "checkpoints" / "missing.pt"),
        "--out", str(DEMO_ROOT / "outputs" / "should-not-exist.json"),
    ])
    if code != 2 or (DEMO_ROOT / "outputs" / "should-not-exist.json").exists():
        raise AssertionError("체크포인트 없이 평가 파일이 생겼습니다.")
    try:
        StgcnEncoder().encode(np.zeros((1, 2, 3)))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("ST-GCN이 구현된 것처럼 동작했습니다.")
    try:
        DtwAligner().distance(np.zeros((2, 2)), np.zeros((2, 2)))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("DTW가 거리를 반환했습니다.")


def _check_installed_landmark_enum() -> None:
    import mediapipe as mp

    enum_names = [item.name.lower() for item in mp.tasks.vision.PoseLandmark]
    if enum_names != list(LANDMARK_NAMES):
        raise AssertionError("설치된 MediaPipe 관절 순서와 저장소 계약이 다릅니다.")


def _check_pretrained_pose_model() -> None:
    import mediapipe as mp

    model_path = ensure_model()
    runtime = load_runtime()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((48, 64, 3), dtype=np.uint8))
    image_landmarker = make_landmarker(model_path, runtime, mp.tasks.vision.RunningMode.IMAGE)
    video_landmarker = make_landmarker(model_path, runtime, mp.tasks.vision.RunningMode.VIDEO)
    try:
        image_result = image_landmarker.detect(image)
        video_result = video_landmarker.detect_for_video(image, 1)
    finally:
        image_landmarker.close()
        video_landmarker.close()
    for result in (image_result, video_result):
        poses = result.pose_landmarks or []
        for pose in poses:
            if len(pose) != 33 or len(result.pose_world_landmarks[0]) != 33:
                raise AssertionError("검출된 포즈의 관절 수가 33이 아닙니다.")
    print("pretrained_pose_model=loaded synthetic_frame_is_not_an_accuracy_test poses_image=%s" % len(image_result.pose_landmarks or []))
    if not math.isfinite(0.0):
        raise AssertionError("unreachable")


def run() -> int:
    try:
        _check_geometry()
        _check_pushup_gate()
        _check_contract_and_split()
        _check_refuses_missing_training()
        _check_installed_landmark_enum()
        _check_pretrained_pose_model()
    except Exception as exc:
        print(f"self_check failed: {exc}", file=sys.stderr)
        return 1
    print("self_check=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
