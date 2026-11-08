"""Windowed pose features for a future TCN. This module does not train."""

import json
from pathlib import Path

import numpy as np

from sigmate_ai.geometry import angle_degrees
from sigmate_ai.landmarks import LANDMARK_NAMES, index_of

_REJECTED_LABEL_SETS = (
    {"normal", "abnormal"},
    {"correct", "incorrect"},
    {"good", "bad"},
)


def load_contract(path: Path) -> dict:
    contract = json.loads(path.read_text(encoding="utf-8"))
    validate_contract(contract)
    return contract


def validate_contract(contract: dict) -> None:
    if contract.get("joint_order") != list(LANDMARK_NAMES):
        raise ValueError("joint_order가 MediaPipe 33 관절 순서와 다릅니다.")
    labels = contract.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ValueError("labels가 비어 있습니다.")
    if set(labels) in _REJECTED_LABEL_SETS:
        raise ValueError("이진 정상/비정상 라벨은 관절별 오류 위치로 사용하지 않습니다.")
    if contract.get("label_scope") != "sequence":
        raise ValueError("현재 로더는 sequence 단위 라벨만 읽습니다.")
    window = int(contract["window"])
    stride = int(contract["stride"])
    if window < 2 or stride < 1:
        raise ValueError("window와 stride가 올바르지 않습니다.")
    if contract.get("coordinate_space") != "world_meters_hip_centered_torso_scaled":
        raise ValueError("coordinate_space가 계약과 다릅니다.")
    for angle in contract["angles"]:
        if len(angle["points"]) != 3:
            raise ValueError(f"각도 점이 3개가 아닙니다: {angle['name']}")
        for name in angle["points"]:
            index_of(name)
    for name in contract["feature_joints"]:
        index_of(name)
    if contract.get("status") not in {"untrained", "trained"}:
        raise ValueError("status는 untrained 또는 trained 여야 합니다.")
    if contract["status"] == "trained" and not contract.get("checkpoint"):
        raise ValueError("trained 계약에는 checkpoint 경로가 필요합니다.")


def normalize_world(sequence: np.ndarray) -> np.ndarray:
    """Recenter on the hip midpoint and scale by torso length.

    Input shape is (T, 33, 3). Frames with a vanishing torso length are left
    unscaled rather than divided by zero. This does not correct camera perspective.
    """

    if sequence.ndim != 3 or sequence.shape[1:] != (33, 3):
        raise ValueError("sequence shape는 (T, 33, 3) 이어야 합니다.")
    data = np.asarray(sequence, dtype=np.float64).copy()
    left_hip = index_of("left_hip")
    right_hip = index_of("right_hip")
    left_shoulder = index_of("left_shoulder")
    right_shoulder = index_of("right_shoulder")
    hip = (data[:, left_hip, :] + data[:, right_hip, :]) / 2.0
    data -= hip[:, None, :]
    shoulder = (data[:, left_shoulder, :] + data[:, right_shoulder, :]) / 2.0
    hip_after = (data[:, left_hip, :] + data[:, right_hip, :]) / 2.0
    torso = np.linalg.norm(shoulder - hip_after, axis=1)
    scale = np.maximum(torso, 1e-6)
    return data / scale[:, None, None]


def feature_matrix(sequence: np.ndarray, contract: dict) -> np.ndarray:
    validate_contract(contract)
    scaled = normalize_world(sequence)
    columns = []
    for name in contract["feature_joints"]:
        columns.append(scaled[:, index_of(name), :])
    joint_block = np.concatenate(columns, axis=1)
    angle_columns = []
    for spec in contract["angles"]:
        a, b, c = (index_of(name) for name in spec["points"])
        values = [
            angle_degrees(scaled[t, a], scaled[t, b], scaled[t, c])
            for t in range(scaled.shape[0])
        ]
        angle_columns.append(np.array(values, dtype=np.float64)[:, None])
    if angle_columns:
        return np.concatenate([joint_block, *angle_columns], axis=1)
    return joint_block


def sliding_windows(features: np.ndarray, window: int, stride: int) -> np.ndarray:
    if features.shape[0] < window:
        return np.empty((0, features.shape[1], window), dtype=np.float64)
    frames = []
    for start in range(0, features.shape[0] - window + 1, stride):
        frames.append(np.transpose(features[start : start + window], (1, 0)))
    return np.stack(frames, axis=0)
