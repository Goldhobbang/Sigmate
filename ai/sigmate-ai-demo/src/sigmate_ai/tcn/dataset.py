"""Participant-level splits. A subject is never placed in more than one split."""

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigmate_ai.tcn.features import feature_matrix, input_size

SPLITS = ("train", "validation", "test")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_subjects(
    subject_ids: Sequence[str],
    *,
    seed: int,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
) -> dict[str, str]:
    unique = sorted(set(subject_ids))
    if len(unique) < 3:
        raise ValueError("참가자 단위 분할에는 서로 다른 참가자가 3명 이상 필요합니다.")
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("분할 비율은 세 구간이 모두 남도록 지정해야 합니다.")
    ordered = unique[:]
    random.Random(seed).shuffle(ordered)
    count = len(ordered)
    train_count = max(1, int(round(count * train_ratio)))
    validation_count = max(1, int(round(count * validation_ratio)))
    if train_count + validation_count >= count:
        train_count = count - 2
        validation_count = 1
    assignment: dict[str, str] = {}
    for index, subject_id in enumerate(ordered):
        if index < train_count:
            split = "train"
        elif index < train_count + validation_count:
            split = "validation"
        else:
            split = "test"
        assignment[subject_id] = split
    groups = {name: {sid for sid, split in assignment.items() if split == name} for name in ("train", "validation", "test")}
    if not all(groups.values()):
        raise RuntimeError("분할 결과 중 빈 구간이 있습니다.")
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise RuntimeError("참가자가 둘 이상의 분할에 들어 있습니다.")
    if set(assignment) != set(unique):
        raise RuntimeError("일부 참가자가 분할에서 빠졌습니다.")
    return assignment


def load_manifest(path: Path, contract: dict) -> list[tuple[str, str, np.ndarray]]:
    rows: list[tuple[str, str, np.ndarray]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        subject_id = item.get("subject_id")
        label = item.get("label")
        exercise = item.get("exercise")
        if not subject_id or label not in contract["labels"] or exercise != contract["exercise"]:
            raise ValueError(f"{line_number}행에 subject_id, 계약 라벨, 운동이 필요합니다.")
        if "sequence" in item:
            sequence = np.asarray(item["sequence"], dtype=np.float64)
        elif "array_path" in item:
            array_path = path.parent / item["array_path"]
            if not array_path.is_file():
                array_path = Path(item["array_path"])
            sequence = np.load(array_path, allow_pickle=False)
        else:
            raise ValueError(f"{line_number}행에 sequence 또는 array_path가 필요합니다.")
        rows.append((str(subject_id), str(label), sequence))
    if not rows:
        raise ValueError("매니페스트에 학습 행이 없습니다.")
    return rows


def read_window_sources(path: Path, contract: dict) -> tuple[dict, list[dict]]:
    if contract["label_scope"] == "sequence":
        rows = [
            {"subject_id": subject, "label": label, "sequence": sequence}
            for subject, label, sequence in load_manifest(path, contract)
        ]
        return {}, rows

    meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
    if meta["contract"] != contract:
        raise ValueError("전처리 설정이 학습 또는 평가 설정과 다릅니다.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("전처리 매니페스트가 비어 있습니다.")
    for key in ("video_id", "video_sha256", "array_path"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"전처리 매니페스트의 {key}가 중복되었습니다.")
    if any(row["exercise"] != contract["exercise"] or not row["subject_id"] for row in rows):
        raise ValueError("전처리 매니페스트에 다른 운동 또는 참가자 ID 누락이 있습니다.")
    return meta, rows


def build_windows(path: Path, rows: list[dict], contract: dict) -> tuple[np.ndarray, np.ndarray]:
    chunks, labels = [], []
    window, stride = contract["window"], contract["stride"]
    for row in rows:
        if contract["label_scope"] == "sequence":
            features = feature_matrix(row["sequence"], contract)
            targets = np.full(len(features), contract["labels"].index(row["label"]), dtype=np.int64)
        else:
            array_path = path.parent / row["array_path"]
            if file_sha256(array_path) != row["array_sha256"]:
                raise ValueError(f"전처리 배열 해시가 다릅니다: {row['video_id']}")
            with np.load(array_path, allow_pickle=False) as data:
                features = data["features"]
                targets = data["targets"]
            if features.ndim != 2 or features.shape[1] != input_size(contract):
                raise ValueError(f"특징 차원이 다릅니다: {row['video_id']}")
            if targets.shape != (len(features),) or targets.dtype.kind not in "iu":
                raise ValueError(f"라벨 배열 형식이 다릅니다: {row['video_id']}")
            if np.any((targets < -1) | (targets >= len(contract["labels"]))):
                raise ValueError(f"라벨 범위가 다릅니다: {row['video_id']}")
        if len(features) < window:
            continue
        ends = np.arange(window - 1, len(features), stride)
        invalid = np.r_[0, np.cumsum(~np.isfinite(features).all(axis=1))]
        ends = ends[(targets[ends] >= 0) & (invalid[ends + 1] == invalid[ends + 1 - window])]
        if len(ends):
            frames = np.lib.stride_tricks.sliding_window_view(features, window, axis=0)
            chunks.append(frames[ends + 1 - window].astype(np.float32, copy=False))
            labels.append(targets[ends].astype(np.int64, copy=False))
    if not chunks:
        return np.empty((0, input_size(contract), window), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.concatenate(chunks), np.concatenate(labels)
