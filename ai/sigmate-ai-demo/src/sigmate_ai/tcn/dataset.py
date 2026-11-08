"""Participant-level splits. A subject is never placed in more than one split."""

import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np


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
            sequence = np.load(item["array_path"])
        else:
            raise ValueError(f"{line_number}행에 sequence 또는 array_path가 필요합니다.")
        rows.append((str(subject_id), str(label), sequence))
    if not rows:
        raise ValueError("매니페스트에 학습 행이 없습니다.")
    return rows
