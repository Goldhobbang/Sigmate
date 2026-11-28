"""Confidence gates and a causal time grid shared by video and webcam."""

import numpy as np

from sigmate_ai.landmarks import index_of
from sigmate_ai.tcn.features import feature_matrix


class PoseSampler:
    def __init__(self, contract: dict) -> None:
        self.contract = contract
        joints = set(contract["feature_joints"])
        for angle in contract["angles"]:
            joints.update(angle["points"])
        self.required = sorted(map(index_of, joints))
        self.torso = tuple(map(index_of, ("left_hip", "right_hip", "left_shoulder", "right_shoulder")))
        self.reset()

    def reset(self) -> None:
        self.origin = None
        self.previous_time = None
        self.previous = None
        self.index = 0

    def _features(self, image, world) -> np.ndarray | None:
        if len(image) != 33 or len(world) != 33:
            return None
        for index in self.required:
            point = image[index]
            if not (
                point.visibility is not None and point.visibility >= self.contract["min_visibility"]
                and point.presence is not None and point.presence >= self.contract["min_presence"]
                and 0 <= point.x <= 1 and 0 <= point.y <= 1
            ):
                return None
        xyz = np.array([(point.x, point.y, point.z) for point in world])
        if not np.isfinite(xyz[self.required]).all():
            return None
        left_hip, right_hip, left_shoulder, right_shoulder = xyz[list(self.torso)]
        if np.linalg.norm((left_shoulder + right_shoulder - left_hip - right_hip) / 2) <= 1e-6:
            return None
        features = feature_matrix(xyz[None, :, :], self.contract)[0].astype(np.float32)
        return features if np.isfinite(features).all() else None

    def push(self, time_ms: float, image, world):
        if self.previous_time is not None and time_ms <= self.previous_time:
            raise ValueError("프레임 타임스탬프는 증가해야 합니다.")
        current = self._features(image, world)
        if self.origin is None:
            self.origin = time_ms
        period = 1000 / self.contract["sample_hz"]
        sample_time = self.origin + self.index * period
        while sample_time <= time_ms + 1e-6:
            if abs(sample_time - time_ms) <= 1e-6:
                sample = current
            elif sample_time - self.previous_time <= self.contract["max_sample_age_ms"]:
                sample = self.previous
            else:
                sample = None
            yield sample_time, sample
            self.index += 1
            sample_time = self.origin + self.index * period
        self.previous_time = time_ms
        self.previous = current
