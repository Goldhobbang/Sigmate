"""Live phase inference and ordered repetition counting for frame TCNs."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sigmate_ai.model_asset import MODEL_SHA256
from sigmate_ai.tcn.features import load_contract
from sigmate_ai.tcn.model import load_checkpoint
from sigmate_ai.tcn.sampling import PoseSampler


@dataclass(frozen=True)
class Prediction:
    label: str | None
    probability: float
    latency_ms: float


class LiveTCN:
    def __init__(self, contract_path: Path, checkpoint: Path, runtime: dict) -> None:
        self.contract = load_contract(contract_path)
        if self.contract["label_scope"] != "frame":
            raise ValueError("실시간 TCN에는 프레임 단위 설정이 필요합니다.")
        self.model, payload = load_checkpoint(checkpoint, self.contract)
        metadata = payload.get("dataset_metadata", {})
        expected = {
            "contract": self.contract, "pose_runtime": runtime, "pose_model_sha256": MODEL_SHA256,
        }
        if metadata != expected:
            raise ValueError("Pose Landmarker 설정 또는 가중치 버전이 학습과 다릅니다.")
        self.sampler = PoseSampler(self.contract)
        self.features = deque(maxlen=self.contract["window"])
        self.settings = self.contract["live"]
        self.reset()

    def _clear_phase(self) -> None:
        self.confirmed = None
        self.pending = None
        self.pending_count = 0
        self.started = None
        self.ready_seen = False
        self.progress = 0
        self.prediction = None

    def reset(self) -> None:
        self.sampler.reset()
        self.features.clear()
        self.sample_count = 0
        self.repetitions = 0
        self._clear_phase()

    def _observe(self, label: str | None, time_ms: float) -> None:
        if self.started is not None and time_ms - self.started > self.settings["max_rep_ms"]:
            self._clear_phase()
        if label is None:
            self.pending = None
            self.pending_count = 0
            return
        if label == self.pending:
            self.pending_count += 1
        else:
            self.pending, self.pending_count = label, 1
        if self.pending_count < self.settings["confirm_predictions"] or label == self.confirmed:
            return
        self.confirmed = label
        if label == "ready":
            if self.progress == 3 and time_ms - self.started >= self.settings["min_rep_ms"]:
                self.repetitions += 1
            self.ready_seen = True
            self.progress = 0
            self.started = None
        elif label == "descending" and self.ready_seen:
            self.ready_seen = False
            self.progress = 1
            self.started = time_ms
        elif (label, self.progress) in {("bottom", 1), ("ascending", 2)}:
            self.progress += 1
        else:
            self.progress = 0
            self.started = None
            self.ready_seen = False

    def update(self, time_ms: float, image, world) -> Prediction | None:
        samples = list(self.sampler.push(time_ms, image, world))
        if self.sampler.previous is None:
            self.features.clear()
            self._clear_phase()
        for sample_time, frame in samples:
            self.sample_count += 1
            if frame is None or self.sampler.previous is None:
                self.features.clear()
                self._clear_phase()
                continue
            self.features.append(frame)
            if len(self.features) < self.contract["window"]:
                continue
            if (self.sample_count - self.contract["window"]) % self.contract["stride"]:
                continue
            started = perf_counter()
            batch = torch.from_numpy(np.stack(self.features).T.copy()).unsqueeze(0)
            with torch.inference_mode():
                scores = self.model(batch)[0, :, -1].softmax(dim=0)
                probability, index = scores.max(dim=0)
            elapsed_ms = (perf_counter() - started) * 1000
            confidence = probability.item()
            label = self.contract["labels"][index.item()] if confidence >= self.settings["min_probability"] else None
            self._observe(label, sample_time)
            self.prediction = Prediction(self.confirmed if label == self.confirmed else None, confidence, elapsed_ms)
        return self.prediction
