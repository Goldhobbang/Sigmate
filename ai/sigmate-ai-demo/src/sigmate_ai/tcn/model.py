"""Causal temporal convolutional network.

The block follows the causal TCN layout described by Bai, Kolter, and Koltun
(2018). Constructing this module does not create weights trained on exercise
data. Importing it requires PyTorch.
"""

from pathlib import Path
from pickle import UnpicklingError

import torch
from torch import nn

from sigmate_ai.tcn.features import input_size


class _Chomp1d(nn.Module):
    def __init__(self, chomp: int) -> None:
        super().__init__()
        self.chomp = chomp

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.chomp == 0:
            return value
        return value[:, :, : -self.chomp].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.out = nn.ReLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value if self.downsample is None else self.downsample(value)
        return self.out(self.net(value) + residual)


class ExerciseTCN(nn.Module):
    @classmethod
    def from_contract(cls, contract: dict) -> "ExerciseTCN":
        return cls(
            input_size=input_size(contract),
            channels=contract["channels"],
            num_classes=len(contract["labels"]),
            kernel_size=contract["kernel_size"],
            dropout=contract["dropout"],
        )

    def __init__(
        self,
        input_size: int,
        channels: list[int],
        num_classes: int,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks = []
        in_channels = input_size
        for index, out_channels in enumerate(channels):
            blocks.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    dilation=2**index,
                    dropout=dropout,
                )
            )
            in_channels = out_channels
        self.network = nn.Sequential(*blocks)
        self.classifier = nn.Conv1d(in_channels, num_classes, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.network(value))


def load_checkpoint(path: Path, contract: dict) -> tuple[ExerciseTCN, dict]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, UnpicklingError) as exc:
        raise ValueError("체크포인트를 가중치 전용 형식으로 읽을 수 없습니다.") from exc
    expected_labels = {label: index for index, label in enumerate(contract["labels"])}
    if (
        not isinstance(payload, dict)
        or payload.get("contract") != contract
        or payload.get("model_version") != contract["model_version"]
        or payload.get("label_to_index") != expected_labels
        or payload.get("input_size", input_size(contract)) != input_size(contract)
    ):
        raise ValueError("체크포인트의 TCN 모델 또는 전처리 설정이 일치하지 않습니다.")
    model = ExerciseTCN.from_contract(contract)
    model.load_state_dict(payload["state_dict"])
    return model.eval(), payload
