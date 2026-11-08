"""Causal temporal convolutional network.

The block follows the causal TCN layout described by Bai, Kolter, and Koltun
(2018). Constructing this module does not create weights trained on exercise
data. Importing it requires PyTorch.
"""

import torch
from torch import nn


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
