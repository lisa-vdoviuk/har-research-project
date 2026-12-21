"""Small symmetric temporal convolutional network for offline reconstruction."""

import torch
from torch import nn


class ResidualTemporalBlock(nn.Module):
    """Two same-padded temporal convolutions with a residual connection."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.convolutions = nn.Sequential(
            nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                output_channels,
                output_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(self.convolutions(values) + self.residual(values))


class TemporalConvNet(nn.Module):
    """Map all observed channels to missing channels at every window timestep."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        hidden_channels: int = 32,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_channels < 1 or output_channels < 1 or hidden_channels < 1:
            raise ValueError("Channel counts must be positive.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if not dilations or any(dilation < 1 for dilation in dilations):
            raise ValueError("At least one positive dilation is required.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        blocks = []
        block_input_channels = input_channels
        for dilation in dilations:
            blocks.append(
                ResidualTemporalBlock(
                    block_input_channels,
                    hidden_channels,
                    kernel_size,
                    dilation,
                    dropout,
                )
            )
            block_input_channels = hidden_channels
        self.blocks = nn.Sequential(*blocks)
        self.output = nn.Conv1d(hidden_channels, output_channels, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Accept (batch, time, channels); return (batch, time, targets)."""
        if values.ndim != 3:
            raise ValueError("Expected input with shape (batch, time, channels).")
        encoded = self.blocks(values.transpose(1, 2))
        return self.output(encoded).transpose(1, 2)
