"""Convolutional Recurrent Neural Network (CRNN) with Connectionist Temporal Classification (CTC).

Architectural Highlights:
- Deep 7-layer CNN Feature Extractor with Batch Normalization
- Map-to-Sequence layer collapsing height dimension (32 -> 1)
- 2-layer Bidirectional GRU (BiGRU) sequence model
- Linear classification head yielding log-probabilities per time-step
- RTL-aware sequence processing option for Arabic script
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """Deep CRNN model for handwritten manuscript text line transcription."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        is_rtl: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.is_rtl = is_rtl

        # CNN Feature Extractor
        # Input: (B, 1, 32, W)
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> (B, 64, 16, W/2)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # -> (B, 128, 8, W/4)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # -> (B, 256, 4, W/4)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # -> (B, 512, 2, W/4)

        self.conv6 = nn.Conv2d(512, 512, kernel_size=2, padding=0)  # -> (B, 512, 1, W/4 - 1)
        self.bn6 = nn.BatchNorm2d(512)

        # Recurrent Sequence Model
        rnn_input_size = 512
        self.rnn = nn.GRU(
            input_size=rnn_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=False,
        )

        # Classification Head
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, in_channels, 32, W)
        Returns:
            Log-probabilities of shape (T, B, num_classes) for CTCLoss
        """
        # CNN Feature Extraction
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(F.relu(self.bn4(self.conv4(x))))
        x = self.pool4(F.relu(self.bn5(self.conv5(x))))
        x = F.relu(self.bn6(self.conv6(x)))  # (B, 512, 1, W')

        # Map to Sequence: (B, C, 1, W') -> (W', B, C)
        B, C, H, W_seq = x.size()
        assert H == 1, f"Expected height=1 after CNN, got {H}"
        x = x.squeeze(2)  # (B, C, W_seq)
        x = x.permute(2, 0, 1)  # (W_seq, B, C) = (T, B, C)

        # For Arabic script, option to orient time steps consistently
        if self.is_rtl:
            x = torch.flip(x, dims=[0])

        # Recurrent layers
        recurrent_out, _ = self.rnn(x)  # (T, B, hidden_size * 2)

        # Fully connected projection
        logits = self.fc(recurrent_out)  # (T, B, num_classes)

        # Log softmax for CTC loss
        log_probs = F.log_softmax(logits, dim=2)
        return log_probs
