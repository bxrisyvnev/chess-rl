from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_chess.moves import MOVE_COUNT


class ChessPolicyNet(nn.Module):
    """Small convolutional policy network.

    Input:  (batch, 18, 8, 8)
    Output: (batch, MOVE_COUNT)
    """

    def __init__(self, move_count: int = MOVE_COUNT):
        super().__init__()

        self.conv1 = nn.Conv2d(18, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.policy = nn.Linear(512, move_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))

        return self.policy(x)
