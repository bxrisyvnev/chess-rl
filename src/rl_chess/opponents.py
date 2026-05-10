from __future__ import annotations

import random
from pathlib import Path

import torch

from rl_chess.agent import ChessAgent
from rl_chess.checkpoint import list_training_checkpoints, load_checkpoint
from rl_chess.model import ChessPolicyNet


def choose_opponent_kind(
    *,
    self_play_ratio: float,
    random_ratio: float,
    checkpoint_ratio: float,
    checkpoint_available: bool,
) -> str:
    """Choose self/random/checkpoint according to ratios.

    If no checkpoint opponent exists yet, checkpoint probability is folded
    back into self-play.
    """

    if self_play_ratio < 0 or random_ratio < 0 or checkpoint_ratio < 0:
        raise ValueError("Opponent ratios must be non-negative.")

    if not checkpoint_available:
        self_play_ratio += checkpoint_ratio
        checkpoint_ratio = 0.0

    total = self_play_ratio + random_ratio + checkpoint_ratio

    if total <= 0:
        raise ValueError("At least one opponent ratio must be greater than 0.")

    x = random.random() * total

    if x < self_play_ratio:
        return "self"

    x -= self_play_ratio

    if x < random_ratio:
        return "random"

    return "checkpoint"


def sample_checkpoint_path(
    checkpoint_dir: Path,
    *,
    max_opponent_checkpoints: int,
) -> Path | None:
    checkpoints = list_training_checkpoints(checkpoint_dir)

    if not checkpoints:
        return None

    # Prefer recent checkpoints, but still randomly pick among them.
    candidates = checkpoints[-max_opponent_checkpoints:]
    return random.choice(candidates)


def load_frozen_checkpoint_agent(
    path: Path,
    *,
    device: torch.device,
) -> ChessAgent:
    model = ChessPolicyNet().to(device)
    load_checkpoint(path, model=model, optimizer=None, device=device)
    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    return ChessAgent(model, device)
