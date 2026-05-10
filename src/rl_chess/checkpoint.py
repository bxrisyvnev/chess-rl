from __future__ import annotations

from pathlib import Path

import torch

from rl_chess.model import ChessPolicyNet


def save_checkpoint(
    path: Path,
    *,
    model: ChessPolicyNet,
    optimizer: torch.optim.Optimizer,
    game_number: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "game_number": game_number,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    *,
    model: ChessPolicyNet,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device,
) -> int:
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return int(checkpoint.get("game_number", 0))


def list_training_checkpoints(checkpoint_dir: Path) -> list[Path]:
    """Return numbered game checkpoints sorted by game number."""

    if not checkpoint_dir.exists():
        return []

    def checkpoint_number(path: Path) -> int:
        try:
            return int(path.stem.split("_")[1])
        except Exception:
            return -1

    checkpoints = [
        path
        for path in checkpoint_dir.glob("game_*.pt")
        if checkpoint_number(path) >= 0
    ]

    return sorted(checkpoints, key=checkpoint_number)
