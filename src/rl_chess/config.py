from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    games: int = 200
    max_plies: int = 300
    learning_rate: float = 1e-4
    gamma: float = 0.99
    entropy_coef: float = 0.01
    temperature: float = 1.0
    save_every: int = 50
    checkpoint_dir: Path = Path("checkpoints")
    device: str = "auto"
    seed: int = 42
    resume: bool = True

    # Opponent-pool training ratios.
    self_play_ratio: float = 0.50
    random_ratio: float = 0.25
    checkpoint_ratio: float = 0.25
    max_opponent_checkpoints: int = 8

    # Better shaped rewards.
    terminal_win_reward: float = 1.00
    terminal_loss_reward: float = -1.00
    draw_penalty: float = -0.25
    stalemate_penalty: float = -0.20
    unfinished_equal_penalty: float = -0.20

    # Local move-shaping rewards.
    material_reward_coef: float = 0.08
    check_bonus: float = 0.03
    checkmate_bonus: float = 1.00
    promotion_bonus: float = 0.20
    repetition_penalty: float = -0.03
    fifty_move_penalty: float = -0.02

    # Max-ply evaluation reward.
    material_reward_scale: float = 10.0
    max_material_reward: float = 0.60

    # Stabilizes policy-gradient updates.
    normalize_returns: bool = True
