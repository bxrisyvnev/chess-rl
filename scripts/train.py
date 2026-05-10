from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rl_chess.agent import ChessAgent
from rl_chess.checkpoint import load_checkpoint, save_checkpoint
from rl_chess.config import TrainConfig
from rl_chess.model import ChessPolicyNet
from rl_chess.opponents import (
    choose_opponent_kind,
    load_frozen_checkpoint_agent,
    sample_checkpoint_path,
)
from rl_chess.self_play import RewardConfig, play_training_game


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(device_arg)


def update_model(
    *,
    trajectory,
    optimizer: torch.optim.Optimizer,
    entropy_coef: float,
    normalize_returns: bool,
    device: torch.device,
) -> float:
    if not trajectory.log_probs:
        return 0.0

    returns = torch.tensor(
        trajectory.rewards,
        dtype=torch.float32,
        device=device,
    )

    if normalize_returns and returns.numel() > 1:
        std = returns.std(unbiased=False)
        if float(std.detach().cpu()) > 1e-8:
            returns = (returns - returns.mean()) / (std + 1e-8)

    log_probs = torch.stack(trajectory.log_probs)
    entropies = torch.stack(trajectory.entropies)

    policy_loss = -(log_probs * returns).mean()
    entropy_bonus = entropies.mean()
    loss = policy_loss - entropy_coef * entropy_bonus

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for group in optimizer.param_groups for p in group["params"]],
        max_norm=1.0,
    )
    optimizer.step()

    return float(loss.detach().cpu())


def train(config: TrainConfig) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    device = choose_device(config.device)

    model = ChessPolicyNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    learner = ChessAgent(model, device)

    latest_path = config.checkpoint_dir / "latest.pt"

    start_game = 0

    if config.resume and latest_path.exists():
        start_game = load_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        print(f"Resumed from {latest_path} at game {start_game}")

    reward_config = RewardConfig(
        terminal_win_reward=config.terminal_win_reward,
        terminal_loss_reward=config.terminal_loss_reward,
        draw_penalty=config.draw_penalty,
        stalemate_penalty=config.stalemate_penalty,
        unfinished_equal_penalty=config.unfinished_equal_penalty,
        material_reward_coef=config.material_reward_coef,
        check_bonus=config.check_bonus,
        checkmate_bonus=config.checkmate_bonus,
        promotion_bonus=config.promotion_bonus,
        repetition_penalty=config.repetition_penalty,
        fifty_move_penalty=config.fifty_move_penalty,
        material_reward_scale=config.material_reward_scale,
        max_material_reward=config.max_material_reward,
    )

    stats = {
        "self": 0,
        "random": 0,
        "checkpoint": 0,
        "1-0": 0,
        "0-1": 0,
        "1/2-1/2": 0,
        "max-plies": 0,
    }

    end_game = start_game + config.games
    progress = trange(start_game + 1, end_game + 1, desc="training", unit="game")

    for game_number in progress:
        model.train()

        checkpoint_path = sample_checkpoint_path(
            config.checkpoint_dir,
            max_opponent_checkpoints=config.max_opponent_checkpoints,
        )

        opponent_kind = choose_opponent_kind(
            self_play_ratio=config.self_play_ratio,
            random_ratio=config.random_ratio,
            checkpoint_ratio=config.checkpoint_ratio,
            checkpoint_available=checkpoint_path is not None,
        )

        learner_color = None
        checkpoint_opponent = None

        if opponent_kind != "self":
            learner_color = random.choice([True, False])

        if opponent_kind == "checkpoint":
            assert checkpoint_path is not None
            checkpoint_opponent = load_frozen_checkpoint_agent(
                checkpoint_path,
                device=device,
            )

        trajectory = play_training_game(
            learner,
            max_plies=config.max_plies,
            temperature=config.temperature,
            reward_config=reward_config,
            gamma=config.gamma,
            opponent_kind=opponent_kind,
            learner_color=learner_color,
            checkpoint_opponent=checkpoint_opponent,
        )

        loss_value = update_model(
            trajectory=trajectory,
            optimizer=optimizer,
            entropy_coef=config.entropy_coef,
            normalize_returns=config.normalize_returns,
            device=device,
        )

        stats[trajectory.opponent_kind] += 1
        stats[trajectory.result] = stats.get(trajectory.result, 0) + 1

        progress.set_postfix(
            opp=trajectory.opponent_kind,
            result=trajectory.result,
            plies=trajectory.plies,
            loss=f"{loss_value:.4f}",
            selfplay=stats["self"],
            rnd=stats["random"],
            old=stats["checkpoint"],
            max=stats["max-plies"],
        )

        if game_number % config.save_every == 0:
            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                game_number=game_number,
            )
            save_checkpoint(
                config.checkpoint_dir / f"game_{game_number}.pt",
                model=model,
                optimizer=optimizer,
                game_number=game_number,
            )

    save_checkpoint(
        latest_path,
        model=model,
        optimizer=optimizer,
        game_number=end_game,
    )

    save_checkpoint(
        config.checkpoint_dir / f"game_{end_game}.pt",
        model=model,
        optimizer=optimizer,
        game_number=end_game,
    )

    print()
    print(f"Saved latest checkpoint to {latest_path}")
    print(f"Total trained games: {end_game}")
    print("Training stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")

    parser.add_argument("--self-play-ratio", type=float, default=0.50)
    parser.add_argument("--random-ratio", type=float, default=0.25)
    parser.add_argument("--checkpoint-ratio", type=float, default=0.25)
    parser.add_argument("--max-opponent-checkpoints", type=int, default=8)

    parser.add_argument("--terminal-win-reward", type=float, default=1.00)
    parser.add_argument("--terminal-loss-reward", type=float, default=-1.00)
    parser.add_argument("--draw-penalty", type=float, default=-0.25)
    parser.add_argument("--stalemate-penalty", type=float, default=-0.20)
    parser.add_argument("--unfinished-equal-penalty", type=float, default=-0.20)

    parser.add_argument("--material-reward-coef", type=float, default=0.08)
    parser.add_argument("--check-bonus", type=float, default=0.03)
    parser.add_argument("--checkmate-bonus", type=float, default=1.00)
    parser.add_argument("--promotion-bonus", type=float, default=0.20)
    parser.add_argument("--repetition-penalty", type=float, default=-0.03)
    parser.add_argument("--fifty-move-penalty", type=float, default=-0.02)

    parser.add_argument("--material-reward-scale", type=float, default=10.0)
    parser.add_argument("--max-material-reward", type=float, default=0.60)
    parser.add_argument("--no-normalize-returns", action="store_true")

    args = parser.parse_args()

    return TrainConfig(
        games=args.games,
        max_plies=args.max_plies,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        temperature=args.temperature,
        save_every=args.save_every,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        seed=args.seed,
        resume=not args.no_resume,
        self_play_ratio=args.self_play_ratio,
        random_ratio=args.random_ratio,
        checkpoint_ratio=args.checkpoint_ratio,
        max_opponent_checkpoints=args.max_opponent_checkpoints,
        terminal_win_reward=args.terminal_win_reward,
        terminal_loss_reward=args.terminal_loss_reward,
        draw_penalty=args.draw_penalty,
        stalemate_penalty=args.stalemate_penalty,
        unfinished_equal_penalty=args.unfinished_equal_penalty,
        material_reward_coef=args.material_reward_coef,
        check_bonus=args.check_bonus,
        checkmate_bonus=args.checkmate_bonus,
        promotion_bonus=args.promotion_bonus,
        repetition_penalty=args.repetition_penalty,
        fifty_move_penalty=args.fifty_move_penalty,
        material_reward_scale=args.material_reward_scale,
        max_material_reward=args.max_material_reward,
        normalize_returns=not args.no_normalize_returns,
    )


if __name__ == "__main__":
    train(parse_args())
