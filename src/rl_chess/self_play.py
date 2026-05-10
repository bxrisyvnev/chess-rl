from __future__ import annotations

from dataclasses import dataclass

import chess
import torch

from rl_chess.agent import ChessAgent
from rl_chess.random_bot import select_random_move


@dataclass
class RewardConfig:
    terminal_win_reward: float = 1.00
    terminal_loss_reward: float = -1.00
    draw_penalty: float = -0.25
    stalemate_penalty: float = -0.20
    unfinished_equal_penalty: float = -0.20

    material_reward_coef: float = 0.08
    check_bonus: float = 0.03
    checkmate_bonus: float = 1.00
    promotion_bonus: float = 0.20
    repetition_penalty: float = -0.03
    fifty_move_penalty: float = -0.02

    material_reward_scale: float = 10.0
    max_material_reward: float = 0.60


@dataclass
class GameTrajectory:
    log_probs: list[torch.Tensor]
    entropies: list[torch.Tensor]
    rewards: list[float]
    result: str
    plies: int
    learner_color: bool | None
    opponent_kind: str


PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def material_score(board: chess.Board) -> float:
    """Positive means white is ahead, negative means black is ahead."""

    score = 0.0

    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == chess.WHITE else -value

    return score


def side_sign(color: bool) -> float:
    return 1.0 if color == chess.WHITE else -1.0


def terminal_reward_for_color(
    *,
    result: str,
    color: bool,
    board: chess.Board,
    reward_config: RewardConfig,
) -> float:
    """Final reward from the perspective of the side that made a move."""

    if result == "1-0":
        return (
            reward_config.terminal_win_reward
            if color == chess.WHITE
            else reward_config.terminal_loss_reward
        )

    if result == "0-1":
        return (
            reward_config.terminal_win_reward
            if color == chess.BLACK
            else reward_config.terminal_loss_reward
        )

    if result == "1/2-1/2":
        if board.is_stalemate():
            return reward_config.stalemate_penalty
        return reward_config.draw_penalty

    # Game stopped because max plies was reached.
    material = material_score(board)

    if abs(material) < 0.01:
        return reward_config.unfinished_equal_penalty

    # Convert white material advantage to this side's perspective.
    side_material = material * side_sign(color)
    scaled = side_material / reward_config.material_reward_scale

    return max(
        min(scaled, reward_config.max_material_reward),
        -reward_config.max_material_reward,
    )


def shaped_move_reward(
    *,
    board_before: chess.Board,
    board_after: chess.Board,
    move: chess.Move,
    mover_color: bool,
    reward_config: RewardConfig,
) -> float:
    """Reward immediately caused by one move, from mover's perspective.

    This gives useful learning signal before the game ends:
    - winning material is good
    - giving check is slightly good
    - promoting is good
    - immediate checkmate is very good
    - repetition/fifty-move drifting is slightly bad
    """

    reward = 0.0

    before_material = material_score(board_before)
    after_material = material_score(board_after)
    material_delta_for_mover = (after_material - before_material) * side_sign(mover_color)

    reward += reward_config.material_reward_coef * material_delta_for_mover

    if board_after.is_checkmate():
        reward += reward_config.checkmate_bonus
    elif board_after.is_check():
        reward += reward_config.check_bonus

    if move.promotion is not None:
        reward += reward_config.promotion_bonus

    if board_after.can_claim_threefold_repetition():
        reward += reward_config.repetition_penalty

    if board_after.can_claim_fifty_moves():
        reward += reward_config.fifty_move_penalty

    return reward


def discounted_returns(
    *,
    immediate_rewards: list[float],
    move_colors: list[bool],
    result: str,
    board: chess.Board,
    reward_config: RewardConfig,
    gamma: float,
) -> list[float]:
    """Combine local move rewards with final result using discounted returns."""

    if not immediate_rewards:
        return []

    rewards = list(immediate_rewards)

    # Add the terminal reward to the final trained move for each side.
    # Then discount it backward through that side's earlier moves.
    last_index_for_color: dict[bool, int] = {}

    for idx, color in enumerate(move_colors):
        last_index_for_color[color] = idx

    for color, idx in last_index_for_color.items():
        rewards[idx] += terminal_reward_for_color(
            result=result,
            color=color,
            board=board,
            reward_config=reward_config,
        )

    returns = [0.0 for _ in rewards]
    running_by_color = {
        chess.WHITE: 0.0,
        chess.BLACK: 0.0,
    }

    for idx in range(len(rewards) - 1, -1, -1):
        color = move_colors[idx]
        running_by_color[color] = rewards[idx] + gamma * running_by_color[color]
        returns[idx] = running_by_color[color]

    return returns


def play_training_game(
    learner: ChessAgent,
    *,
    max_plies: int,
    temperature: float,
    reward_config: RewardConfig,
    gamma: float,
    opponent_kind: str,
    learner_color: bool | None = None,
    checkpoint_opponent: ChessAgent | None = None,
) -> GameTrajectory:
    """Play one training game.

    opponent_kind:
    - "self": current model plays both sides and learns from both sides.
    - "random": current model learns only from learner_color.
    - "checkpoint": current model learns only from learner_color while old model is frozen.
    """

    if opponent_kind not in {"self", "random", "checkpoint"}:
        raise ValueError(f"Unknown opponent_kind: {opponent_kind}")

    if opponent_kind != "self" and learner_color is None:
        raise ValueError("learner_color is required when opponent is not self.")

    if opponent_kind == "checkpoint" and checkpoint_opponent is None:
        raise ValueError("checkpoint_opponent is required for checkpoint games.")

    board = chess.Board()

    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    move_colors: list[bool] = []
    immediate_rewards: list[float] = []

    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        side_to_move = board.turn

        if opponent_kind == "self":
            board_before = board.copy(stack=False)

            decision = learner.select_move(
                board,
                training=True,
                temperature=temperature,
            )

            assert decision.log_prob is not None
            assert decision.entropy is not None

            board.push(decision.move)
            board_after = board.copy(stack=False)

            log_probs.append(decision.log_prob)
            entropies.append(decision.entropy)
            move_colors.append(side_to_move)
            immediate_rewards.append(
                shaped_move_reward(
                    board_before=board_before,
                    board_after=board_after,
                    move=decision.move,
                    mover_color=side_to_move,
                    reward_config=reward_config,
                )
            )
            continue

        # Non-self games: only learner moves are trained.
        if side_to_move == learner_color:
            board_before = board.copy(stack=False)

            decision = learner.select_move(
                board,
                training=True,
                temperature=temperature,
            )

            assert decision.log_prob is not None
            assert decision.entropy is not None

            board.push(decision.move)
            board_after = board.copy(stack=False)

            log_probs.append(decision.log_prob)
            entropies.append(decision.entropy)
            move_colors.append(side_to_move)
            immediate_rewards.append(
                shaped_move_reward(
                    board_before=board_before,
                    board_after=board_after,
                    move=decision.move,
                    mover_color=side_to_move,
                    reward_config=reward_config,
                )
            )

        elif opponent_kind == "random":
            board.push(select_random_move(board))

        else:
            assert checkpoint_opponent is not None
            with torch.no_grad():
                opponent_move = checkpoint_opponent.select_move(
                    board,
                    training=False,
                ).move
            board.push(opponent_move)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        result = "max-plies"

    rewards = discounted_returns(
        immediate_rewards=immediate_rewards,
        move_colors=move_colors,
        result=result,
        board=board,
        reward_config=reward_config,
        gamma=gamma,
    )

    return GameTrajectory(
        log_probs=log_probs,
        entropies=entropies,
        rewards=rewards,
        result=result,
        plies=len(move_colors),
        learner_color=learner_color,
        opponent_kind=opponent_kind,
    )
