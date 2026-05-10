from __future__ import annotations

from dataclasses import dataclass

import chess
import torch
from torch.distributions import Categorical

from rl_chess.encoding import encode_board
from rl_chess.model import ChessPolicyNet
from rl_chess.moves import ALL_MOVES, legal_move_indices


@dataclass
class MoveDecision:
    move: chess.Move
    log_prob: torch.Tensor | None
    entropy: torch.Tensor | None


class ChessAgent:
    def __init__(self, model: ChessPolicyNet, device: torch.device):
        self.model = model
        self.device = device

    def select_move(
        self,
        board: chess.Board,
        *,
        training: bool,
        temperature: float = 1.0,
    ) -> MoveDecision:
        legal_indices = legal_move_indices(board)

        if not legal_indices:
            raise RuntimeError("Cannot select a move from a terminal board.")

        state = torch.tensor(
            encode_board(board),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        logits = self.model(state).squeeze(0)

        legal_index_tensor = torch.tensor(
            legal_indices,
            dtype=torch.long,
            device=self.device,
        )

        legal_logits = logits[legal_index_tensor]

        if temperature <= 0:
            raise ValueError("temperature must be greater than 0")

        legal_logits = legal_logits / temperature

        if training:
            dist = Categorical(logits=legal_logits)
            sampled_local_index = dist.sample()
            selected_policy_index = legal_index_tensor[sampled_local_index].item()

            return MoveDecision(
                move=ALL_MOVES[selected_policy_index],
                log_prob=dist.log_prob(sampled_local_index),
                entropy=dist.entropy(),
            )

        selected_local_index = torch.argmax(legal_logits).item()
        selected_policy_index = legal_index_tensor[selected_local_index].item()

        return MoveDecision(
            move=ALL_MOVES[selected_policy_index],
            log_prob=None,
            entropy=None,
        )
