from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import chess
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rl_chess.agent import ChessAgent
from rl_chess.checkpoint import load_checkpoint
from rl_chess.model import ChessPolicyNet
from rl_chess.random_bot import select_random_move


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(device_arg)


def play_game(agent: ChessAgent, ai_color: bool, max_plies: int) -> str:
    board = chess.Board()

    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        if board.turn == ai_color:
            move = agent.select_move(board, training=False).move
        else:
            move = select_random_move(board)

        board.push(move)

    if board.is_game_over(claim_draw=True):
        return board.result(claim_draw=True)

    return "max-plies"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    device = choose_device(args.device)
    model = ChessPolicyNet().to(device)
    load_checkpoint(args.checkpoint, model=model, optimizer=None, device=device)
    model.eval()

    agent = ChessAgent(model, device)

    ai_wins = 0
    random_wins = 0
    draws = 0
    max_plies = 0

    with torch.no_grad():
        for game_idx in range(args.games):
            ai_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
            result = play_game(agent, ai_color, args.max_plies)

            if result == "1-0":
                if ai_color == chess.WHITE:
                    ai_wins += 1
                else:
                    random_wins += 1
            elif result == "0-1":
                if ai_color == chess.BLACK:
                    ai_wins += 1
                else:
                    random_wins += 1
            elif result == "max-plies":
                max_plies += 1
            else:
                draws += 1

            print(f"game={game_idx + 1} ai_color={'white' if ai_color else 'black'} result={result}")

    print()
    print(f"AI wins:       {ai_wins}")
    print(f"Random wins:   {random_wins}")
    print(f"Draws:         {draws}")
    print(f"Max-ply games: {max_plies}")


if __name__ == "__main__":
    main()
