from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rl_chess.agent import ChessAgent
from rl_chess.checkpoint import load_checkpoint
from rl_chess.model import ChessPolicyNet


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(device_arg)


def print_board(board: chess.Board) -> None:
    print()
    print(board)
    print()
    print(f"FEN: {board.fen()}")
    print(f"Legal moves: {' '.join(move.uci() for move in board.legal_moves)}")
    print()


def parse_user_move(board: chess.Board, move_text: str) -> chess.Move | None:
    try:
        move = chess.Move.from_uci(move_text.strip())
    except ValueError:
        return None

    if move not in board.legal_moves:
        return None

    return move


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--human-color", choices=["white", "black"], default="white")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    human_color = chess.WHITE if args.human_color == "white" else chess.BLACK

    device = choose_device(args.device)
    model = ChessPolicyNet().to(device)
    load_checkpoint(args.checkpoint, model=model, optimizer=None, device=device)
    model.eval()

    agent = ChessAgent(model, device)
    board = chess.Board()

    print("Enter moves in UCI format, for example: e2e4, g1f3, e7e8q")
    print("Type 'quit' to stop.")

    with torch.no_grad():
        while not board.is_game_over(claim_draw=True):
            print_board(board)

            if board.turn == human_color:
                move_text = input("Your move: ").strip()

                if move_text.lower() in {"quit", "exit"}:
                    print("Stopped.")
                    return

                move = parse_user_move(board, move_text)

                if move is None:
                    print("Illegal or invalid move. Try UCI format like e2e4.")
                    continue

                board.push(move)

            else:
                move = agent.select_move(board, training=False).move
                print(f"AI move: {move.uci()}")
                board.push(move)

    print_board(board)
    print(f"Game over: {board.result(claim_draw=True)}")


if __name__ == "__main__":
    main()
