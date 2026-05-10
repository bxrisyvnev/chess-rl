from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rl_chess.checkpoint import load_checkpoint, save_checkpoint
from rl_chess.encoding import encode_board
from rl_chess.model import ChessPolicyNet
from rl_chess.moves import MOVE_TO_INDEX


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def should_keep_move(board: chess.Board, side: str) -> bool:
    if side == "both":
        return True
    if side == "white":
        return board.turn == chess.WHITE
    if side == "black":
        return board.turn == chess.BLACK
    raise ValueError(f"Unknown side filter: {side}")


def iter_pgn_positions(pgn_paths: list[Path], *, side: str, max_positions: int | None, shuffle_files: bool) -> Iterator[tuple[np.ndarray, int]]:
    yielded = 0
    paths = list(pgn_paths)
    if shuffle_files:
        random.shuffle(paths)

    for pgn_path in paths:
        with pgn_path.open("r", encoding="utf-8", errors="replace") as handle:
            while True:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                board = game.board()
                for move in game.mainline_moves():
                    if should_keep_move(board, side):
                        move_index = MOVE_TO_INDEX.get(move.uci())
                        if move_index is not None and move in board.legal_moves:
                            yield encode_board(board), move_index
                            yielded += 1
                            if max_positions is not None and yielded >= max_positions:
                                return
                    board.push(move)


def batch_iterator(examples: Iterator[tuple[np.ndarray, int]], *, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    states: list[np.ndarray] = []
    targets: list[int] = []
    for state, target in examples:
        states.append(state)
        targets.append(target)
        if len(states) >= batch_size:
            yield torch.tensor(np.stack(states), dtype=torch.float32), torch.tensor(targets, dtype=torch.long)
            states.clear(); targets.clear()
    if states:
        yield torch.tensor(np.stack(states), dtype=torch.float32), torch.tensor(targets, dtype=torch.long)


def find_pgn_files(pgn_args: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in pgn_args:
        if path.is_dir():
            files.extend(sorted(path.glob("*.pgn")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"PGN path does not exist: {path}")
    if not files:
        raise FileNotFoundError("No .pgn files found.")
    return files


def train_pgn(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    pgn_files = find_pgn_files(args.pgn)
    print("PGN files:")
    for pgn_file in pgn_files:
        print(f"  {pgn_file}")

    model = ChessPolicyNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    checkpoint_path = args.checkpoint_dir / "latest.pt"
    start_step = 0
    if args.resume and checkpoint_path.exists():
        start_step = load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, device=device)
        print(f"Resumed from {checkpoint_path} at step/game number {start_step}")

    global_step = start_step
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        examples = iter_pgn_positions(pgn_files, side=args.side, max_positions=args.max_positions, shuffle_files=args.shuffle_files)
        batches = batch_iterator(examples, batch_size=args.batch_size)
        progress = tqdm(batches, desc=f"pgn epoch {epoch}/{args.epochs}", unit="batch")
        seen_positions = 0; correct_total = 0; loss_total = 0.0; batch_count = 0

        for states_cpu, targets_cpu in progress:
            states = states_cpu.to(device); targets = targets_cpu.to(device)
            logits = model(states)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                correct = (torch.argmax(logits, dim=1) == targets).sum().item()
            batch_size = targets.numel()
            seen_positions += batch_size; correct_total += correct; loss_total += float(loss.detach().cpu()); batch_count += 1; global_step += 1
            progress.set_postfix(loss=f"{loss_total/max(batch_count,1):.4f}", acc=f"{correct_total/max(seen_positions,1):.3f}", pos=seen_positions, step=global_step)

            if args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, game_number=global_step)
                save_checkpoint(args.checkpoint_dir / f"pgn_step_{global_step}.pt", model=model, optimizer=optimizer, game_number=global_step)

        print(f"Epoch {epoch} finished: positions={seen_positions}, accuracy={correct_total/max(seen_positions,1):.3f}, loss={loss_total/max(batch_count,1):.4f}")
        save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, game_number=global_step)
        save_checkpoint(args.checkpoint_dir / f"pgn_epoch_{epoch}_step_{global_step}.pt", model=model, optimizer=optimizer, game_number=global_step)

    print(f"Saved pretrained checkpoint to {checkpoint_path}")
    print("Continue RL with: python scripts/train.py --games 10000 --max-plies 600 --save-every 500")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn", type=Path, nargs="+", required=True, help="One or more PGN files or folders containing .pgn files.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--side", choices=["both", "white", "black"], default="both")
    parser.add_argument("--shuffle-files", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    return parser.parse_args()


if __name__ == "__main__":
    train_pgn(parse_args())
