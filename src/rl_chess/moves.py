from __future__ import annotations

import chess


PROMOTIONS = [
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
]


def build_move_index() -> tuple[list[chess.Move], dict[str, int]]:
    """Build a fixed move output space for the policy network.

    We include every from-square to to-square move plus all plausible
    promotion moves. At selection time, illegal moves are masked out.
    """

    moves: list[chess.Move] = []

    for from_square in chess.SQUARES:
        for to_square in chess.SQUARES:
            moves.append(chess.Move(from_square, to_square))

    # Promotion rank pairs:
    # white: rank 6 -> rank 7
    # black: rank 1 -> rank 0
    for from_rank, to_rank in [(6, 7), (1, 0)]:
        for from_file in range(8):
            from_square = chess.square(from_file, from_rank)

            for file_delta in (-1, 0, 1):
                to_file = from_file + file_delta
                if 0 <= to_file < 8:
                    to_square = chess.square(to_file, to_rank)

                    for promotion in PROMOTIONS:
                        moves.append(chess.Move(from_square, to_square, promotion=promotion))

    seen: set[str] = set()
    unique_moves: list[chess.Move] = []

    for move in moves:
        uci = move.uci()
        if uci not in seen:
            seen.add(uci)
            unique_moves.append(move)

    move_to_index = {move.uci(): i for i, move in enumerate(unique_moves)}
    return unique_moves, move_to_index


ALL_MOVES, MOVE_TO_INDEX = build_move_index()
MOVE_COUNT = len(ALL_MOVES)


def legal_move_indices(board: chess.Board) -> list[int]:
    indices: list[int] = []

    for move in board.legal_moves:
        idx = MOVE_TO_INDEX.get(move.uci())
        if idx is not None:
            indices.append(idx)

    if not indices and not board.is_game_over():
        raise RuntimeError("No indexed legal moves found for a non-terminal board.")

    return indices
