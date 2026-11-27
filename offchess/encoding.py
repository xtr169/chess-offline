'''V1 side-to-move encoding. Squares use python-chess order, with ranks reflected for Black.'''

from __future__ import annotations

import math

import chess
import numpy as np


N_ACTIONS = 4352
META_DIM = 15
_CLOCK_SCALE = math.log1p(3600)
_INC_SCALE = math.log1p(60)
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def action_id(board: chess.Board, move: chess.Move) -> int:
    '''Encode a standard-chess move in the perspective of the player about to move.'''
    if not move or move.drop is not None:
        raise ValueError('null moves and drops do not have standard-chess action ids')
    flip = 0 if board.turn == chess.WHITE else 56
    source = move.from_square ^ flip
    target = move.to_square ^ flip
    if move.promotion is None:
        return source * 64 + target
    if move.promotion not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        raise ValueError('invalid promotion piece')
    return 4096 + ((source & 7) * 8 + (target & 7)) * 4 + move.promotion - chess.KNIGHT


def _condition(value, scale, logarithmic=False):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return -1.0
    if not math.isfinite(number) or number < 0:
        return -1.0
    scaled = (math.log1p(number) if logarithmic else number) / scale
    return scaled if scaled <= _FLOAT32_MAX else -1.0


def encode(board, white_elo=None, black_elo=None, base=None, inc=None,
           white_clock=None, black_clock=None):
    '''Encode the board and information available before the action, without changing history.

    Halfmove count saturates at 100; repetition means this position occurred before.
    Times are seconds. Base and clocks use log1p(t)/log1p(3600), increment uses
    log1p(t)/log1p(60). Missing observations are distinct from a known zero.
    '''
    us = board.turn
    them = not us
    flip = 0 if us == chess.WHITE else 56
    squares = np.zeros(64, dtype=np.uint8)
    for color, offset in ((us, 0), (them, 6)):
        for piece_type in chess.PIECE_TYPES:
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):
                squares[square ^ flip] = offset + piece_type

    ep = board.ep_square
    previous = board.peek() if board.move_stack else None
    us_elo, them_elo = (white_elo, black_elo) if us else (black_elo, white_elo)
    us_clock, them_clock = (white_clock, black_clock) if us else (black_clock, white_clock)
    meta = np.asarray((
        board.has_kingside_castling_rights(us), board.has_queenside_castling_rights(us),
        board.has_kingside_castling_rights(them), board.has_queenside_castling_rights(them),
        (ep ^ flip) / 63 if ep is not None else -1,
        min(100, max(0, board.halfmove_clock)) / 100, board.is_repetition(2),
        (previous.from_square ^ flip) / 63 if previous else -1,
        (previous.to_square ^ flip) / 63 if previous else -1,
        _condition(us_elo, 3000), _condition(them_elo, 3000),
        _condition(base, _CLOCK_SCALE, True), _condition(inc, _INC_SCALE, True),
        _condition(us_clock, _CLOCK_SCALE, True), _condition(them_clock, _CLOCK_SCALE, True),
    ), dtype=np.float32)
    return squares, meta
