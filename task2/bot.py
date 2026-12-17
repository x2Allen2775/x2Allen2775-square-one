"""IITG.AI | Square One | Task 2: Chess Bot
Alpha-beta search (iterative deepening + quiescence) with material + piece-square eval.
No weights, no books, no lookup tables keyed by position."""
import random
import time
from collections import Counter
from pathlib import Path

import chess

HERE = Path(__file__).parent  # no weights are used, kept for template compatibility

LIMIT = 0.65          # seconds per move (hard limit is 1.0 s)
INF = 10**6
MATE = 100000
VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}

# Piece-square tables, written from White's view (a8 first, h1 last).
PST = {
    1: [0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0],
    2: [-50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50],
    3: [-20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20],
    4: [0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0],
    5: [-20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20],
    6: [-30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        20, 20, 0, 0, 0, 0, 20, 20,
        20, 30, 10, 0, 0, 10, 30, 20],
}
KING_END = [-50, -40, -30, -20, -20, -30, -40, -50,
            -30, -20, -10, 0, 0, -10, -20, -30,
            -30, -10, 20, 30, 30, 20, -10, -30,
            -30, -10, 30, 40, 40, 30, -10, -30,
            -30, -10, 30, 40, 40, 30, -10, -30,
            -30, -10, 20, 30, 30, 20, -10, -30,
            -30, -30, 0, 0, 0, 0, -30, -30,
            -50, -30, -30, -30, -30, -30, -30, -50]


class _Timeout(Exception):
    pass


_nodes = 0
_deadline = 0.0
_seen = Counter()  # positions after our own moves (this game only)


def _tick():
    global _nodes
    _nodes += 1
    if _nodes & 255 == 0 and time.perf_counter() > _deadline:
        raise _Timeout


def evaluate(board):
    """Score in centipawns from the side-to-move's perspective."""
    pm = board.piece_map()
    npm = sum(VAL[p.piece_type] for p in pm.values() if p.piece_type not in (1, 6))
    endgame = npm <= 2600
    score = 0
    for sq, p in pm.items():
        t = p.piece_type
        table = KING_END if (endgame and t == 6) else PST[t]
        v = VAL[t] + table[sq ^ 56 if p.color else sq]
        score += v if p.color else -v

    # Endgame: when clearly winning, drive the enemy king to the edge and close in.
    if endgame and abs(score) > 300:
        winner = chess.WHITE if score > 0 else chess.BLACK
        wk, lk = board.king(winner), board.king(not winner)
        f, r = chess.square_file(lk), chess.square_rank(lk)
        edge = max(3 - f, f - 4) + max(3 - r, r - 4)
        bonus = 10 * edge + 4 * (7 - chess.square_distance(wk, lk))
        score += bonus if winner else -bonus

    return score if board.turn else -score


def order(board, moves, first=None):
    def key(m):
        if m == first:
            return 10**7
        s = 0
        if board.is_capture(m):
            victim = board.piece_type_at(m.to_square) or 1  # en passant -> pawn
            s += 10000 + 10 * VAL[victim] - VAL[board.piece_type_at(m.from_square)]
        if m.promotion:
            s += 9000 + VAL[m.promotion]
        return s
    return sorted(moves, key=key, reverse=True)


def qsearch(board, alpha, beta):
    _tick()
    stand = evaluate(board)
    if stand >= beta:
        return stand
    alpha = max(alpha, stand)
    caps = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    for m in order(board, caps):
        board.push(m)
        s = -qsearch(board, -beta, -alpha)
        board.pop()
        if s >= beta:
            return s
        alpha = max(alpha, s)
    return alpha


def negamax(board, depth, alpha, beta, ply):
    _tick()
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
        return 0
    if board.is_check() and ply < 10:
        depth += 1  # check extension
    if depth <= 0:
        return qsearch(board, alpha, beta)
    moves = list(board.legal_moves)
    if not moves:
        return -MATE + ply if board.is_check() else 0
    best = -INF
    for m in order(board, moves):
        board.push(m)
        s = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if s > best:
            best = s
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def _search(board):
    global _nodes, _deadline
    _nodes = 0
    _deadline = time.perf_counter() + LIMIT
    moves = order(board, list(board.legal_moves))
    best = moves[0]
    if len(moves) == 1:
        return best
    try:
        for depth in range(1, 30):
            alpha, cur, cur_score = -INF, None, -INF
            for m in moves:
                board.push(m)
                s = -negamax(board, depth - 1, -INF, -alpha, 1)
                if _seen[board.epd()]:
                    s -= 40  # avoid repeating positions we've already created
                board.pop()
                if s > cur_score:
                    cur_score, cur = s, m
                alpha = max(alpha, s)
            best = cur
            moves = order(board, moves, first=best)
            if abs(cur_score) > MATE - 100:  # forced mate found
                break
    except _Timeout:
        pass
    return best


def get_move(fen: str) -> str:
    try:
        board = chess.Board(fen)
        if board.fullmove_number <= 1:
            _seen.clear()  # new game
        move = _search(board)
        board.push(move)
        _seen[board.epd()] += 1
        return move.uci()
    except Exception:
        board = chess.Board(fen)
        return random.choice(list(board.legal_moves)).uci()


if __name__ == "__main__":
    t = time.perf_counter()
    print(get_move(chess.STARTING_FEN), f"{time.perf_counter() - t:.2f}s")
