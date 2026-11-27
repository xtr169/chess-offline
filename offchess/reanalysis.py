'''One-ply, train-only policy targets. Recorded endings are not candidate outcomes.'''

import math

import chess
import numpy as np
import torch

from .encoding import action_id, encode
from .objectives import improved_target, legal_logits


def board_at(root, prefix):
    board = chess.Board(root)
    for token in prefix.split():
        move = board.parse_uci(token)
        if not move:
            raise ValueError('Null move in game history')
        board.push(move)
    return board


def conditioned(meta, target_elo):
    if target_elo is None:
        return meta
    if not math.isfinite(target_elo) or target_elo <= 0:
        raise ValueError('Target Elo must be positive and finite')
    result = meta.clone()
    result[:, 9:11] = target_elo / 3000.0
    return result


def forward(net, squares, meta, amp=False):
    with torch.autocast(device_type=squares.device.type, dtype=torch.bfloat16, enabled=amp):
        return net(squares, meta)


def legal_scores(logits, legal):
    return legal_logits(logits.float(), legal).masked_fill(legal < 0, -torch.inf)


def require_frozen(net):
    if any(layer.training for layer in net.modules()) or any(param.requires_grad for param in net.parameters()):
        raise ValueError('Teacher must be frozen and in eval mode')


def _candidate_values(teacher, batch, meta, selected, chunk, amp):
    device = meta.device
    legal = batch['legal'].cpu().numpy()
    chosen = selected.cpu().numpy()
    conditions = meta.detach().cpu().numpy()
    scores = np.zeros(legal.shape, dtype=np.float32)
    squares_pending, meta_pending, slots = [], [], []

    def flush():
        if not slots:
            return
        squares = torch.as_tensor(np.stack(squares_pending), dtype=torch.long, device=device)
        metadata = torch.as_tensor(np.stack(meta_pending), dtype=torch.float32, device=device)
        values = -forward(teacher, squares, metadata, amp)['value'].float().reshape(-1)
        for (row, column), value in zip(slots, values.cpu().tolist()):
            scores[row, column] = value
        squares_pending.clear()
        meta_pending.clear()
        slots.clear()

    if len(batch['root']) != len(legal) or len(batch['prefix']) != len(legal):
        raise ValueError('Missing position histories')
    for row in range(len(legal)):
        board = board_at(batch['root'][row], batch['prefix'][row])
        if board.outcome(claim_draw=False) is not None:
            raise ValueError('Cannot reanalyze a move from a rule-terminal position')
        mover = board.turn
        moves = {action_id(board, move): move for move in board.legal_moves}
        declared = legal[row, legal[row] >= 0]
        if len(declared) != len(moves) or set(declared) != moves.keys():
            raise ValueError('Stored legal actions disagree with reconstructed history')
        parent = conditions[row]
        for column in np.flatnonzero(chosen[row]):
            board.push(moves[int(legal[row, column])])
            outcome = board.outcome(claim_draw=False)
            if outcome is not None:
                scores[row, column] = 0.0 if outcome.winner is None else (1.0 if outcome.winner == mover else -1.0)
            else:
                squares, child = encode(board)
                child = np.array(child, dtype=np.float32, copy=True)
                child[9:15] = (parent[10], parent[9], parent[11], parent[12], parent[14], -1.0)
                squares_pending.append(squares)
                meta_pending.append(child)
                slots.append((row, column))
                if len(slots) == chunk:
                    flush()
            board.pop()
    flush()
    return torch.as_tensor(scores, device=device)


@torch.no_grad()
def reanalysis_target(bc_teacher, td_teacher, batch, *, top_k, temperature, child_batch_size,
                      target_elo=None, amp=False):
    if bc_teacher is td_teacher:
        raise ValueError('BC and TD must be separate teachers')
    require_frozen(bc_teacher)
    require_frozen(td_teacher)
    if min(top_k, child_batch_size) < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid reanalysis limits or temperature')
    meta = conditioned(batch['m'], target_elo)
    legal = batch['legal']
    played = (legal == batch['a'][:, None]) & (legal >= 0)
    if not (played.sum(1) == 1).all():
        raise ValueError('Missing or ambiguous played action')
    logits = legal_scores(forward(bc_teacher, batch['s'], meta, amp)['logits'], legal)
    base = logits.softmax(1)
    slots = logits.topk(min(top_k, legal.shape[1]), dim=1).indices
    selected = torch.zeros_like(played).scatter_(1, slots, True)
    selected = (selected & (legal >= 0)) | played
    values = _candidate_values(td_teacher, batch, meta, selected, child_batch_size, amp)
    target = improved_target(base, values, selected, temperature)
    return target.detach(), meta
