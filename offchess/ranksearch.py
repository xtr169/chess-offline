"""Read-only, single-ply evaluation of a common BC policy shortlist."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import islice
from math import isfinite
from operator import index

import chess
import numpy as np
import torch

from .encoding import action_id, encode
from .model import ChessNet

__all__ = ("RankSearch", "choose")

_ROLES = ("bc", "heads", "wdl")
_POLICY_SIZE = 4352
_HEAD_KEYS = frozenset(
    {
        "wdl_head.weight",
        "wdl_head.bias",
        "value_residual.weight",
        "value_residual.bias",
    }
)


def _positive_int(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _read_online(path, stage, step):
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if not isinstance(checkpoint, Mapping) or checkpoint.get("format") != "offchess.training.v1":
        raise ValueError(f"{path}: expected offchess.training.v1")
    if checkpoint.get("stage") != stage or checkpoint.get("step") != step:
        raise ValueError(f"{path}: expected stage {stage!r}, step {step}")
    if stage == "td":
        settings = checkpoint.get("settings")
        if (
            not isinstance(settings, Mapping)
            or settings.get("td_freeze_backbone") is not True
            or settings.get("td_outcome_weight") != 0.1
        ):
            raise ValueError(f"{path}: unexpected TD settings")

    config = checkpoint.get("model_config")
    state = checkpoint.get("model")
    if not isinstance(config, Mapping) or not isinstance(state, Mapping):
        raise ValueError(f"{path}: expected model_config and online model state")
    return config, state


@torch.inference_mode()
def _check_states(bc_state, heads_state):
    names = set(bc_state)
    if names != set(heads_state) or not _HEAD_KEYS.issubset(names):
        raise ValueError("incompatible BC and TD online model keys")

    def byte_view(tensor):
        return tensor.contiguous().reshape(-1).view(torch.uint8)

    for name, original in bc_state.items():
        updated = heads_state[name]
        if not isinstance(original, torch.Tensor) or not isinstance(updated, torch.Tensor):
            raise ValueError(f"{name}: expected model tensors")
        if name in _HEAD_KEYS:
            check_finite = (original, updated)
        else:
            if (
                original.dtype != updated.dtype
                or original.shape != updated.shape
                or not torch.equal(byte_view(original), byte_view(updated))
            ):
                raise ValueError(f"{name}: frozen tensor differs from BC")
            check_finite = (original,)

        for tensor in check_finite:
            if tensor.is_floating_point() or tensor.is_complex():
                if not torch.isfinite(tensor).all().item():
                    raise ValueError(f"{name}: nonfinite model tensor")


class _Batch:
    """Snapshot features, not boards or their move stacks."""

    def __init__(self, size):
        self.squares = np.empty((size, 64), dtype=np.uint8)
        self.metadata = np.empty((size, 15), dtype=np.float32)

    def put(self, slot, board):
        squares, metadata = encode(board, white_elo=2400, black_elo=2400)
        squares = np.asarray(squares)
        if squares.dtype != np.uint8:
            raise ValueError("expected uint8 square encoding")
        self.squares[slot] = squares.reshape(64)
        self.metadata[slot] = np.asarray(metadata).reshape(15)

    def tensors(self, used, device):
        if not np.isfinite(self.metadata[:used]).all():
            raise ValueError("nonfinite position metadata")
        self.squares[used:] = self.squares[used - 1]
        self.metadata[used:] = self.metadata[used - 1]
        return (
            torch.tensor(self.squares, dtype=torch.long, device=device),
            torch.tensor(self.metadata, dtype=torch.float32, device=device),
        )


def choose(row: dict, role: str, k: int) -> str:
    """Prefer a proven win, then the highest score, then the earlier BC move."""
    moves = row["moves"]
    scores = row["q"][role]
    wins = row["win"]
    count = min(_positive_int(k, "k"), len(moves))
    if not count or len(scores) != len(moves) or len(wins) != len(moves):
        raise ValueError("expected a nonempty, aligned analysis row")
    if not all(isfinite(scores[slot]) for slot in range(count)):
        raise ValueError("nonfinite move score")
    best = max(range(count), key=lambda slot: (wins[slot], scores[slot], -slot))
    return moves[best]


class RankSearch:
    choose = staticmethod(choose)

    def __init__(self, bc_net, heads_net, device="cpu", amp=False, batch_size=64):
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.device = torch.device(device)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.bc_net = bc_net.to(self.device).eval().requires_grad_(False)
        self.heads_net = heads_net.to(self.device).eval().requires_grad_(False)

    @classmethod
    def from_files(cls, bc_path, heads_path, device="cuda:0", amp=True, batch_size=64):
        bc_config, bc_state = _read_online(bc_path, "bc", 996159)
        heads_config, heads_state = _read_online(heads_path, "td", 10000)
        if bc_config != heads_config:
            raise ValueError("BC and TD model_config differ")
        _check_states(bc_state, heads_state)

        bc_net = ChessNet(**bc_config)
        bc_net.load_state_dict(bc_state, strict=True)
        del bc_state
        heads_net = ChessNet(**heads_config)
        heads_net.load_state_dict(heads_state, strict=True)
        del heads_state
        return cls(bc_net, heads_net, device=device, amp=amp, batch_size=batch_size)

    def _forward(self, net, squares, metadata):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            output = net(squares, metadata)
            policy, wdl, value = (output[key] for key in ('logits', 'wdl', 'value'))
        if (
            policy.shape != (self.batch_size, _POLICY_SIZE)
            or wdl.shape != (self.batch_size, 3)
            or value.shape != (self.batch_size,)
        ):
            raise ValueError("unexpected ChessNet output shape")
        finite = torch.isfinite(policy).all() & torch.isfinite(wdl).all() & torch.isfinite(value).all()
        if not finite.item():
            raise ValueError("nonfinite ChessNet output")
        return policy, wdl, value

    def _proposals(self, parents, k):
        batch = _Batch(self.batch_size)
        for slot, parent in enumerate(parents):
            if parent.outcome(claim_draw=False) is not None:
                raise ValueError("cannot analyse a rule-terminal root")
            batch.put(slot, parent)

        policy = self._forward(self.bc_net, *batch.tensors(len(parents), self.device))[0]
        proposals = []
        for parent, logits in zip(parents, policy[: len(parents)].cpu()):
            moves = list(parent.legal_moves)
            ids = torch.tensor(
                [action_id(parent, move) for move in moves], dtype=torch.long, device="cpu"
            )
            scored = zip(logits.index_select(0, ids).tolist(), moves)
            ordered = sorted(scored, key=lambda pair: (-pair[0], pair[1].uci()))
            proposals.append([move for _, move in ordered[:k]])
        return proposals

    def _score_children(self, batch, pending, roles):
        inputs = batch.tensors(len(pending), self.device)
        predictions = {}
        if "bc" in roles:
            predictions["bc"] = -self._forward(self.bc_net, *inputs)[2]
        if "heads" in roles or "wdl" in roles:
            wdl, value = self._forward(self.heads_net, *inputs)[1:]
            if "heads" in roles:
                predictions["heads"] = -value
            if "wdl" in roles:
                probs = torch.softmax(wdl, dim=1, dtype=torch.float32)
                predictions["wdl"] = -(probs[:, 2] - probs[:, 0])

        packed = torch.stack([predictions[role] for role in roles], dim=1)
        for (destination, slot), scores in zip(pending, packed[: len(pending)].cpu().tolist()):
            for role, score in zip(roles, scores):
                if not isfinite(score):
                    raise ValueError(f"nonfinite {role} child score")
                destination[role][slot] = score

    @torch.inference_mode()
    def analyse(
        self, boards: Iterable[chess.Board], *, k: int = 8, roles: Iterable[str] = _ROLES
    ) -> list[dict]:
        k = _positive_int(k, "k")
        roles = (roles,) if isinstance(roles, str) else tuple(dict.fromkeys(roles))
        for role in roles:
            if role not in _ROLES:
                raise ValueError(f"unknown role: {role!r}")

        roots = (board.copy(stack=True) for board in boards)
        children = _Batch(self.batch_size)
        pending = []
        rows = []
        while parents := list(islice(roots, self.batch_size)):
            proposals = self._proposals(parents, k)
            for parent, moves in zip(parents, proposals):
                mover = parent.turn
                scores = {role: [0.0] * len(moves) for role in roles}
                wins = [False] * len(moves)
                rows.append({"moves": [move.uci() for move in moves], "q": scores, "win": wins})

                for slot, move in enumerate(moves):
                    parent.push(move)
                    try:
                        outcome = parent.outcome(claim_draw=False)
                        if outcome is not None:
                            exact = 0.0
                            if outcome.winner is not None:
                                exact = 1.0 if outcome.winner == mover else -1.0
                            wins[slot] = exact == 1.0
                            for role in roles:
                                scores[role][slot] = exact
                        elif roles:
                            children.put(len(pending), parent)
                            pending.append((scores, slot))
                    finally:
                        parent.pop()

                    if len(pending) == self.batch_size:
                        self._score_children(children, pending, roles)
                        pending.clear()

        if pending:
            self._score_children(children, pending, roles)
        return rows
