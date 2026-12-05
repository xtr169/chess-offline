"""Pick moves using the original BC policy or its four-candidate lookahead."""

from __future__ import annotations

from itertools import islice

import torch

from .model import ChessNet
from .ranksearch import RankSearch, _read_online

__all__ = ("BCModePicker",)


class BCModePicker(RankSearch):
    def __init__(self, net, device="cpu", amp=False, batch_size=64):
        super().__init__(net, net, device=device, amp=amp, batch_size=batch_size)
        self._scored_children = 0
        self.usage = {
            role: {
                "decisions": 0,
                "candidate_children": 0,
                "network_children": 0,
                "changed_from_policy": 0,
            }
            for role in ("policy", "lookahead4")
        }

    @classmethod
    def from_bc(cls, path, device="cuda:0", amp=True, batch_size=64):
        config, state = _read_online(path, "bc", 996159)
        net = ChessNet(**config)
        net.load_state_dict(state, strict=True)
        return cls(net, device=device, amp=amp, batch_size=batch_size)

    def _score_children(self, batch, pending, roles):
        super()._score_children(batch, pending, roles)
        self._scored_children += len(pending)

    @torch.inference_mode()
    def pick(self, boards, role: str) -> list[str]:
        if role not in self.usage:
            raise ValueError(f"unknown picker role: {role!r}")

        usage = self.usage[role]
        picks = []
        if role == "policy":
            roots = (board.copy(stack=True) for board in boards)
            while chunk := list(islice(roots, self.batch_size)):
                picks.extend(moves[0].uci() for moves in self._proposals(chunk, 1))
        else:
            before = self._scored_children
            for row in self.analyse(boards, k=4, roles=("bc",)):
                move = self.choose(row, "bc", 4)
                picks.append(move)
                usage["candidate_children"] += len(row["moves"])
                usage["changed_from_policy"] += int(move != row["moves"][0])
            usage["network_children"] += self._scored_children - before

        usage["decisions"] += len(picks)
        return picks
