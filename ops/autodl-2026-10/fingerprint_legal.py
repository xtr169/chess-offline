"""Fingerprint every legal logit, not merely aggregate accuracy, in the frozen-TD validation cohort."""
import hashlib
import json
import sys
from types import SimpleNamespace

import torch

from offchess.batches import EVAL_FIELDS, Shards
from offchess.reanalysis import forward, legal_scores
from offchess.train import _network, _on, _runtime, _same_data


@torch.inference_mode()
def fingerprint(checkpoint, directory):
    model = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    data = Shards(directory)
    _same_data(model, data)
    assert data.digest == '04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45'
    assert len(data.splits['val']) == 8 and not data.splits['test']
    device, amp = _runtime(SimpleNamespace(device='cuda:0', amp='bf16', threads=2))
    net = _network(model['model_config'], model['model'], device).eval()
    del model
    dig = hashlib.sha256()
    positions = batches = moves = correct = 0
    for raw, _ in data.epoch('val', 256, fields=EVAL_FIELDS):
        b = _on(raw, device)
        l = b['legal']; mask = l >= 0
        candidates = legal_scores(forward(net, b['s'], b['m'], amp)['logits'], l)
        values = candidates[mask].contiguous().cpu()
        assert torch.isfinite(values).all()
        for t in (mask.sum(1).cpu(), l[mask].cpu(), values):
            dig.update(t.contiguous().numpy().tobytes())
        moves += values.numel(); positions += len(l); batches += 1
        correct += int((l.gather(1, candidates.argmax(1, keepdim=True)).flatten() == b['a']).sum().item())
    assert (positions, batches) == (32317, 127)
    return dict(positions=positions, batches=batches, legal_moves=moves, correct=correct, all_legal_scores_sha256=dig.hexdigest())


if __name__ == '__main__':
    print(json.dumps(fingerprint(*sys.argv[1:]), sort_keys=True, allow_nan=False))
