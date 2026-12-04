'''Legal-action cloning, signed one-ply TD, advantage weighting and sparse KL improvement.'''

import math

import torch
from torch.nn import functional as F


_AUX_WEIGHT = 0.1
_WDL_ANCHOR_WEIGHT = 0.25


def _work(tensor):
    return tensor if tensor.dtype == torch.float64 else tensor.float()


def _positive(number, name):
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f'{name} must be positive and finite')


def _scaled(values, scale):
    limits = torch.finfo(values.dtype)
    if scale < limits.tiny or scale > limits.max:
        ratio = values.double() / scale
        return ratio.masked_fill(values == 0, 0.0).to(values.dtype)
    return values / scale


def legal_logits(logits, legal):
    '''Gather legal slots, then promote half precision and mask pads with a finite floor.

    This permits a dense soft target with zero pad mass to multiply log_softmax
    without 0 * -inf. An all-padding row has no distribution to supervise and
    is excluded from policy reductions. No full-vocabulary mask is allocated.
    '''
    scores = _work(logits.gather(1, legal.long().clamp_min(0)))
    return scores.masked_fill(legal < 0, torch.finfo(scores.dtype).min)


def _played_nll(logits, batch):
    legal = batch['legal']
    scores = legal_logits(logits, legal)
    matches = (legal >= 0) & (legal == batch['a'].reshape(-1, 1))
    played = matches.any(dim=1)
    if legal.size(1) == 0:
        return scores.sum(dim=1), played
    slots = matches.long().argmax(dim=1).masked_fill(~played, -1)
    return F.cross_entropy(scores, slots, ignore_index=-1, reduction='none'), played


def _class_loss(logits, labels):
    labels = labels.long().reshape(-1)
    known = (labels >= 0) & (labels < logits.size(1))
    loss = F.cross_entropy(_work(logits), labels.masked_fill(~known, -1), ignore_index=-1, reduction='sum')
    return loss / known.sum().clamp_min(1)


def _huber(prediction, target, known):
    error = (_work(prediction) - target).masked_fill(~known, 0.0)
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='sum')
    return loss / known.sum().clamp_min(1)


def bc_loss(out, batch):
    '''Legal CE + trusted WDL CE + 0.1 times each independently masked auxiliary loss.'''
    nll, played = _played_nll(out['logits'], batch)
    policy = nll.sum() / played.sum().clamp_min(1)
    wdl = _class_loss(out['wdl'], batch['z'])
    reply = _class_loss(out['reply'], batch['reply'])
    plies = _work(batch['remaining'].detach()).reshape(-1)
    known_plies = torch.isfinite(plies) & (plies >= 0)
    log_plies = plies.masked_fill(~known_plies, 0.0).log1p()
    remaining = _huber(out['remaining'], log_plies, known_plies)
    material = _work(batch['material'].detach())
    known_material = torch.isfinite(material)
    scaled_material = material.masked_fill(~known_material, 0.0) / 10.0
    future = _huber(out['material'], scaled_material, known_material)
    return policy + wdl + _AUX_WEIGHT * (reply + remaining + future)


@torch.no_grad()
def _transition_target(batch, next_value):
    result = batch['z'].reshape(-1)
    ended = batch['end'].bool().reshape_as(result)
    following = _work(next_value.detach()).reshape_as(result)
    trusted = (result >= 0) & (result <= 2)
    usable = torch.where(ended, trusted, torch.isfinite(following))
    target = torch.where(ended, result.to(following.dtype) - 1.0, -following)
    return target.masked_fill(~usable, 0.0), usable


def td_loss(out, batch, next_value, tau, *, td_outcome_weight=0.0):
    '''Expectile of mover-frame targets plus a 0.25 trusted-outcome CE anchor.

    Continuing rows bootstrap from minus the detached opponent value. At a
    recorded boundary only an exact trusted L/D/W label can provide a target.
    A positive target-minus-value residual receives weight tau. The optional
    scalar MSE fits continuing values to trusted mover-frame outcomes.
    '''
    if not 0.0 <= tau <= 1.0:
        raise ValueError('tau must be in [0, 1]')
    if not math.isfinite(td_outcome_weight) or td_outcome_weight < 0.0:
        raise ValueError('td_outcome_weight must be finite and nonnegative')
    target, usable = _transition_target(batch, next_value)
    value = _work(out['value']).reshape_as(target)
    error = (target - value).masked_fill(~usable, 0.0)
    squared = error.square()
    asymmetric = torch.where(error >= 0, tau * squared, (1.0 - tau) * squared)
    loss = asymmetric.sum() / usable.sum().clamp_min(1) + _WDL_ANCHOR_WEIGHT * _class_loss(out['wdl'], batch['z'])
    if td_outcome_weight == 0.0:
        return loss
    result = batch['z'].detach().reshape_as(value)
    eligible = ~batch['end'].bool().reshape_as(result) & (result >= 0) & (result <= 2)
    outcome = result.to(value.dtype) - 1.0
    residual = (value - outcome).masked_fill(~eligible, 0.0)
    if td_outcome_weight > torch.finfo(residual.dtype).max:
        residual = residual.double()
    mse = residual.square().sum() / eligible.sum().clamp_min(1)
    return loss + (td_outcome_weight * mse).to(loss.dtype)


def awr_loss(out, batch, cur_value, next_value, beta=1.0, cap=20.0):
    '''Mean legal CE weighted by capped exp(standardized advantage / beta).

    Both teachers are frozen. Population variance uses only trainable rows;
    effectively constant advantages give uniform weights. Subtracting the
    largest capped log-weight preserves the weighted mean without overflow.
    '''
    _positive(beta, 'beta')
    _positive(cap, 'cap')
    nll, played = _played_nll(out['logits'], batch)
    if nll.numel() == 0:
        return nll.sum()
    with torch.no_grad():
        target, usable = _transition_target(batch, next_value)
        current = _work(cur_value.detach()).reshape_as(target)
        valid = usable & played & torch.isfinite(current)
        count = valid.sum().clamp_min(1)
        advantage = (target - current).masked_fill(~valid, 0.0)
        centered = (advantage - advantage.sum() / count).masked_fill(~valid, 0.0)
        variance = centered.square().sum() / count
        standardized = torch.where(variance > 1e-12, centered * variance.clamp_min(1e-12).rsqrt(), 0.0)
        log_weight = _scaled(standardized, beta).clamp_max(math.log(cap))
        log_weight = log_weight.masked_fill(~valid, -torch.inf)
        peak = torch.where(valid.any(), log_weight.max(), 0.0)
        weight = (log_weight - peak).exp()
    return (weight * nll.masked_fill(weight == 0, 0.0)).sum() / weight.sum().clamp_min(1.0)


@torch.no_grad()
def improved_target(base_probs, q, selected, temperature):
    '''Tilt selected positive prior mass by exp(q / temperature), then restore its mass.

    Unselected slots, zero priors (including pads), and slots without finite
    evidence retain their original probabilities. Neither teacher receives a
    gradient. Target arithmetic/output are at least FP32; there is no epsilon
    floor on the prior and no normalization or rounding of the untouched tail.
    '''
    _positive(temperature, 'temperature')
    if base_probs.ndim != 2 or q.shape != base_probs.shape or selected.shape != base_probs.shape:
        raise ValueError('base_probs, q and selected must have identical (B,L) shapes')
    dtype = torch.promote_types(torch.float32, torch.promote_types(base_probs.dtype, q.dtype))
    prior = base_probs.detach().to(dtype)
    if prior.size(1) == 0:
        return prior
    evidence = q.detach().to(dtype)
    active = selected.bool() & (prior > 0) & torch.isfinite(evidence)
    floor = torch.finfo(dtype).min
    best = evidence.masked_fill(~active, floor).amax(dim=1, keepdim=True)
    offset = torch.where(active, evidence, best) - best
    log_prior = prior.masked_fill(~active, 1.0).log()
    scores = (log_prior + _scaled(offset, temperature)).masked_fill(~active, floor)
    mass = prior.masked_fill(~active, 0.0).sum(dim=1, keepdim=True)
    return torch.where(active, mass * scores.softmax(dim=1), prior)
