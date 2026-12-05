'''Bounded offline training, held-out evaluation and single-position inference.

Example invocations from the repository root:
    python -m offchess.train bc --data data --config configs/tiny.json --out runs/bc --steps 8 --batch-size 4 --threads 1 --device cpu
    python -m offchess.train bc --data data --out runs/bc --resume --steps 16
    python -m offchess.train td --data data --bc runs/bc --out runs/td --steps 8
    python -m offchess.train awr --data data --bc runs/bc --td runs/td --out runs/awr --steps 8
    python -m offchess.train distill --data data --bc runs/bc --td runs/td --out runs/distill --steps 8 --top-k 4 --child-batch-size 16 --target-elo 2500
    python -m offchess.train eval --data data --checkpoint runs/distill --split test --steps 50
    python -m offchess.train infer --checkpoint runs/distill --moves e2e4 --target-elo 2500

Training --steps is the total number of optimizer updates, including resumed steps.
Evaluation --steps caps batches in one held-out pass. Each run writes last.pt and
metrics.jsonl. Keep teacher checkpoints unchanged for resume; a relocated teacher
can be supplied by path and must match its saved SHA-256. EMA is the TD bootstrap
network; AWR and distillation use the frozen fitted TD network, not a moving target.
'''

import argparse
import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as functional

from .batches import BC_FIELDS, EVAL_FIELDS, NUMERIC, POLICY_FIELDS, Cursor, Shards
from .encoding import action_id, encode
from .model import ChessNet
from .objectives import awr_loss, bc_loss, td_loss
from .reanalysis import board_at, conditioned, forward, legal_scores, reanalysis_target, require_frozen


FORMAT = 'offchess.training.v1'
STAGES = ('bc', 'td', 'awr', 'distill')
SMALL = {'d': 64, 'layers': 2, 'heads': 4, 'dropout': 0.1}
DEFAULTS = {'seed': 0, 'batch_size': 32, 'lr': 0.0003, 'weight_decay': 0.01,
            'tau': 0.7, 'ema_decay': 0.99, 'td_outcome_weight': 0.0, 'td_freeze_backbone': False,
            'beta': 1.0, 'cap': 20.0,
            'top_k': 8, 'temperature': 0.5, 'child_batch_size': 64, 'target_elo': None}


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def _nonnegative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return value


def _parser():
    parser = argparse.ArgumentParser(description='Offline chess training and evaluation')
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in (*STAGES, 'eval', 'infer'):
        cmd = modes.add_parser(mode, aliases=['play'] if mode == 'infer' else [])
        cmd.add_argument('--device', default='cpu', help='cpu, cuda, or cuda:N')
        cmd.add_argument('--amp', nargs='?', const='auto', default='auto', choices=('auto', 'off', 'bf16'))
        cmd.add_argument('--threads', '--cpu-threads', type=_positive, default=1)
        cmd.add_argument('--config', help='flat ChessNet kwargs JSON; inherited when using a checkpoint')
        if mode != 'infer':
            cmd.add_argument('--data', required=True, help='directory containing manifest.json')
            cmd.add_argument('--steps', type=_positive, default=100)
            cmd.add_argument('--batch-size', type=_positive, default=32 if mode == 'eval' else None)
            cmd.add_argument('--out', required=mode in STAGES, help='run directory')
            cmd.add_argument('--tensorboard', action='store_true')
        if mode in STAGES:
            cmd.add_argument('--resume', nargs='?', const='', help='checkpoint or run directory; bare flag uses --out')
            cmd.add_argument('--seed', type=_nonnegative)
            cmd.add_argument('--lr', type=float)
            cmd.add_argument('--weight-decay', type=float)
            cmd.add_argument('--save-every', type=_positive, default=100)
            cmd.add_argument('--log-every', type=_positive, default=10)
            cmd.add_argument('--eval-every', type=_nonnegative, default=0, help='0: validate only at the end')
            cmd.add_argument('--eval-steps', type=_nonnegative, default=16, help='validation batch cap; 0 disables')
            if mode != 'bc':
                cmd.add_argument('--bc', '--bc-checkpoint', '--init', help='BC checkpoint or run directory')
            if mode in ('awr', 'distill'):
                cmd.add_argument('--td', '--td-checkpoint', help='TD teacher checkpoint or run directory')
            if mode == 'td':
                cmd.add_argument('--tau', type=float)
                cmd.add_argument('--ema-decay', type=float)
                cmd.add_argument('--td-outcome-weight', type=float,
                                 help='scalar outcome MSE weight for trusted nonterminal rows (default: 0)')
                cmd.add_argument('--td-freeze-backbone', action=argparse.BooleanOptionalAction, default=None,
                                 help='train only the WDL and value residual heads')
            if mode == 'awr':
                cmd.add_argument('--beta', type=float)
                cmd.add_argument('--cap', type=float)
            if mode == 'distill':
                cmd.add_argument('--top-k', type=_positive)
                cmd.add_argument('--child-batch-size', type=_positive)
                cmd.add_argument('--temperature', type=float)
        else:
            cmd.add_argument('--checkpoint', '--ckpt', required=True)
        if mode in ('distill', 'eval', 'infer'):
            cmd.add_argument('--target-elo', '--elo', type=float, help='condition both players at this Elo')
        if mode == 'eval':
            cmd.add_argument('--split', choices=('val', 'test'), default='val')
            cmd.add_argument('--bins', type=_positive, default=10)
        if mode == 'infer':
            cmd.add_argument('--fen', default=chess.STARTING_FEN, help='root FEN before --moves')
            cmd.add_argument('--moves', default='', help='quoted space-separated UCI history from root')
            for name in ('white-elo', 'black-elo', 'base', 'inc', 'white-clock', 'black-clock'):
                cmd.add_argument('--' + name, type=float)
    return parser


def _config(path):
    if path is None:
        return None
    file = Path(path)
    if path in ('tiny', 'pro6000') and not file.is_file():
        file = Path(__file__).resolve().parent.parent / 'configs' / (path + '.json')
    config = json.loads(file.read_text(encoding='utf8'))
    if not isinstance(config, dict) or set(config).difference(SMALL) or any(type(value) not in (int, float) for value in config.values()):
        raise ValueError('Expected flat JSON model kwargs: d, layers, heads, dropout')
    return config


def _settings(args, saved):
    result = {}
    for key, default in DEFAULTS.items():
        if not hasattr(args, key):
            continue
        supplied = getattr(args, key)
        if saved is not None:
            if key == 'td_outcome_weight':
                default = saved['settings'].get(key, 0.0)
            elif key == 'td_freeze_backbone':
                default = saved['settings'].get(key, default)
                if not isinstance(default, bool):
                    raise ValueError(f'Saved {key} must be a boolean')
            else:
                default = saved['settings'][key]
            if supplied is not None and supplied != default:
                raise ValueError(f'Cannot change {key} on resume')
        value = default if supplied is None else supplied
        if value is not None and not math.isfinite(value):
            raise ValueError(f'Non-finite {key}')
        if key == 'td_outcome_weight' and (value is None or value < 0.0):
            raise ValueError(f'{key} must be finite and nonnegative')
        result[key] = value
    if result['seed'] >= 2**32 or result['lr'] <= 0 or result['weight_decay'] < 0:
        raise ValueError('Invalid seed, learning rate or weight decay')
    if not 0 < result.get('tau', 0.5) < 1 or not 0 <= result.get('ema_decay', 0) < 1:
        raise ValueError('Expected 0 < tau < 1 and 0 <= ema_decay < 1')
    for key in ('beta', 'cap', 'temperature', 'target_elo'):
        if result.get(key) is not None and result[key] <= 0:
            raise ValueError(f'{key} must be positive')
    return result


def _runtime(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    capable = False
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)
        capable = torch.cuda.is_bf16_supported()
    elif device.type != 'cpu':
        raise ValueError('Use a CPU or CUDA device')
    if args.amp == 'bf16' and not capable:
        raise ValueError('BF16 AMP requires supported CUDA hardware')
    return device, capable and args.amp != 'off'


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng(device):
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (name, keys.tolist(), position, has_gauss, cached),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def _restore(state, device):
    random.setstate(state['python'])
    name, keys, position, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def _file(ref):
    path = Path(ref).resolve()
    return path / 'last.pt' if path.is_dir() else path


def _load(ref, stage=None, *, identify=False, expected_hash=None):
    path = _file(ref)
    digest = None
    with path.open('rb') as stream:
        if identify or expected_hash is not None:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
            digest = hasher.hexdigest()
            if expected_hash is not None and digest != expected_hash:
                raise ValueError(f'Teacher checkpoint changed: {path}')
            stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=True)
    if saved.get('format') != FORMAT or saved.get('stage') not in STAGES:
        raise ValueError(f'Not a v1 training checkpoint: {path}')
    if stage is not None and stage != saved['stage']:
        raise ValueError(f'Expected {stage} checkpoint: {path}')
    identity = {'path': str(path), 'sha256': digest, 'stage': saved['stage'], 'step': saved['step'], 'parents': saved['parents']}
    return saved, identity


def atomic_save(path, payload):
    path = Path(path)
    pending = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.checkpoint-', suffix='.tmp', delete=False)
    try:
        with pending:
            torch.save(payload, pending)
            pending.flush()
            os.fsync(pending.fileno())
        os.replace(pending.name, path)
    finally:
        Path(pending.name).unlink(missing_ok=True)


@contextmanager
def events(directory=None, tensorboard=False):
    with ExitStack() as stack:
        stream = writer = None
        if directory is not None:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context((directory / 'metrics.jsonl').open('a', encoding='utf8'))
        if tensorboard:
            if directory is None:
                raise ValueError('--tensorboard requires --out')
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(directory / 'tb'))
            stack.callback(writer.close)

        def log(event, step, **fields):
            line = json.dumps({'event': event, 'step': step, **fields}, allow_nan=False, sort_keys=True)
            print(line, flush=True)
            if stream is not None:
                stream.write(line + '\n')
                stream.flush()
            if writer is not None:
                for key, value in fields.items():
                    if isinstance(value, (float, int)):
                        writer.add_scalar(f'{event}/{key}', value, step)
        yield log


def _network(config, weights, device):
    net = ChessNet(**config)
    if weights is not None:
        net.load_state_dict(weights, strict=True)
    return net.to(device)


def _freeze(net):
    return net.eval().requires_grad_(False)


def _on(batch, device):
    return {name: value.to(device) if isinstance(value, torch.Tensor) else value for name, value in batch.items()}


def _same_data(saved, data):
    if saved['dataset']['sha256'] != data.digest:
        raise ValueError('Dataset manifest does not match checkpoint; split identity is not assured')


def observed_rows(batch):
    usable = ~batch['end'] | (batch['z'] >= 0)
    return batch if usable.all() else {key: value[usable] for key, value in batch.items()}


@torch.no_grad()
def continuation_values(teacher, batch, amp=False):
    '''Values in the next side-to-move frame. The objective performs the negation.'''
    require_frozen(teacher)
    live = ~batch['end']
    values = torch.zeros_like(batch['z'], dtype=torch.float32)
    if live.any():
        output = forward(teacher, batch['sn'][live], batch['mn'][live], amp)
        values[live] = output['value'].float().reshape(-1)
    return values


@torch.no_grad()
def _update_ema(target, online, decay):
    for target_param, source in zip(target.parameters(), online.parameters()):
        target_param.lerp_(source.detach(), 1.0 - decay)
    for target_buffer, source in zip(target.buffers(), online.buffers()):
        target_buffer.copy_(source)


def _loss(mode, online, teachers, ema, batch, settings, amp):
    if mode == 'distill':
        target, meta = reanalysis_target(teachers['bc'], teachers['td'], batch, top_k=settings['top_k'],
                                         temperature=settings['temperature'], child_batch_size=settings['child_batch_size'],
                                         target_elo=settings['target_elo'], amp=amp)
        output = forward(online, batch['s'], meta, amp)
        logs = legal_scores(output['logits'], batch['legal']).log_softmax(1).masked_fill(batch['legal'] < 0, 0.0)
        return -(target * logs).sum(1).mean()
    output = {key: value.float() for key, value in forward(online, batch['s'], batch['m'], amp).items()}
    if mode == 'bc':
        probs = output['wdl'].detach().softmax(1)
        known = batch['z'] >= 0
        error = output['value'].reshape(-1) - (probs[:, 2] - probs[:, 0])
        anchor = error.square().masked_fill(~known, 0).sum() / known.sum().clamp_min(1)
        return bc_loss(output, batch) + 0.5 * anchor
    if mode == 'td':
        return td_loss(output, batch, continuation_values(ema, batch, amp), settings['tau'],
                       td_outcome_weight=settings.get('td_outcome_weight', 0.0))
    teacher = teachers['td']
    next_value = continuation_values(teacher, batch, amp)
    with torch.no_grad():
        current = forward(teacher, batch['s'], batch['m'], amp)['value'].float().reshape(-1)
    return awr_loss(output, batch, current, next_value, beta=settings['beta'], cap=settings['cap'])


@torch.inference_mode()
def evaluate(net, data, split, *, batch_size, steps, device, amp=False, bins=10, target_elo=None):
    '''Calibration is top-label accuracy versus confidence. Unknown labels only enter policy metrics.'''
    if split not in ('val', 'test') or min(batch_size, steps, bins) < 1:
        raise ValueError('Evaluation requires a held-out split and positive limits')
    positions = batches = correct = known_count = ended = known_ends = 0
    policy_nll = wdl_nll = brier = absolute = squared = end_error = value_sum = label_sum = 0.0
    reliability = np.zeros((bins, 3), dtype=np.float64)
    previous = net.training
    net.eval()
    try:
        iterator = data.epoch(split, batch_size, fields=EVAL_FIELDS)
        for raw, _cursor in islice(iterator, steps):
            batch = _on(raw, device)
            output = forward(net, batch['s'], conditioned(batch['m'], target_elo), amp)
            logits = legal_scores(output['logits'], batch['legal'])
            played = (batch['legal'] == batch['a'][:, None]).long().argmax(1)
            correct += int((logits.argmax(1) == played).sum().item())
            policy_nll += functional.cross_entropy(logits, played, reduction='sum').item()
            labels = raw['z'].numpy()
            stops = raw['end'].numpy()
            known = labels >= 0
            positions += len(labels)
            batches += 1
            ended += int(stops.sum())
            labels = labels[known]
            if not len(labels):
                continue
            logs = output['wdl'].float().log_softmax(1).cpu().numpy()[known].astype(np.float64)
            values = output['value'].float().reshape(-1).cpu().numpy()[known].astype(np.float64)
            if not np.isfinite(logs).all() or not np.isfinite(values).all():
                raise FloatingPointError('Non-finite evaluation output')
            probs = np.exp(logs)
            rows = np.arange(len(labels))
            known_count += len(labels)
            wdl_nll -= float(logs[rows, labels].sum())
            brier += float(np.square(probs - np.eye(3)[labels]).sum())
            predictions = probs.argmax(1)
            confidence = probs[rows, predictions]
            slots = np.minimum((confidence * bins).astype(np.int64), bins - 1)
            reliability[:, 0] += np.bincount(slots, minlength=bins)
            reliability[:, 1] += np.bincount(slots, weights=confidence, minlength=bins)
            reliability[:, 2] += np.bincount(slots, weights=predictions == labels, minlength=bins)
            truth = labels - 1
            delta = values - truth
            absolute += float(np.abs(delta).sum())
            squared += float(np.square(delta).sum())
            value_sum += float(values.sum())
            label_sum += float(truth.sum())
            known_ends += int(stops[known].sum())
            end_error += float(np.abs(delta[stops[known]]).sum())
    finally:
        net.train(previous)
    if not positions:
        raise ValueError(f'No positions evaluated in {split}')
    calibration = [{'lower': index / bins, 'upper': (index + 1) / bins, 'count': int(count),
                    'mean_confidence': float(confidence / count) if count else None,
                    'accuracy': float(hits / count) if count else None}
                   for index, (count, confidence, hits) in enumerate(reliability)]

    def mean(total):
        return float(total / known_count) if known_count else None

    return {'split': split, 'batches': batches, 'positions': positions, 'known_wdl': known_count,
            'ends': ended, 'untrusted_ends': ended - known_ends, 'target_elo': target_elo,
            'policy_top1': correct / positions, 'policy_nll': policy_nll / positions,
            'wdl_nll': mean(wdl_nll), 'wdl_brier': mean(brier), 'wdl_bins': calibration,
            'wdl_ece': mean(np.abs(reliability[:, 1] - reliability[:, 2]).sum()),
            'value_mean': mean(value_sum), 'outcome_mean': mean(label_sum), 'value_mae': mean(absolute),
            'value_rmse': math.sqrt(squared / known_count) if known_count else None,
            'end_value_mae': end_error / known_ends if known_ends else None}


def _train(args, device, amp):
    directory = Path(args.out).resolve()
    destination = directory / 'last.pt'
    resume = _file(args.resume or directory) if args.resume is not None else None
    if destination.exists() and resume != destination:
        raise ValueError('Output already contains last.pt; resume it or choose another directory')
    saved = _load(resume, args.mode)[0] if resume is not None else None
    data = Shards(args.data)
    settings = _settings(args, saved)
    _seed(settings['seed'])
    step, cursor, weights, config = 0, Cursor(), None, None
    parents, teachers = {}, {}
    if saved is not None:
        _same_data(saved, data)
        step, cursor = saved['step'], Cursor(**saved['cursor'])
        if args.steps <= step:
            raise ValueError(f'--steps is a total; resume needs more than {step} steps')
        weights, config, parents = saved['model'], saved['model_config'], dict(saved['parents'])
    for role in ('bc', 'td'):
        if not hasattr(args, role):
            continue
        need_teacher = args.mode == 'distill' or role == 'td'
        supplied = getattr(args, role)
        if saved is not None and not need_teacher and supplied is None:
            continue
        previous = parents.get(role, {})
        source = supplied or previous.get('path')
        if not source:
            raise ValueError(f'{args.mode} requires --{role}')
        parent, identity = _load(source, role, identify=True, expected_hash=previous.get('sha256'))
        _same_data(parent, data)
        parents[role] = identity
        if saved is None and role == 'bc':
            weights, config = parent['model'], parent['model_config']
        if need_teacher:
            teachers[role] = _freeze(_network(parent['model_config'], parent['model'], device))
        del parent
    requested = _config(args.config)
    if config is not None and requested is not None and requested != config:
        raise ValueError('Model config differs from checkpoint')
    if config is None:
        config = SMALL.copy() if requested is None else requested
    online = _network(config, weights, device).train()
    del weights
    ema = _freeze(copy.deepcopy(online)) if args.mode == 'td' else None
    if args.mode == 'td' and settings['td_freeze_backbone']:
        online.requires_grad_(False)
        online.wdl_head.requires_grad_(True)
        online.value_residual.requires_grad_(True)
    trainable = (param for param in online.parameters() if param.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=settings['lr'], weight_decay=settings['weight_decay'])
    rng = None
    if saved is not None:
        optimizer.load_state_dict(saved['optimizer'])
        if ema is not None:
            ema.load_state_dict(saved['ema'])
        rng = saved['rng']
    del saved
    fields = BC_FIELDS if args.mode == 'bc' else (POLICY_FIELDS if args.mode == 'distill' else NUMERIC)
    stream = data.training(settings['batch_size'], seed=settings['seed'], cursor=cursor,
                           history=args.mode == 'distill', fields=fields)
    run = {'format': FORMAT, 'stage': args.mode, 'model_config': config, 'parents': parents, 'settings': settings,
           'dataset': {'manifest': str(data.manifest_path), 'sha256': data.digest},
           'runtime': {'device': str(device), 'amp': 'bf16' if amp else 'off', 'threads': args.threads,
                       'torch_version': str(torch.__version__)},
           'schedule': {'steps': args.steps, 'eval_steps': args.eval_steps, 'eval_every': args.eval_every,
                        'save_every': args.save_every, 'log_every': args.log_every}}
    last_update_epoch = cursor.epoch
    skipped = 0
    with events(directory, args.tensorboard) as log:
        log('start', step, resumed_from=str(resume) if resume else None, **run)
        if rng is not None:
            _restore(rng, device)
        is_cuda = torch.device(device).type == 'cuda'
        positions_since_log = 0
        train_seconds = 0.0
        segment_start = None
        while step < args.steps:
            if segment_start is None:
                if is_cuda:
                    torch.cuda.synchronize(device)
                segment_start = time.perf_counter()
            batch, cursor = next(stream)
            if args.mode in ('td', 'awr'):
                count = len(batch['a'])
                batch = observed_rows(batch)
                skipped += count - len(batch['a'])
                if not len(batch['a']):
                    if cursor.epoch >= last_update_epoch + 2:
                        raise ValueError('No usable transitions in a complete training epoch')
                    continue
            batch = _on(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(args.mode, online, teachers, ema, batch, settings, amp)
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(online.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                _update_ema(ema, online, settings['ema_decay'])
            step += 1
            last_update_epoch = cursor.epoch
            final = step == args.steps
            positions_since_log += len(batch['a'])
            log_due = step == 1 or final or step % args.log_every == 0
            eval_due = args.eval_steps and (final or (args.eval_every and step % args.eval_every == 0))
            save_due = final or step % args.save_every == 0
            if log_due or eval_due or save_due:
                if is_cuda:
                    torch.cuda.synchronize(device)
                train_seconds += time.perf_counter() - segment_start
                segment_start = None
            if log_due:
                log('train', step, stage=args.mode, loss=loss.item(), grad_norm=float(norm),
                    positions=len(batch['a']), skipped_untrusted_since_log=skipped, cursor=asdict(cursor),
                    positions_since_log=positions_since_log, train_wall_seconds_since_log=train_seconds,
                    positions_per_second=positions_since_log / train_seconds, lr=float(optimizer.param_groups[0]['lr']),
                    **({'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                        'cuda_reserved_bytes': torch.cuda.memory_reserved(device)} if is_cuda else {}))
                skipped = positions_since_log = 0
                train_seconds = 0.0
            if eval_due:
                if data.splits['val']:
                    log('eval', step, stage=args.mode, **evaluate(online, data, 'val', batch_size=settings['batch_size'],
                        steps=args.eval_steps, device=device, amp=amp, target_elo=settings.get('target_elo')))
                else:
                    log('eval_skipped', step, split='val', reason='empty validation split')
            if save_due:
                atomic_save(destination, {**run, 'step': step, 'cursor': asdict(cursor), 'model': online.state_dict(),
                                          'optimizer': optimizer.state_dict(), 'ema': ema.state_dict() if ema is not None else None,
                                          'rng': _rng(device)})
    return destination


@torch.inference_mode()
def _infer(net, args, device, amp):
    board = board_at(args.fen, args.moves)
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return {'move': None, 'terminal': outcome.result()}
    squares, meta = encode(board, white_elo=args.white_elo, black_elo=args.black_elo, base=args.base, inc=args.inc,
                          white_clock=args.white_clock, black_clock=args.black_clock)
    squares = torch.as_tensor(squares, dtype=torch.long, device=device).reshape(1, 64)
    meta = conditioned(torch.as_tensor(meta, dtype=torch.float32, device=device).reshape(1, -1), args.target_elo)
    output = forward(net, squares, meta, amp)
    moves = list(board.legal_moves)
    legal = torch.tensor([[action_id(board, move) for move in moves]], device=device)
    move = moves[legal_scores(output['logits'], legal).argmax(1).item()]
    return {'move': move.uci(), 'san': board.san(move), 'value': output['value'].float().item(),
            'wdl_ldw': output['wdl'].float().softmax(1)[0].tolist()}


def main(argv=None):
    args = _parser().parse_args(argv)
    device, amp = _runtime(args)
    if args.mode in STAGES:
        return _train(args, device, amp)
    saved, _identity = _load(args.checkpoint)
    config = _config(args.config)
    if config is not None and config != saved['model_config']:
        raise ValueError('Model config differs from checkpoint')
    net = _freeze(_network(saved['model_config'], saved['model'], device))
    stage, step = saved['stage'], saved['step']
    if args.mode == 'eval':
        data = Shards(args.data)
        _same_data(saved, data)
        del saved
        result = evaluate(net, data, args.split, batch_size=args.batch_size, steps=args.steps, device=device,
                          amp=amp, bins=args.bins, target_elo=args.target_elo)
        with events(args.out, args.tensorboard) as log:
            log('eval', step, stage=stage, checkpoint=str(_file(args.checkpoint)), **result)
    else:
        del saved
        result = _infer(net, args, device, amp)
        with events() as log:
            log('infer', step, stage=stage, **result)
    return result


if __name__ == '__main__':
    main()
