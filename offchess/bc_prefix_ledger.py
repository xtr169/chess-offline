"""Read-only cross-check of the real, append-only BC training counters at a clean boundary."""
import json
from pathlib import Path


def completed_prefix(metrics: Path, last_step: int, positions: int) -> tuple[int, int]:
    step = rows = 0
    with metrics.open('r', encoding='utf8') as src:
        for lineno, line in enumerate(src, 1):
            if not line.endswith('\n'):
                raise ValueError(f'incomplete ledger entry {lineno}')
            e = json.loads(line)
            if e.get('event') != 'train':
                continue
            current, count = e['step'], e['positions_since_log']
            if (e.get('stage') != 'bc' or type(current) is not int or not step < current <= last_step
                    or type(count) is not int or not 0 < count <= (current - step) * 256):
                raise ValueError(f'out-of-sequence BC receipt on line {lineno}')
            step, rows = current, rows + count
    if (step, rows) != (last_step, positions):
        raise ValueError(f'prefix ledger mismatch: {(step, rows)} != {(last_step, positions)}')
    return step, rows
