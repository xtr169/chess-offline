"""Freeze one raw-policy arena book that excludes both previously used 64-opening panels."""
from pathlib import Path
import sys
from freeze_bc_mode_openings import main as freeze

BOOKS=Path(__file__).resolve().parents[1]/'ops/benchmarks'
if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('usage: freeze_kd4_openings.py SOURCE_TSV_DIR NEW_DIR')
    freeze(Path(sys.argv[1]), BOOKS/'rankprobe-v1/openings.json', Path(sys.argv[2]),
           extra=[(BOOKS/'bc-rank4-policy-v1/openings.json','c586b0b6e29419c8c64866538cc73a510598b45946c6303fb0aee68473936c1f')],
           domain='offchess-distill-rank4-200k-raw-arena-v1',prefix='kd4-')
