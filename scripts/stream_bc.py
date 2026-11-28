"""Ops-only manual segment-1 release shim (no changes to trainer resume semantics)."""
import runpy
from pathlib import Path
if __name__=='__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'ops/autodl-2026-10/manual_seg1.py'),run_name='__main__')
