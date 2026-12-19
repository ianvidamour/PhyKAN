"""Wait for verified six-filter outputs before using the workstation."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / 'PV_Local_LR_Heatmap'
CUTOFF = datetime(2026, 12, 18, 18, 35, tzinfo=timezone.utc)
WIDTHS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)

def verify_parent():
    with (FIRST / 'width_endpoints.csv').open() as file:
        rows = list(csv.DictReader(file))
    expected = {(w, s) for w in WIDTHS for s in range(10, 20)}
    if len(rows) != len(expected) or {(int(r['width']), int(r['seed'])) for r in rows} != expected:
        raise ValueError('Six-filter width results are incomplete.')
    with (FIRST / 'heatmap_endpoints.csv').open() as file:
        rates = list(csv.DictReader(file))
    if len(rates) != 27 or len({(r['actor_lr'], r['critic_lr'], r['seed']) for r in rates}) != 27:
        raise ValueError('Six-filter heatmap results are incomplete.')

print('Waiting for verified six-filter outputs.', flush=True)
while datetime.now(timezone.utc) < CUTOFF:
    state = json.loads((FIRST / 'status.json').read_text())['phase']
    if state == 'complete':
        verify_parent()
        # The first queue holds its lock through scoring and final writes.
        wait = subprocess.run(['/usr/bin/flock', '-n', str(FIRST / 'queue.lock'), '/usr/bin/true'])
        if wait.returncode == 0:
            print('Verified six-filter completion; starting the two-filter grid.', flush=True)
            entry = HERE / 'run_two_filter.py'
            os.execv(sys.executable, [sys.executable, '-u', str(entry), '--workers', '12'])
    elif state == 'failed':
        raise SystemExit('Six-filter queue failed; two-filter launch needs review.')
    time.sleep(30)
raise SystemExit('Two-filter launch cutoff reached; no training started.')
