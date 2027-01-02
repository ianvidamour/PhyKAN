"""Stage two of the memristor study: trains the kept memristor networks on the 60 functions for measuring, then
compares them with the networks of the Fourier study (compare.py). Needs stage one first.
Press Run, or: python development/memristor/paper_unit/run_stage2_measure.py

A run can stop at any time; running it again continues (finished files are skipped).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "run.py"), "measure"], check=True)
subprocess.run([sys.executable, str(HERE / "compare.py")], check=True)
