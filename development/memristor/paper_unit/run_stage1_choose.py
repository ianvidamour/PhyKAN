"""Stage one of the memristor study: trains the 3 memristor networks on the 60 functions for choosing, then keeps
the best and those tied with it (keep.py). Press Run, or: python development/memristor/paper_unit/run_stage1_choose.py

A run can stop at any time; running it again continues (finished files are skipped).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "run.py"), "choose"], check=True)
subprocess.run([sys.executable, str(HERE / "keep.py")], check=True)
