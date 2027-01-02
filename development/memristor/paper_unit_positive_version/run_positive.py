"""The version with positive voltages only, both stages: chooses among the 3 networks (keep.py), measures the kept ones
on the new functions, and compares them with the networks of the Fourier study and with the first memristor version
(compare.py). Needs both stages of the first version. Press Run, or: python development/memristor/paper_unit/run_positive.py

A run can stop at any time; running it again continues (finished files are skipped).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for step in (["run.py", "choose"], ["keep.py"], ["run.py", "measure"], ["compare.py"]):
    subprocess.run([sys.executable, str(HERE / step[0]), *step[1:], "--positive"], check=True)
