"""Stage two of the smoothness study: trains the networks kept in stage one on 60 new functions, then computes the
values and the tests of the figure (compare.py). Press Run, or: python fourier/run_stage2_measure.py

Needs stage one (run_stage1_choose.py) first. A run can stop at any time; running it again continues.
"""
import subprocess
import sys
from pathlib import Path

ENGINE = "laptop"        # "laptop": the graphics card of an Apple computer; "generic": plain PyTorch, any computer
UNTIL = 24               # hour of the day after which no new training starts, for example 21.5

HERE = Path(__file__).resolve().parent
command = [sys.executable, str(HERE / "smoothness" / "run.py"), "measure", "--engine", ENGINE, "--until", str(UNTIL)]
subprocess.run(command, check=True)
subprocess.run([sys.executable, str(HERE / "compare.py")], check=True)
