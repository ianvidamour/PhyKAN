"""Stage one of the smoothness study: trains all 51 architectures on the 60 functions for choosing, then keeps the
winners, the tied and the local winners of each kind (choose.py). Press Run, or: python fourier/run_stage1_choose.py

A run can stop at any time; running it again continues (finished files are skipped). About 3 hours on an Apple
laptop for both stages.
"""
import subprocess
import sys
from pathlib import Path

ENGINE = "laptop"        # "laptop": the graphics card of an Apple computer; "generic": plain PyTorch, any computer
UNTIL = 24               # hour of the day after which no new training starts, for example 21.5

HERE = Path(__file__).resolve().parent
command = [sys.executable, str(HERE / "smoothness" / "run.py"), "choose", "--engine", ENGINE, "--until", str(UNTIL)]
subprocess.run(command, check=True)
subprocess.run([sys.executable, str(HERE / "choose.py")], check=True)
