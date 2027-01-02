"""Stage one of the robot arm study: trains the 18 architectures on the 10 data sets for choosing, then keeps the best
of each kind and those tied with it (choose.py). Press Run, or: python robot_arm/run_stage1_choose.py

A run can stop at any time; running it again continues (finished files are skipped). For rented graphics cards, use
cloud.py instead.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "run.py"), "choose"], check=True)
subprocess.run([sys.executable, str(HERE / "choose.py")], check=True)
