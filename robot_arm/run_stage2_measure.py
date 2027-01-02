"""Stage two of the robot arm study: trains the architectures kept in stage one, at every size, on 10 new data sets,
then computes the values and the tests of the figure (compare.py). Press Run, or: python robot_arm/run_stage2_measure.py

Needs stage one (run_stage1_choose.py) first. A run can stop at any time; running it again continues. For rented
graphics cards, use cloud.py instead.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "run.py"), "measure"], check=True)
subprocess.run([sys.executable, str(HERE / "compare.py")], check=True)
