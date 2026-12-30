"""Trains and tests CartPole networks with the method of cartpole/method.py. Choose the runs below and press Run, or
    python cartpole/run_cartpole.py --workers 32                                          (the runs below)
    python cartpole/run_cartpole.py --workers 32 --networks "Sigmoid none 13" --critics 16 8

--networks takes names of the table in cartpole/setups.py, or parts of them ("mean only": every network with it).
A run can stop at any time; running it again continues (finished networks are not trained again).
Results: cartpole/results/networks/parameters_<count>/<network>/critic_<width>/repeat_<n>/budget_<steps>/
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cartpole import method, setups as su      # noqa: E402

# The runs, in this order: (networks, critic widths)
RUNS = [(["Sigmoid none 19"], [8]),
        (["Sigmoid none 13"], [64, 16, 8]),
        (["SiLU mean only", "ReLU mean only", "Sigmoid mean only"], [64, 16, 8])]
REPEATS = [1, 2, 3, 4, 5, 6]
WORKERS = 8                                    # networks trained at the same time, about the number of processor cores
# critic width: training budgets (0: the untrained networks)
BUDGETS = {64: [0, 50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 350_000],
           16: [0, 50_000, 150_000, 250_000, 350_000],
           8: [0, 50_000, 150_000, 250_000, 350_000]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--networks", nargs="+", help="instead of the runs in this file")
    p.add_argument("--critics", type=int, nargs="+", default=[64, 16, 8], choices=[64, 16, 8], help="with --networks")
    p.add_argument("--repeats", type=int, nargs="+", default=REPEATS)
    p.add_argument("--budgets", type=int, nargs="+", help="instead of the budgets of each critic")
    a = p.parse_args()
    runs = [(a.networks, a.critics)] if a.networks else RUNS
    for texts, _ in runs:
        for text in texts:
            assert su.find([text]), f"no network of cartpole/setups.py is called {text}"
    # Compiles the trainer first, so that it always belongs to the code.
    subprocess.run(["sh", str(HERE.parent / "common" / "fast_trainer" / "build.sh")], check=True, cwd=HERE.parent)
    for texts, critics in runs:
        names = su.find(texts)
        for repeat in a.repeats:
            for critic in critics:
                print(f"repeat {repeat}, critic {critic}: {', '.join(names)}", flush=True)
                method.main(names, critic, repeat, a.budgets or BUDGETS[critic], a.workers)


if __name__ == "__main__":
    main()
