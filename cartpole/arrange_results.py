"""Moves CartPole results stored in the arrangement used until 30 December 2026,
    repeat_<n>/standard_12deg_critic<width>/<network>/<normalisation>/<shape>/budget_<steps>/
into the arrangement by number of parameters (cartpole/setups.py, folder()),
    parameters_<count>/<network>/critic_<width>/repeat_<n>/budget_<steps>/
Runs that were started before that day still write the old one: run this when they have finished, or after unpacking
their results. Files are only renamed; nothing is changed, and nothing that is already in place is overwritten.

    python cartpole/arrange_results.py            (shows what would move)
    python cartpole/arrange_results.py move
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cartpole import setups as su      # noqa: E402

LEAVE = ["PhyKAN fixed 13", "PhyKAN Q fixed 13"]     # still running, so not moved; empty the list when they finish

# name in cartpole/setups.py: old folder
OLD = {
    "PhyKAN fixed 13": "phykan/fixed_0.197_output_gain32/4-1",
    "PhyKAN Q fixed 13": "phykan_q/fixed_0.197_output_gain8/4-1",
    "SiLU none 13": "silu/no_normalisation/4-2-1",
    "SiLU fixed 13": "silu/fixed_1/4-2-1",
    "Sigmoid none 13": "sigmoid/no_normalisation/4-2-1",
    "SiLU BN 15": "silu/batchnorm_from_1/4-2-1",
    "PhyKAN fixed 16": "phykan/fixed_0.197_output_gain8/4-1-1",
    "PhyKAN Q fixed 16": "phykan_q/fixed_0.197_output_gain8/4-1-1",
    "PhyKAN fixed 19": "phykan/fixed_0.197/4-1-1-1",
    "PhyKAN Q fixed 19": "phykan_q/fixed_0.197/4-1-1-1",
    "SiLU none 19": "silu/no_normalisation/4-2-2-1",
    "SiLU fixed 19": "silu/fixed_1/4-2-2-1",
    "ReLU none 19": "relu/no_normalisation/4-2-2-1",
    "ReLU fixed 19": "relu/fixed_1/4-2-2-1",
    "Sigmoid none 19": "sigmoid/no_normalisation/4-2-2-1",
    "Sigmoid fixed 19": "sigmoid/fixed_0.394/4-2-2-1",
    "SiLU BN 23": "silu/batchnorm_from_1/4-2-2-1",
    "ReLU BN 23": "relu/batchnorm_from_1/4-2-2-1",
}


def moves():
    """[(old folder, new folder)] of every network, critic, repeat and budget found in the old arrangement."""
    names = {old: name for name, old in OLD.items()}
    found = []
    for old in sorted(su.NETWORKS_DIR.glob("repeat_*/standard_12deg_critic*/*/*/*/budget_*")):
        repeat, task, *network, budget = old.relative_to(su.NETWORKS_DIR).parts
        name = names["/".join(network)]              # stops here if a folder is unknown
        if name not in LEAVE:
            numbers = [int(re.search(r"\d+$", text).group()) for text in (task, repeat, budget)]
            found.append((old, su.folder(name, *numbers)))
    return found


def main():
    found = moves()
    taken = [new for _, new in found if new.exists()]
    assert not taken, f"already there, nothing moved: {taken[0]}"
    for old, new in found:
        if sys.argv[1:] == ["move"]:
            new.parent.mkdir(parents=True, exist_ok=True)
            os.rename(old, new)
            for folder in list(old.parents)[:5]:      # the old folders, once they are empty
                if [f.name for f in folder.iterdir()] not in ([], [".DS_Store"]):
                    break
                (folder / ".DS_Store").unlink(missing_ok=True)
                folder.rmdir()
        else:
            print(old.relative_to(su.NETWORKS_DIR), "->", new.relative_to(su.NETWORKS_DIR))
    print(f"{len(found)} folders", "moved" if sys.argv[1:] == ["move"] else "to move")


if __name__ == "__main__":
    main()
