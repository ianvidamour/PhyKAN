"""The tables of the fans study, from the stored results (no training). Press Run, or: python fans/compare.py

A set of fans counts once: the mean, over its three starts, of the logarithm of the share missed. For each version,
damping, size and moment, the PhyKAN is compared on the same sets with each other network and with the table of the
same size: paired sign-flip test on these logarithms (common/stats.py), Holm correction over all the comparisons. The
moment right after the drift is not tested, because nothing has been learned again yet. Each repeat has its own tests.
When the three repeats are finished, they are also tested together, over 60 sets.

It writes to results/: errors.tsv (every set), summary.tsv (medians), tests.tsv, and chosen.tsv (what was chosen on the
tuning sets).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

import numpy as np                                                  # noqa: E402

from common.stats import holm, paired_comparison                    # noqa: E402
from fans.networks import NAMES                                     # noqa: E402
from fans.protocol import (DAMPINGS, MOMENTS, REPEATS, RESULTS, SIZES, VERSIONS, choose_relearning,  # noqa: E402
                           choose_units, jobs, load, load_relearning, settings, test_sets)
from fans.structure import NEW_READINGS                             # noqa: E402

TESTED = [moment for moment in MOMENTS if moment != "after_0"]
ERROR_COLUMNS = ("repeat", "version", "damping", "parameters", "network", "units", "rate", "fan_set") + MOMENTS
SUMMARY_COLUMNS = ("repeats", "version", "damping", "parameters", "network", "moment", "fan_sets", "median_missed",
                   "quarter_missed", "three_quarters_missed")
TEST_COLUMNS = ("repeats", "version", "damping", "parameters", "opponent", "moment", "missed_divided_by_phykan",
                "low95", "high95", "phykan_better_on", "fan_sets", "p_holm")
CHOSEN_COLUMNS = ("repeat", "version", "damping", "parameters", "network", "units", "rate", "new_readings",
                  "relearned", "relearning_rate", "steps")


def read_repeat(repeat):
    """{(version, damping, name, size): (units, rate, how it learns again, logarithm of the share missed
    [test set, moment])}, or None if the repeat is not finished."""
    done, searched = load(repeat), load_relearning(repeat)
    found = {}
    for cell in settings():
        chosen = choose_units(done, repeat, *cell)
        if chosen is None:
            return None
        how = choose_relearning(searched, repeat, *cell, *chosen)
        wanted = jobs("measure", repeat, *cell, *chosen)
        if how is None or not all(job in done for job in wanted):
            return None
        logs = np.log([done[job] for job in wanted])                # [network, moment]
        found[cell] = (*chosen, how, logs.reshape(len(test_sets(repeat)), -1, len(MOMENTS)).mean(axis=1))
    return found


def read_rivals(repeat):
    """{(rival, damping, size): logarithm of the share missed [test set, moment]}, or None if rivals.py has not run.
    A moment at which a rival has no value holds nan. The known formula has no size ("-")."""
    path = RESULTS / f"rivals_{repeat}.tsv"
    if not path.exists():
        return None
    starts = {}
    for line in path.read_text().splitlines()[1:]:
        rival, size, damping, number, _, *shares = line.split("\t")
        key = (rival, float(damping), size if size == "-" else int(size))
        logs = [np.nan if share == "-" else np.log(float(share)) for share in shares]
        starts.setdefault(key, {}).setdefault(int(number), []).append(logs)
    return {key: np.array([np.mean(sets[number], axis=0) for number in test_sets(repeat)])
            for key, sets in starts.items()}


def in_order():
    """The cells of the networks, sorted for the tables."""
    return [(version, damping, name, size) for size in sorted(SIZES) for version in VERSIONS for damping in DAMPINGS
            for name in NAMES]


def summary_rows(label, networks, rivals):
    """networks: {(version, damping, name, size): logarithms [set, moment]}; rivals: the same from read_rivals."""
    everyone = [(cell[0], cell[1], cell[3], cell[2], networks[cell]) for cell in in_order()]
    everyone += [("-", damping, size, rival, logs) for (rival, damping, size), logs in rivals.items()]
    rows = []
    for version, damping, size, name, logs in everyone:
        for place, moment in enumerate(MOMENTS):
            if not np.isnan(logs[:, place]).all():
                low, middle, high = np.exp(np.percentile(logs[:, place], (25, 50, 75)))
                rows.append((label, version, damping, size, name, moment, len(logs), f"{middle:.5f}", f"{low:.5f}",
                             f"{high:.5f}"))
    return rows


def test_rows(label, networks, rivals):
    pairs = []                                  # what is compared, then the two lists of logarithms
    for version, damping, name, size in in_order():
        if name != NAMES[0]:
            continue
        phykan = networks[version, damping, name, size]
        opponents = {other: networks[version, damping, other, size] for other in NAMES[1:]}
        opponents["Table"] = rivals["Table", damping, size]
        for opponent, logs in opponents.items():
            for moment in TESTED:
                place = MOMENTS.index(moment)
                pairs.append(((version, damping, size, opponent, moment), logs[:, place], phykan[:, place]))
    results = [paired_comparison(other, phykan) for _, other, phykan in pairs]
    corrected = holm([result["p"] for result in results])
    rows = []
    for (what, other, _), result, p in zip(pairs, results, corrected):
        ratio, low, high = np.exp([result["mean_difference"], *result["ci95"]])
        rows.append((label, *what, f"{ratio:.3f}", f"{low:.3f}", f"{high:.3f}", result["runs_better"], len(other),
                     f"{p:.5f}"))
    return rows


def write_table(name, columns, rows):
    lines = ["\t".join(str(value) for value in row) for row in (columns, *rows)]
    (RESULTS / name).write_text("\n".join(lines) + "\n")


def main():
    errors, summary, tests, chosen, finished = [], [], [], [], []
    for repeat in REPEATS:
        found, rivals = read_repeat(repeat), read_rivals(repeat)
        if found is None or rivals is None:
            print(f"repeat {repeat} is not finished: left out")
            continue
        for (version, damping, name, size), (units, rate, how, logs) in found.items():
            for number, shares in zip(test_sets(repeat), np.exp(logs)):
                errors.append((repeat, version, damping, size, name, units, rate, number,
                               *[f"{share:.5g}" for share in shares]))
            for count in NEW_READINGS:
                chosen.append((repeat, version, damping, size, name, units, rate, count, *how[count]))
        networks = {cell: logs for cell, (_, _, _, logs) in found.items()}
        finished.append((networks, rivals))
        summary += summary_rows(repeat, networks, rivals)
        tests += test_rows(repeat, networks, rivals)
    if len(finished) == len(REPEATS):
        networks = {cell: np.concatenate([one[0][cell] for one in finished]) for cell in finished[0][0]}
        rivals = {key: np.concatenate([one[1][key] for one in finished]) for key in finished[0][1]}
        summary += summary_rows("all", networks, rivals)
        tests += test_rows("all", networks, rivals)
    RESULTS.mkdir(exist_ok=True)
    write_table("errors.tsv", ERROR_COLUMNS, errors)
    write_table("summary.tsv", SUMMARY_COLUMNS, summary)
    write_table("tests.tsv", TEST_COLUMNS, tests)
    write_table("chosen.tsv", CHOSEN_COLUMNS, chosen)
    for row in (SUMMARY_COLUMNS, *summary, TEST_COLUMNS, *tests):
        print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main()
