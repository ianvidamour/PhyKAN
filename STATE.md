# State of each directory

2 January 2027. A record, not a plan. It is written from each directory's own README and from the stored results;
nothing was run for it. `development/theory/` is not covered.

Three states:

- **Done**: run to the end and checked. It can go to the paper as it stands.
- **More work**: something is missing before it goes to the paper. The column says what.
- **Written, not run**: the code of a simulation exists and has never been run.

This record starts nothing.

## The directories

| Directory | State | Missing before the paper | Written, not run |
|---|---|---|---|
| `cartpole/` | **Done**, with the gaps listed below | the networks listed below, if they are wanted | four networks and seven pairs of network and critic |
| `fourier/` | **Done** | nothing | - |
| `fourier/reparametrization/` | **More work**: results are missing | run on 20 of the study's 60 measuring functions in each family (221 to 240); missing: the original and the restricted filter on the other 40. The sharpest filter is already measured on all 60, in the main study | `run.py --train` trains one block of 20 functions; the other two blocks need a small change in it and have not been run |
| `regression/` | **Done** (216 of 216) | a look at the depth figure; no run | - |
| `motors/` | **Done** (three repeats) | what the result may claim; no run | - |
| `hardware_transfer/` | **Done** as a simulation | nothing was tried on the real board | the board itself: not started |
| `fans/` | **More work**: a pilot | one repeat and five learning rates; the best rate of two networks was the largest tried; the sources for the fans and the damping read again | the full study: `fans/run_fans.py` |
| `robot_arm/` | **More work**: a pilot | one size, one set of poses, four runs a network; more tuning of the pilot was under way on 2 January | the full study: `robot_arm/run_stage1_choose.py`, then `run_stage2_measure.py`; `cloud.py`, for rented graphics cards, never run |
| `development/functions_of_many_inputs/` | **More work**: a pilot | 6 functions and 10 starts where the Fourier study has 60 and 25; the functions that tune also measure; training on hidden sums is not reliable | the full study is **not written**: at least 25 times the pilot, which took about 20 hours on 12 processes |
| `development/theory_compatible_problems/wind_turbines/` | **More work**: a pilot | six sets and one start: more sets and starts | only the pilot's code |
| `development/theory_compatible_problems/accelerator_cavities/` | **More work**: a pilot | three simulated stretches; the version "energy" stopped before 5,880 readings; the constants of the emission law read in a source | the rest of version "energy", with the pilot's code |
| `development/theory_compatible_problems/microscope_focus/` | **More work**: a pilot | the additive network was never run | only the pilot's code |
| `development/memristor/model/` | checked by one program; texts in draft | the decision on the device and on the unit (below) | - |
| `development/memristor/paper_unit/` | run complete (27 and 9 files), four tables | **More work**: the unit is stricter than the paper's; no figure; it waits for the decision below | - |
| `development/memristor/paper_unit_positive_version/` | **Written, not run** | - | `run_positive.py`; as long as `paper_unit/`, about a day |
| `development/memristor/design/` | stored results | **More work**: training with the variation of real devices | not written |
| `development/memristor/calibration/` | a proposal; one calculation | **More work**: everything | steps 1 to 3 are described, their programs not written (`train_connections.py`, a few hours; `chips_with_remedies.py`, minutes; step 3, a few hours); step 4 not designed |
| `development/recalibration/` | a proposal | **More work**: everything | the simulations are described; none is written |
| `development/theory/` | not covered here | - | - |
| `common/`, `zips/` | not studies | - | - |

Outside the repository, the pilot on memristor grids and energy
(`~/Code/PhyKAN_experiments/pilot_studies/memristor_grid_and_energy/`) needs the full protocol before it is used.

## CartPole: what is not stored

Counted from the stored results. A full set is six repeats at every training budget.

**In the table of networks (`cartpole/setups.py`) and never run, with any critic:**

- PhyKAN mean only 16, PhyKAN Q mean only 16
- PhyKAN mean only 19, PhyKAN Q mean only 19

```
python cartpole/run_cartpole.py --networks "PhyKAN mean only 16" "PhyKAN Q mean only 16" --critics 8 16 64 --workers 12
python cartpole/run_cartpole.py --networks "PhyKAN mean only 19" "PhyKAN Q mean only 19" --critics 8 16 64 --workers 12
```

About 7 to 10 hours each on the computer of the study (timed on 30 December 2026).

**Run with the critics of 16 and 8 units; nothing stored with the critic of 64:**

- Sigmoid none 13
- Sigmoid mean only 13, SiLU mean only 13
- Sigmoid mean only 19, SiLU mean only 19, ReLU mean only 19

Sigmoid none 13 and the three with 19 parameters were ordered on a second computer on 30 December 2026; nothing of
them is stored here. The run of the mean-only networks with the critic of 64 was stopped on the same day, unfinished.

**Run with the critics of 64 and 16 units; nothing stored with the critic of 8:** Sigmoid fixed 19.

**Small.** For the networks of 13, 15 and 16 parameters with the critic of 64, the untrained networks (budget 0) are
not stored; the other seven budgets are.

## Decisions that hold a directory back (no run)

- Memristor: whether the device conducts one way or both ways, and whether the unit is the strict one of
  `paper_unit/` or the paper's, with five free settings. Until then `paper_unit/` is not a result, and the positive
  version is not run.
- Regression: the depth figure has not been looked at.
- Motors: what the result may claim.

## Named as possibly wanted; nothing written

- CartPole with critics of 4 and 2 units.
- Photovoltaics as a fair comparison, for the supplement.
- The paper's three applications with the memristor unit through its exact solution
  (`development/memristor/README.md`, "What is missing", 3).
- The four-filter network on the real board (`hardware_transfer/`).
