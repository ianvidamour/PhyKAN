# Memristors

> Draft of 2 January 2027. The wording is not yet approved.

**Aim.** All the work on memristor PhyKANs in one place, so that the model, the mathematics and the design can be checked before anything is built on them or enters the paper.

**Where it stands.** Nothing in this folder is a result of the paper yet. The model of the unit has been checked against the paper's text, the paper's published code and the paper's printed curves: the code is right and one equation printed in the Methods is wrong. The exact solution of the unit takes the place of the paper's trained copy of the circuit (`model/METHOD.md`). Three questions are open, and only the circuit's author can close them (`model/MODEL.md`). No run is in progress and none is proposed here.

## The parts

```
 device law ──> the unit of the paper ──> networks of units against other networks
                    model/                   paper_unit/   (paper_unit_positive_version/)

 measured device ──> a cell on crossing wires ──> count of devices, energy, real chips
                                  design/

 devices that differ from the plan ──> what is corrected, and in which order the cells are written
                                                       calibration/
```

| Folder | What it holds | State |
|---|---|---|
| `model/` | The unit of the paper: what is written, what is coded, our check of both. The method that needs no trained copy of the circuit. The measurements needed. | Checked by one program; texts in draft |
| `paper_unit/` | PhyKANs built from that unit, against every network kept in the Fourier study, on smooth, less smooth and not smooth functions | Run complete (27 and 9 files); four tables; no figure. Waits for the open questions of `model/` |
| `paper_unit_positive_version/` | The same study with the voltages of every unit kept positive; its files take the place of those of `paper_unit/` | Written, never run |
| `design/` | A different cell, a diode in series with a memristor on crossing wires, built on a measured device: how many devices and how much energy a network needs, and what real chips do to it | Stored results, one command |
| `calibration/` | A proposal for keeping the trained curves on devices that differ from the plan: what is corrected, in which order the cells are written, and the steps to be run, in order | Proposal; one calculation on ideal cells; nothing simulated with the measured device; none of the steps started |

Outside the repository, only read from here:

- the paper's own memristor code: branch `main` of the paper's published repository, folder `MemKAN/`. Its circuit script is the source of the equations; its trained copy of the circuit is stored here as plain numbers (`model/trained_copy.npz`).
- the pilot on grids and energy: `~/Code/PhyKAN_experiments/pilot_studies/memristor_grid_and_energy/`.

## Why three studies and one model

`paper_unit/` and `design/` answer different questions with different devices. `paper_unit/` asks whether the advantage of the PhyKAN survives when each filter becomes the unit drawn in the paper (one amplifier for every unit). `design/` asks what a memristor network of this wiring costs in devices and energy when the curves are built from many small cells and one amplifier serves a whole sum. Both stand on a law for the current of the device, and `model/` is where that law and the circuit around it are checked. A change in `model/` (the device conducts both ways; other fixed resistors) reaches `paper_unit/` first.

## Checking it, in order

| # | Command | Time | Shows |
|---|---|---|---|
| 1 | `python development/memristor/model/check_model.py` | a minute | the equations, the exact solution, the printed equation, the printed curves, the paper's trained copy |
| 2 | `python development/memristor/paper_unit/checks/agreement.py` | a minute | the circuit file and the trainer of the network study |
| 3 | `python development/memristor/paper_unit/keep.py`, then `compare.py` | seconds | the study's four tables again from its stored results |
| 4 | `python development/memristor/design/checks/equations.py` | seconds | the cell's equations and its gradient |
| 5 | `python development/memristor/design/tables.py` | seconds | every table of the design study from its stored results |

## What is missing

1. The answers of the circuit's author to the eight points of `model/MODEL.md`.
2. A decision on the device (one direction or both); with both, the positive version is the study to run.
3. The networks of the paper's three applications trained through the exact solution in place of the copy: not written.
4. Training with the variation of real devices in the loop (`design/`): not written. `calibration/` proposes how, together with a way of writing the cells, and lists what is to be run, step by step; nothing of it is started.
5. A figure: none is drawn.
6. Whether the inputs of the units in the paper's trained networks stayed between 0 and 1 V, the range of the trained copy: those networks are not stored here.
