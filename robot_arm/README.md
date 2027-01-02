# Six-axis robot arm: the position of the tool from the joint angles

A robot arm has six joints. Which network of about 2,000 parameters learns where the tool is, when the positions it
learns from were measured with imperfect motors?

**State: a pilot only.** The results below come from the pilot in `pilot/`. The full study is written in this folder
and has not been run.

**The problem.** The input is the six joint angles. The output is the position of the tool: x, y and z, in metres. The
motors are not exact, so every joint angle is off by a random amount of up to 0.1 radians, and the networks learn from
the positions measured that way. They are scored against the true positions, which they never see.

**What is published and what is simulated.** Everything is simulated. The arm is the ABB IRB120 of the submitted
paper, with its published equations and the same split: 12,000 poses to train, 3,000 to validate, 5,000 to test. The
poses of the pilot were generated here from those equations; they are not the files of the submitted paper.

**Why this task is here.** It is a main result of the submitted paper. The position is not a sum of one curve for each
joint: the joints act together through products of sines and cosines. So the theory promises no lead for the wiring on
this task, and the pilot finds none.

**The networks.** Each has 1,998 parameters, within 5%.
- *Standard sigmoid, standard SiLU, standard ReLU:* every unit sees all the inputs; 2, 3 and 4 hidden layers were
  tried.
- *PhyKAN Q:* Q filters on every connection, added, with a sigmoid node after each sum; 2, 3 and 4 hidden layers were
  tried.
- *PhyKAN with the original filter, additive sigmoid, additive SiLU:* the same wiring with another curve on every
  connection; 2 hidden layers only.

**The method of the pilot.** One set of 20,000 poses. Every setting of every network (layers, learning rate, how the
rate falls, and for the wiring whether the sums are normalised) was compared on three runs, by validation error only.
The best setting of each network was then trained on four new runs of 100,000 steps. A run is a new split into
training and validation poses and a new start.

**Results of the pilot.** Distance between the output and the true position, median over the 5,000 test poses; mean
and range of the four runs (lower is better).

| Network | Hidden layers | Distance, mm | Range, mm |
|---|---|---|---|
| Standard SiLU | 4 | 4.46 | 4.28 to 4.63 |
| Standard sigmoid | 3 | 4.99 | 4.82 to 5.35 |
| PhyKAN Q | 4 | 5.79 | 4.75 to 6.30 |
| PhyKAN Q | 2 | 6.62 | 5.32 to 7.63 |
| PhyKAN, original filter | 2 | 8.02 | 6.70 to 8.49 |
| Additive SiLU | 2 | 8.48 | 7.15 to 9.53 |
| Additive sigmoid | 2 | 11.48 | 9.76 to 13.48 |
| Standard ReLU | 4 | 15.16 | 13.43 to 16.97 |

The standard networks with SiLU and sigmoid units are ahead of every network of the wiring: the PhyKAN Q misses by 1.3
times the distance of the standard SiLU. The PhyKAN Q is 2.6 times ahead of the standard ReLU. With two hidden layers
the Q filter is 1.7 times ahead of the additive sigmoid and 1.3 times ahead of the additive SiLU; its range overlaps
that of the additive SiLU. Four runs allow no test of significance.
Figure: `pilot/figure_pilot/outputs/figure_pilot.png`.

**Limits.**
- A pilot: one size, one set of poses, four runs for each network.
- The additive networks and the original filter were tried with two hidden layers only, the Q filter and the standard
  networks with two to four. The comparison of filter with sigmoid therefore holds at two hidden layers.
- Only the forward problem: from the angles to the position.

**The full study, written and not run.** Six kinds of network (PhyKAN with the original filter, PhyKAN Q, additive
sigmoid, standard sigmoid, standard SiLU, standard ReLU), each with 1, 2 and 3 hidden layers. Stage one chooses the
number of layers of each kind at 2,000 parameters, on 10 sets of poses, from validation errors. Stage two trains the
chosen ones at 500, 2,000, 5,000 and 10,000 parameters on 10 new sets, three starts each, and tests them against the
true positions (paired by set, sign flips, Holm correction).

**Running it.**
- `python robot_arm/checks/agreement.py`: the fast training against the plain network, about a minute.
- `python robot_arm/run_stage1_choose.py`, then `python robot_arm/run_stage2_measure.py`: the full study. A run can
  stop at any time and continue.
- `python robot_arm/pilot/figure_pilot/extract_data.py`, then `make_figure.py` in the same folder: the pilot's figure
  from its stored runs.
