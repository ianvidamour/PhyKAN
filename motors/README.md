# Cancelling the vibration of rotating machines

Four machines turn on one base and shake it. An actuator pushes on the base to cancel the vibration. Which small
network learns the best command from reward, at the same number of parameters?

**The problem.** The input is the shaft angle of each machine, and the output is the command to the actuator. The reward
is minus the square of the force that is left on the base. The vibration of a machine repeats at every turn, and the
vibrations add up. The best command is therefore a sum of one curve per machine.

**What is measured and what is simulated.** The study is a simulation built from two real rigs. The vibration curves
were measured on two motors that share a base (Gutierrez and Simon, Mendeley Data 9t753z5373, CC BY 4.0). The answer of
the base to a command is the published model of the active suspension of Grenoble (Landau et al., European Journal of
Control 19, 2013). Two of the four machines have the curve of the first motor and two that of the second. They turn at
constant speeds, drawn at random between 50 and 95 turns per second.

**The networks.** Each has 37, 73 or 109 parameters.
- *PhyKAN Q:* band-pass filters on each input, added; no hidden layer.
- *Additive sigmoid:* the same with sigmoids in place of the filters.
- *Standard sigmoid* and *standard SiLU:* one hidden layer, in which every unit sees all the inputs.

**The method.** Every network learns in the same way, from reward, for 5,000 seconds of machine time. The learning rate
of each network is chosen on six sets of machines. The network is then trained on 20 new sets, with three random starts
each. The whole study is done three times, with different sets.

**Results.** Median share of the vibration's power that is left, over the 60 sets (lower is better). "Noise" is an
unpredictable part of the sensor's reading, as strong as the vibration.

| Parameters | Noise | PhyKAN Q | Additive sigmoid | Standard sigmoid | Standard SiLU |
|---|---|---|---|---|---|
| 37 | no | 29.0% | 33.8% | 41.1% | 43.2% |
| 73 | no | 17.5% | 26.4% | 32.9% | 38.2% |
| 109 | no | 17.5% | 23.6% | 29.9% | 37.4% |
| 37 | yes | 34.8% | 37.4% | 42.6% | 44.0% |
| 73 | yes | 28.8% | 34.8% | 38.1% | 40.6% |
| 109 | yes | 28.4% | 34.1% | 37.9% | 40.2% |

The PhyKAN leaves significantly less vibration than both standard networks at every size, with and without noise
(p < 0.001). It also leaves less than the additive sigmoid: clearly at 73 and 109 parameters (p < 0.001), and by a small
margin at 37 (p = 0.003 without noise, 0.03 with noise). Tests: paired by set, sign flips, Holm correction over the 18
comparisons.

**Limits.**
- The networks still leave a part of the vibration. The study compares networks of equal size; it does not replace a
  specialised controller.
- Only the part of the vibration that repeats at every turn is simulated. On the shared base this is 71% of the second
  motor's vibration, but only 2% of the first motor's.
- The curve of a motor is assumed to be the same at another speed.
- The learning uses the published model of the base. A command does not change how the machines turn.

**Running it.** Put `model_sec.mat`, from github.com/macs-lab/macs-arb-adaptive-regulation-benchmark, in `motors/data/`;
its authors state no licence, so it is not included here. Then press Run on `motors/run_motors.py`. Networks that are
already in `results/` are not trained again. `motors/compare.py` makes the tables without training.
