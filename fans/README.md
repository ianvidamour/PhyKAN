# Fans on one structure: finding the resonances and following them when they move

Six fans stand on one structure and shake it. Near a resonance of the structure the shaking is strong. Which small
network learns from one sensor where the resonances are, and learns it again from few readings when they move?

**State: a pilot only.** The results below come from the pilot in `pilot/`. The full study is written in this folder
and has not been run.

**The problem.** The input is the speed of each fan, from half speed to full speed. The output is the reading of one
sensor: the power of the vibration. The fans turn at different speeds, so their powers add, and the reading is a sum of
one curve per fan. Each curve has three resonances, at places nobody knows. Later every resonance moves a little, by
itself, and only 50 to 400 new readings exist.

**What is published and what is assumed.** Everything is simulated. The curve of a resonance is the standard formula
of a damped resonance. The six fans and their range of speeds follow a published array of fans, and the damping (2%
and 1%) the design values for concrete and steel; both were taken from summaries and must be read again in the
sources. Assumed: three resonances per fan and their strengths, the noise of the sensor (5%), and the drift (up to 2%
of the range of speeds).

**The networks.** Each has 55, 109 or 163 parameters.
- *PhyKAN Q:* band-pass filters on each input, added; no hidden layer.
- *Additive sigmoid:* the same with sigmoids in place of the filters.
- *Standard sigmoid* and *standard SiLU:* one hidden layer, in which every unit sees all the inputs.

**Two versions.**
- *Random start:* every network starts at random, with its usual units.
- *Start on the peaks:* a sweep of 8,000 readings shows the peaks roughly, and every network starts with its units on
  them, as well as its kind of unit can draw a peak. The sensor reads power, so the units may be squared: a squared
  filter is exactly the curve of one resonance. The networks of sigmoids are tried with plain and with squared units,
  and keep the better.

**The method.** Every network learns in the same way, by fitting fresh noisy readings for 3,000 steps. After the drift
it goes on learning from the new readings. The learning rate, the kind of units and the way of learning again are
chosen on six sets of fans. The network is then trained on 20 new sets, with three random starts each. The whole is
done three times, with different sets. Two rivals are not networks: a table, and the formula of the resonances itself
with the old places known.

**Results of the pilot.** Start on the peaks; 20 sets, three starts, once. Median share of the reading that is missed
(lower is better).

| | Parameters | Damping 2%: before the drift | 100 new readings | 400 | Damping 1%: before | 100 | 400 |
|---|---|---|---|---|---|---|---|
| PhyKAN Q | 109 | 0.4% | 1.5% | 0.5% | 0.7% | 4.0% | 0.9% |
| PhyKAN Q | 55 | 1.5% | 3.4% | 1.8% | 1.8% | 4.4% | 1.7% |
| Additive sigmoid | 109 | 0.9% | 2.3% | 1.1% | 1.7% | 5.7% | 2.1% |
| Standard sigmoid | 105 | 18.0% | 19.6% | 17.7% | 26.0% | 33.1% | 26.6% |
| Standard SiLU | 105 | 31.3% | 35.3% | 31.9% | 40.5% | 44.5% | 39.7% |
| Table | 109 | 5.2% | 10.4% | 6.8% | 21.0% | 29.4% | 25.9% |
| Table | 235 | 0.3% | 4.8% | 1.0% | 3.4% | 17.3% | 7.1% |
| Known formula | | | 0.1% | 0.0% | | 0.3% | 0.0% |

At 109 parameters the PhyKAN misses less than the additive sigmoid in 16 to 20 of the 20 sets (p at most 0.002), and
less than the standard sigmoid and the table of the same size in all 20 (p = 0.0001). Tests: paired by set, sign
flips, Holm correction. With a random start and plain units (six sets, one start, 109 parameters, damping 2% and 1%)
the PhyKAN missed 4.7% and 10.2%, the additive sigmoid 9.1% and 21.3%, the standard sigmoid 17.9% and 30.2%, the
standard SiLU 34.9% and 64.8%, and the table of the same size 5.6% and 21.1%.
Figure: `pilot/figure_pilot/outputs/figure_pilot.png`.

**Limits.**
- A pilot: one repeat, and five learning rates. For the additive sigmoid and the standard sigmoid the best rate was
  the largest tried, so they may do better. The full study tries larger rates.
- The resonances, their drift and the noise are assumed. No structure was measured.
- The formula of the resonances, with the old places known, is ahead of every network. The study compares networks;
  it does not replace the formula.
- The networks fit the reading of the sensor. Nothing is controlled, and nothing is learned from reward.
- The start on the peaks uses the known damping to set the width of each unit.

**Running it.** Press Run on `fans/run_fans.py`. Networks that are already in `results/` are not trained again.
`fans/compare.py` makes the tables without training. `fans/checks/reproduce_pilot.py` trains 30 networks of the pilot
again with the code of the study and compares them with the pilot's stored results. The check was run on 2 January
2027: all 44 comparisons agree within one part in a hundred, and 43 of them to five digits or more. The full study
has not been run yet.
