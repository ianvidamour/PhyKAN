# Functions of many inputs: does the lead of the wiring grow with the number of inputs?

The Fourier study compares networks on sums of curves of five inputs. This pilot asks the same question with 4 to 32
inputs, and on functions where the inputs act together through hidden sums. It is the numerical companion of
the [theory under development](../theory/README.md).

**State: a pilot only.** Its code is in `pilot/` as it was run. The full study is described below and has not been
written.

**The problem.** Each input acts through its own curve, drawn as in the Fourier study. z is the sum of these curves;
z_a and z_b are such sums over the two halves of the inputs. Seven kinds of function:

| Kind | Function | Hidden sums |
|---|---|---|
| Sum: smooth, less smooth, not smooth | y = z | none |
| Square | y = z² | one |
| Wave | y = sin(2.5 z) | one |
| Product | y = z_a · z_b | two |
| Two stages | y = (z_a² − 1 + z_b)² | two, one after the other |

**The networks.** Four, with the same number of parameters within 5% (49 to 622, growing with the inputs).
- *PhyKAN:* Q filters on every connection, added.
- *Additive network:* the same with sigmoids in place of the filters.
- *Fixed peaks:* the same with peaks at fixed places, only their heights trained. It is a table with smooth entries.
- *Standard network:* every unit sees all the inputs; sigmoid or SiLU units, one or two hidden layers, the best of
  eight versions.

The first three have one hidden node for each hidden sum of the function.

**The method.** Six functions for each kind and each number of inputs: 168 cases. 64 training points for every input,
5,000 training steps. Every version of every network has its learning rate tuned, with five starts at each rate. The
best version of each network is then trained from ten new starts, and each is scored once on 8,192 test points. Simple
rivals are fitted to the same points: a polynomial, tables, stored points, forests and boosted trees.

**Results of the pilot.** Share of the function's variance that is missed (1 is no better than the mean); median of
the six functions; of the ten starts, the one with the lowest validation error. The four numbers are for
4 / 8 / 16 / 32 inputs.

| Kind | PhyKAN | Additive network | Standard network |
|---|---|---|---|
| Sum, smooth | 0.0001 / 0.0001 / 0.0003 / 0.0007 | 0.0001 / 0.0003 / 0.0007 / 0.0008 | 0.007 / 0.063 / 0.29 / 0.54 |
| Sum, less smooth | 0.003 / 0.005 / 0.006 / 0.008 | 0.004 / 0.006 / 0.007 / 0.008 | 0.029 / 0.096 / 0.34 / 0.58 |
| Sum, not smooth | 0.12 / 0.12 / 0.13 / 0.14 | 0.13 / 0.15 / 0.16 / 0.17 | 0.28 / 0.40 / 0.65 / 0.79 |
| Square | 0.0004 / 0.0009 / 0.0012 / 0.0020 | 0.0012 / 0.0017 / 0.0025 / 0.0024 | 0.27 / 0.72 / 0.94 / 0.96 |
| Wave | 0.005 / 0.007 / 0.004 / 0.005 | 0.043 / 0.010 / 0.008 / 0.010 | 0.99 / 1.0 / 1.0 / 1.0 |
| Product | 0.0006 / 0.0015 / 0.0032 / 0.0016 | 0.015 / 0.006 / 0.009 / 0.007 | 0.086 / 0.53 / 0.95 / 0.99 |
| Two stages | 0.097 / 0.064 / 0.077 / 0.15 | 0.054 / 0.011 / 0.019 / 0.043 | 0.54 / 0.85 / 1.0 / 1.2 |

- *Against the standard network.* The lead grows with the number of inputs. On smooth sums the standard network's
  error grows from 0.007 to 0.54, while the wiring stays below 0.001. On every function with a hidden sum the standard
  network misses half or more from 8 inputs.
- *Against the simple rivals.* On plain sums a table for each input is the best method, ahead of both networks. On
  functions with a hidden sum every rival fails: from 8 inputs they miss 0.77 to 1.2.
- *Filter against sigmoid.* No single winner. On the product the filter's error is 3 to 30 times lower. On the wave it
  is about 2 times lower. On the two stages the sigmoid's error is 4 to 13 times lower. On the square they are level.
- *Reliability.* On plain sums every start of the PhyKAN trains. On functions with a hidden sum only 15% to 75% of the
  PhyKAN's starts, and 10% to 100% of the additive network's, come within 3 times of the best one.

**Limits.**
- A pilot: 6 functions and 10 starts where the Fourier study has 60 and 25, one training length, and the functions
  that tune a network are the ones that measure it.
- On functions with a hidden sum the ranking of filter and sigmoid depends on the start. With the typical start of
  the ten in place of the best, the sigmoid is ahead on the square.
- The simple rivals were compared with the networks at 4 to 16 inputs.
- Only the first of the four tables was computed a second time with separate code.

**The full study, not written.** The protocol of the Fourier study on these functions: 60 functions to tune and 60 new
ones to measure, 25 starts, training lengths from 500 to 20,000, 4 to 64 inputs, and one rule for the start on hidden
sums that is fixed before the run. It needs at least 25 times the computing of the pilot, which took about 20 hours on
12 processes.

**Running it.** From `pilot/`: `python proper_report.py` prints the four tables of each kind from the stored results,
in seconds. `python rivals.py report` and `python trees.py report` print the rivals' tables.
