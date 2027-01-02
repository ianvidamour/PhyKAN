# Recalibration: bringing a chip back to the trained network

**Aim.** Find out when a PhyKAN can recover the required performance with fewer readings or adjustments
than an additive or standard network.

**Under development.** [Start with the maths of one sum](MATHS.md), then see the
[error limit](ERROR_LIMIT.md) and the [comparison at equal accuracy](READINGS.md). The experiments below are proposals.
The table is a calculation of curve overlap.

## The problem

Fabrication errors can make initial calibration necessary. Later changes with temperature or age can require
recalibration. Count scalar readings, reference inputs and adjusted settings separately. Whether a chip needs
intervention depends on the task tolerance.

The [transfer study](../../hardware_transfer/chip_errors.py) uses static component errors. Of the 347 CartPole
controllers passing all 500 starts before transfer, 56 failed at least once after loading the nominal settings.
Rereading only the sums and adjusting their gains and offsets restored all 56. Full calibration did too.
The time and cost of repeat calibration and the comparison with sigmoid networks remain open.

## The system

```
trained network → settings → CHIP (errors, drift) → readings → compare with the trained curves → corrections
                                ↑                                                                     │
                                └─────────────────────────────────────────────────────────────────────┘
```

The proposed comparison considers three levels of correction.

1. **A shared reference** can sometimes correct the whole chip with one number.
2. **Each sum** can have its own scale and offset, two numbers per node (step 6 of the transfer study).
3. **Each filter** has three settings (step 5 of the transfer study).

The order of their costs depends on how the circuit is read and programmed.

## The idea

The curve on a connection is a sum of a few elements. In a PhyKAN an element is a filter and its curve is a **peak**. In
the additive network an element is a sigmoid and its curve is a **step**. A peak and a step have three settings each:
where it sits, how high it is, how sharp it is. So the number of settings is the same. What differs is what one wrong
setting does to the curve.

1. **Height errors spread differently.** If the height of a peak is wrong, the curve is
   wrong near that peak: for Q = 3, a fifth of the error is left one octave away and 3% a decade away. If the height of
   a step is wrong, the curve is wrong for every input above the step, because a step that has risen stays up. A reading
   at any input then shows the errors of the steps below it, added. Adjacent peak responses also overlap.
   A joint fit or differences between successive readings can help separate step heights.

2. **Shared references can remove shared drift.** In the proposed filter model the centre is the clock
   times a ratio of capacitors, centre = clock / (2π) · √(C2 C3 / (CA CB)), and its sharpness is a ratio of capacitors
   alone (Baccigalupi and Liccardo, IMEKO TC4 2007, for the chip before ours; `hardware_transfer/transfer.py`). If the
   centres and input frequencies move by the same factor, the ratio f/c in the ideal Q response stays fixed.
   If only the centres move together, rescaling the frequencies by that factor restores the ratio. A shared
   voltage reference can also help sigmoids. Measure the common and individual changes for both circuits.

3. **Fewer sums than a standard network.** With K elements on a connection, the wiring has 3K numbers where a standard
   network has one weight. For wide dense networks with the same parameter budget, fixed input and output sizes
   and the same depth of at least two hidden layers of equal width, the ratio of standard to PhyKAN sums approaches
   √(3K). The additive network has this too. [Proposition 18](../theory/PROOFS.md#6-recalibration-under-development)
   gives the assumptions and the count when the budgets differ.

Point 3 counts sums. Points 1 and 2 suggest physical differences to investigate.

## Why this is promising

- **Correcting by readings already works for this network**, in simulation: the table of the transfer study.
- **Point 2 assumes stable capacitor ratios and sharpness.** The actual tracking of the tones needs checking.
- **Point 1 can be calculated.** The table gives the condition number of the Gram matrix of the normalised
  responses to small changes in height. A value of 1 means the responses are orthogonal on the chosen grid.
  The table does not count readings or adjustment rounds. For example, with K unknown heights and known
  shapes, K independent noiseless scalar equations determine the heights for either basis by a joint solve.

| Elements on a connection | Heights corrected: peaks | Heights corrected: steps |
|---|---|---|
| 3 | 6 | 33 |
| 5 | 12 | 144 |
| 8 | 17 | 491 |
| 5, four times sharper | 2.6 | 48 |

For the broad elements in the table the step condition number is about 5 to 28 times the peak value.
The heights-only calculation fixes the bias. The script also varies place, sharpness and bias together with
height. The ordering can reverse. For three elements at four times the sharpness it gives 101 for peaks
and 80 for steps. The count of readings depends on the chosen inputs, fitting method, noise and tolerance.

## The simulations proposed

Four, from the smallest to the one that gives the figure. In each, every network gets the same remedy and the same
number of readings to spend.

1. **One connection.**
   - *Question.* Does the calculation hold when the chip is read with noise and takes only allowed values?
   - *What is done.* One curve made of K elements, once with peaks and once with steps. The settings get the errors of
     the chip (for filters 1% in gain, 0.5% in centre, 1% in sharpness, as in the transfer study). The curve is read with
     a noise of 1 mV, the heights are corrected by small steps against the error that was read, and the result is
     rounded to the gain step of the board, 0.01.
   - *What is counted.* The rounds until the curve is within 1% of the trained one, and the error left after rounding.
   - *What would support the idea.* Fewer readings at the same error after tuning both methods, including a joint fit.
   - Seconds on a laptop; no trained network.

2. **The clock.**
   - *Question.* How much of a drift does one number correct?
   - *What is done.* A trained PhyKAN on the simulated chip of the transfer study. All centres are multiplied by one
     factor (the clock off by 0.1, 0.5 and 2%), on top of each filter's own error. One number is found from a few
     reference tones and applied. Compare the same common and individual fractions of drift in the additive
     network first. Then repeat with device-specific fractions if measurements support them.
   - *What is counted.* The error of the network before, after the one number, and after the full correction; and how
     many elements must still be corrected one by one to reach the same error.
   - *What would support the idea.* The filters need fewer individual adjustments at the same task error
     under the measured drift of each circuit.

3. **Three networks, the same drift.**
   - *Question.* What does it cost to bring each kind of network back?
   - *What is done.* The three kinds of the Fourier study (`fourier/`: 5 inputs, 61 to 65 parameters, the same training
     for all), each on a simulated chip with its own errors and the same drift. Each is corrected in the order of "The
     system": the clock where there is one, then the sums, then the elements. Compare at a common task tolerance.
     Separately report recovery to within 10% of each model's initial error.
   - *What is counted.* The readings used, against the size of the drift.
   - *What would support the idea.* A range of measured drift over which PhyKAN meets the target with fewer readings.
   - For CartPole, repeat with independently trained and qualified controllers of each type. The 347 eligible
     controllers in the transfer study are all PhyKANs.

4. **A chip that keeps drifting (optional).**
   - *What is done.* The errors wander slowly. Each network is corrected at fixed intervals with the same number of
     readings.
   - *What is counted.* The error in time, and the longest interval that keeps it below a limit.
   - *What would show the idea.* The PhyKAN can wait longest between two corrections.

## What must be found first

Every number of the simulated chips needs a published source, as in `hardware_transfer/chip_errors.py`.

1. **The sigmoid circuit.** How far its threshold is off, and how far it moves with temperature and in an hour. Without
   this number point 2 says who has more to correct, not how much.
2. **The filters in time.** How far a filter of the chip moves in an hour (item 7 of the list of the transfer study).
3. **The tones.** Are the frequencies that carry the inputs made from the chip's clock? If they are, a movement of the
   clock cancels and needs no correction at all.
4. **The sharpness.** Its error is assumed to be 1% in the transfer study; no published value was found.
5. **The standard network.** The errors of a weight and of a sigmoid on a comparable chip.

## The files

| File | What it does |
|---|---|
| [MATHS.md](MATHS.md) | Gain and offset correction, with a test for failure |
| [ERROR_LIMIT.md](ERROR_LIMIT.md) | The smallest worst error from varying one input at a time |
| [READINGS.md](READINGS.md) | A worst-case bound when first sums acquire offsets |
| [check_maths.py](check_maths.py) | Arithmetic, architecture counts and a recount of the stored transfer outcomes |
| `overlap_of_corrections.py` | the calculation of the table: no training, no chip. It begins with the line that runs it |

The simulations would use `SimulatedBoard` and `chip_with_errors` of `hardware_transfer/`. None of them is written yet.
