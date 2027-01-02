# Calibration: the trained curves on devices that differ from the plan

> Draft of 2 January 2027. The wording is not yet approved.

**Aim.** To make a memristor network draw its trained curves on a chip whose devices differ from the plan, with the parts the chip already has and with no more writes than a memristor chip needs anyway.

**Where it stands.** A proposal. One calculation on ideal cells stands behind the table below (`writing_in_order.py`: seconds, nothing trained). Nothing has been simulated with the measured device. What is to be run for that is listed step by step under "What is to be run"; none of it is started.

## The problem

In the cell design (`design/`) a connection draws its curve with 16 cells. A **cell** is a diode in series with a memristor: below one input, its **level**, it adds no current; above it, a current that rises with the input, the more steeply the lower the resistance of its memristor. The levels are spread over the range of the input, with a **pair** of cells at each: one on a plus wire, one on a minus wire. The curve is the current of the plus cells minus the current of the minus cells, times the gain of the amplifier that reads the sum.

A memristor is never written exactly. Its resistance ends a few percent off the plan, its current bends with the voltage by an amount of its own (its **bend**), and both move with temperature and with age.

`design/` put its trained connections on simulated chips, every memristor written by itself and nothing corrected afterwards. The error of the curve, taken as the root of the share of its variance that is missed, was 15 to 28 times the writing error. This factor is called the **amplification** below. With the resistances written within 5%, more than half of a smooth curve is lost. The scatter of the bend does as much harm as a writing error of 10% when the input is sent as 0 to 0.5 V, and of 27% when it is sent as 0 to 1 V. To keep a smooth curve within 1%, every resistance would have to be written within 0.6%; the careful writing of one device that is published reaches about 1% (Alibart et al., 2012).

So the accuracy cannot come from the devices. It has to come from what is corrected after writing, and from the way of writing.

## The system

```
trained curves → plan of the cells → CHIP (writing errors, bends, drift) → readings of the sums → compare with the trained curves → corrections
                                       ↑                                                                                            │
                                       └────────────────────────────────────────────────────────────────────────────────────────────┘
```

Three things can be corrected, from the cheapest to the dearest. The order is that of the filter chip (`development/recalibration/`):

1. **The chip:** one shift of the stepped voltages that set the levels, the same for all cells.
2. **Every sum and every connection:** the gain and the constant of a sum, the straight line of a connection.
3. **Every cell:** the resistance of its memristor, by writing.

The chip needs three things for this: a chosen voltage at every input, a reading of every sum, and the circuit that writes the memristors. A chip whose memristors are written with verification has the first and the last. The second is one converter, reached through a switch at each sum. Nothing is added for a cell.

## The idea

1. **The error of a connection is smooth, so most of it is a wrong constant and a wrong line.** A cell acts on one side only: above its level. If the pair at level ℓ_k has an error c_k in its slope, the curve is wrong by

   e(x) = Σ_k c_k (x − ℓ_k)₊ ,  where (·)₊ is zero below the level.

   Each term is a ramp from its level to the end of the range, so the errors of all the pairs below an input add up there. This is why the amplification is large. It is also why the error has a simple form: a ramp that starts low in the range is nearly a straight line over the whole range. Two numbers for a connection, its constant and its line, then take most of the error out: 96% of it in the calculation. The pair at the lowest level conducts over the whole range and draws nearly a straight line, so the line can be written like any cell.

2. **The cells can be corrected one after the other, if the order is from the lowest level up.** Because a cell adds nothing below its level, the curve read at level ℓ_(k+1) contains only the pairs up to level ℓ_k. With the pairs below already written, that reading has one unknown: the pair at ℓ_k. So each pair is written until the curve, read at the next level, is right. After one pass the error at every reading is the error of one write,

   e(ℓ_(k+1)) = ε_k g_k (ℓ_(k+1) − ℓ_k) ,

   with g_k the conductance of the cell written last and ε_k its relative writing error. Nothing adds up any more. The number of writes is the number of cells, as in any writing with verification. What changes is what is verified, the curve in the circuit in place of the device alone, and the order.

   The same reading takes in the bend and the diode. A cell is verified by the current it gives in the circuit at the working voltage, so its own bend and the corner of its own diode are inside what is read (`design/`, "What is missing", item 2). What the bend still does is an error between two readings. An estimate from the device's law puts it below a thousandth of a cell's largest current; it is reasoned, not simulated.

3. **The weaker cell of a pair is the fine adjustment.** A pair draws the difference of two conductances, and a writing error is in proportion to the conductance written. So the stronger cell is written first, the curve is read, and the weaker cell closes what is left: the error that remains is that of the weaker cell. For this the plan keeps the weaker cell low, but not at the end of the device's range, so that it can move both ways. In the calculation this is 2 to 2.4 times better than closing with the stronger cell.

4. **What all the devices do together costs one number, or nothing.** The curve is a difference of currents times a gain. If all the conductances of a sum change in the same ratio, with temperature or with age, the curve keeps its form and only its size changes: the gain of the sum corrects it, from one reading of one reference cell. If the corners of all the diodes move together, one shift of the stepped voltages corrects the whole chip, as the clock does for all the filters. If the stepped voltages are made from a diode of the same kind on the chip, the chip makes that shift by itself. This is reasoned. It holds as far as the devices move together, which measurement 4 of `model/MEASUREMENTS.md` decides.

5. **The plan can be chosen for the least sensitivity, exactly.** When every cell is written by itself with a relative error σ, the expected error of the curve φ is, to first order,

   E = σ² Σ_j ‖∂φ / ∂ ln R_j‖² ,

   the sum over the cells of how much the curve changes with the resistance R_j of that cell. The model of the cell is differentiable, so this is the gradient that training computes already. Added to the error that training reduces, it makes training choose, among the plans that draw the curve, the one that suffers least. There is room: the plans trained in `design/` amplify 15 to 28 times, and the plan of the calculation, which holds the weaker cell of each pair low, 6 to 10 times. This is the training with the variation in the loop that `design/` lists as missing, without drawing random chips.

Together: point 4 costs one number or nothing, point 1 two numbers for a connection, points 2 and 3 no write more than the usual, point 5 nothing on the chip.

## What the calculation shows

Ideal cells: nothing below the level, a straight ramp above it. Eight levels, conductances between 0.2 and 1, the weaker cell of each pair planned at 0.3. Every written conductance ends within 5% of its aim. Median over 200 chips and 60 curves of each family of the share of the curve's variance that is missed; in brackets the amplification.

| Way of writing and correcting | Smooth | Less smooth | Not smooth |
|---|---|---|---|
| each cell verified alone | 8.8% (5.9) | 24% (9.7) | 91% (19) |
| the same, then the constant and the line set again | 0.34% (1.2) | 0.88% (1.9) | 3.5% (3.8) |
| the same, and the gain (more than the hardware has: a sum has one gain for all its connections) | 0.10% (0.64) | 0.33% (1.2) | 1.9% (2.7) |
| in order, stronger cell last | 0.24% (0.98) | 0.56% (1.5) | 2.2% (3.0) |
| **in order, weaker cell last** | **0.04% (0.41)** | **0.13% (0.73)** | **0.53% (1.5)** |

- **The constant and the line alone** cut the amplification five times. They are the first thing to try, because they need no order and no new way of writing.
- **The order with the weaker cell last** cuts it 13 to 14 times, to the region of 1. A standard memristor network is there by itself, reasoned: its output is a sum of weights times inputs, so an error of 5% in every weight is an error of about 5% in the sum, as long as the terms do not cancel. The cell design would then be level with it in accuracy and keep its lead in parts and energy.
- **How far it holds.** At a writing error of 10% the order still works (0.25% of a smooth curve missed), though one last write in six asks for a conductance beyond the device's range. At 25% nearly half of them do, and the order is no better than the constant and the line (9.4% against 9.4%; 2.7% with the gain).

Not in the calculation: the bend; the gradual opening of a real diode, which lets a cell conduct a little below its level, so that one pass in order is not exact and a second is expected to be needed; the noise of a reading; drift.

## What it costs

| | Parts added | Readings | Writes |
|---|---|---|---|
| The chip and the sums (point 4) | one reference cell for a sum | two for a sum | none |
| Constant and line (point 1) | none: the pair at the lowest level is the line | a few for a connection | one pair for a connection |
| The cells in order (points 2 and 3) | one switch for a sum, to the shared converter | one for a cell and a pass | each cell once in a pass |
| The plan (point 5) | none | none | none |

A connection is read alone by holding the other inputs of its sum below their lowest level, where the diodes block their cells. So no switch is needed for a connection.

## What is taken from the filters

- **The order from the cheapest to the dearest, and one number for what moves together.** The clock of the filter chip is here the shift of the stepped voltages and the gain of a sum.
- **Corrections that stay apart.** A filter draws a peak, and a wrong peak stays near itself, so peaks are corrected in any order. A cell is not a peak: once it conducts it keeps conducting, and its error is carried upwards. But it acts on one side only, and that is enough for an order to exist in which every correction is final. The step of a sigmoid is nearly one-sided too, so the same order belongs to the remedy that the additive network gets in the recalibration study.

## The unit of the paper

The unit of the submitted paper (`model/`) has a shift and a gain of its own, so the two numbers of point 1 are there already. With the exact solution, the settings of a unit on a chip are found from a handful of readings by a fit: check 6 of `model/check_model.py` does this from the printed curves, to 0.1 mV. Not worked out further here.

## What is to be run

Nothing below has been run, and nothing is to be started without a decision. The steps are in order. Each names its program, what it stores, what it is checked against and what its result decides. Every program is one file that is run as it is, with its settings at the top, and stores its results as `.tsv` in `calibration/results/`. The files of `design/` are read and not changed.

| Step | What is run | Program | Time | Stores |
|---|---|---|---|---|
| 0 | The calculation on ideal cells. Done; it can be repeated | `writing_in_order.py` | seconds | nothing: it prints the table above |
| 1 | The four connections of diodes and measured memristors, trained again as in `design/` | `train_connections.py`, to be written | a few hours on one processor | `results/resistances.tsv` |
| 2 | Those connections on chips, written and corrected in five ways | `chips_with_remedies.py`, to be written | minutes | `results/chips.tsv` |
| 3 | The connections trained for the least sensitivity, then step 2 again | a setting in the two programs | a few hours | rows added to both files |
| 4 | A network of cells against a standard memristor network, each with its remedy | not designed yet | not known | not known |

**Step 1. Train the four connections again.**

- *Why.* The chips of step 2 start from the trained resistances, and `design/` did not store them.
- *What is run.* The training of `design/edge.py`, unchanged: the cell of a diode and the measured memristor, 8 levels with one cell on a wire (16 cells), an ideal diode, smooth and less smooth curves, the input sent as 0 to 0.5 V and as 0 to 1 V. These are four cases, each with 6 curves, 6 random starts and 600 steps, seed 0.
- *What is stored.* The resistance of every cell: case, curve, cell, wire, level, ohm.
- *Check before going on.* The shares missed must equal those of `design/results/edges.tsv`, and chips drawn as in `design/` must give `design/results/chips.tsv` again. The training is seeded, so they should agree; if they do not, stop and find out why.

**Step 2. The chips.**

- *What is run.* Each of the 24 trained curves on 200 chips, with the variations of `design/`: resistances written within 0, 5, 10 and 25%, the bends on their trend and with the measured scatter of 0.38. On every chip the connection is written and corrected in five ways:
  1. as in `design/`: each memristor written by its resistance at 0.1 V; gain, line and constant as trained;
  2. the same, then the constant and the line set again from readings at nine inputs: the levels and the end of the range;
  3. in order, one pass. From the lowest level up, the stronger cell of the pair (the lower resistance) is written by itself. The weaker cell is then given the resistance for which the chip's own curve, read at the input of the next level, equals the trained curve there. This is one unknown, found by halving an interval on the chip's response. The value found is written with the writing error. A value beyond the range of the device is written at the end of the range and counted;
  4. the same with two passes: in the second pass only the weaker cells are written again;
  5. way 4, then way 2.

  The chip answers with its own bends and its own diodes, which open gradually. The writer sees only readings.
- *What is stored.* For each case, variation and way: the median share of the curve missed over all 400 inputs and the share nine chips in ten stay below, the readings and the writes used, and the share of writes beyond the range.
- *Checks.* Way 1 gives `design/results/chips.tsv` again. With no writing error and the bends on their trend, every way gives the trained curve.
- *What it decides.* The idea is shown if a smooth curve, sent as 0 to 0.5 V, is within 1% at a writing error of 5% with the measured scatter of the bend. As stored, the error there is 4.7 times the curve's own variance. If way 2 reaches it, the order is not needed. If ways 3 to 5 do not reach it, the stored rows say what is left: the writing error (rows with the bends on their trend) or the bend (rows with no writing error).
- *Left out.* The noise of a reading and drift. No published figure is in hand, so they are settings left at zero until measurement 4 gives them.

**Step 3. The plan trained for the least sensitivity.** Only if step 2 leaves the 1% out of reach, or to see how large a writing error can be borne.

- *What is run.* Step 1 again with the term of point 5 added to the error that training reduces, with σ = 5%, and with the resistances kept below the highest of the device divided by 1.5, so that the weaker cell has room to move. Then step 2 on the new plans.
- *Check.* On exact devices the new plans must still draw the curves: their share missed is stored beside that of step 1.
- *What it decides.* Whether the amplification of way 1 falls from 15 to 28 towards the 6 to 10 of the ideal plan, and what this adds to ways 3 to 5.

**Step 4. A network.** Not designed yet. It is item 3 of "What is missing" in `design/`: cells against a standard memristor network on the measured device, at equal error. With variation, each network gets its own best remedy; for the standard network that is every weight verified and the gain of every unit set again. Only this step can say whether the cell design keeps its lead on real chips.

## What must be found first

From `model/MEASUREMENTS.md`: line 3 (the writing error and the spread), line 4 (noise of a reading, drift, two temperatures: how far the devices move together, and how often the cheap corrections must be repeated), line 9 (how gradually the diode opens).

One measurement is not on that list: how small a step of conductance one write can make, and how far a state moves in the seconds after it is written. It decides the error that is left after writing in order.

## What is published already

- Writing one device with verification, to about 1%: Alibart, Gao, Hoskins and Strukov, Nanotechnology 23, 075201 (2012). This is the way "each cell verified alone".
- Training with the behaviour of the devices in the loop: Joksas et al., Advanced Science 2022 (the source of `design/`); Joshi et al., Nature Communications 11, 2473 (2020), with random errors on the weights during training. Nearest to point 5.
- A few numbers set again on the chip after the weights are written: Joshi et al. (2020), the statistics of every layer against drift; Yao et al., Nature 577, 641 (2020), a part of the weights trained on the chip. Nearest to points 1 and 4.
- Several devices for one weight: Boybat et al., Nature Communications 9, 2514 (2018). Nearest to point 3.

Of the last four, only the abstracts were read (2 January 2027). Whether writing in order has been published for cells that act on one side has not been searched.

## The files

| File | What it does |
|---|---|
| `writing_in_order.py` | the calculation of the table, and the amplification of `design/` from its stored results: no training, seconds. It begins with the line that runs it |
| `train_connections.py` | step 1 of "What is to be run". Not written |
| `chips_with_remedies.py` | steps 2 and 3. Not written |
