# Memristor cells on the edges of a network

> Draft of 2 January 2027. The wording is not yet approved.

**Aim.** To find what a network with a curve on every edge costs when memristors draw the curves, against a standard
network built from the same memristors, and to give the design of the cell that draws them.

**Where it stands.** In development, not a result. The count of parts and energy is done. The cell is designed and
simulated with a memristor as it was measured. One thing is missing before anything is claimed for real chips: as
trained here, an edge does not tolerate the variation between devices, and the training that should cure this has not
been run ("What is missing", below).

## The problem

In a PhyKAN and in the additive network every edge carries a curve of one input, and the curves are added at each sum.
Built with filters or sigmoid circuits, every element of every edge is a circuit of its own. On a crossbar of
memristors a wire adds currents at no cost. If the memristors of an edge draw its curve themselves, a sum needs one
amplifier, however many inputs it has.

A standard network on the same crossbar needs an amplifier for every hidden unit, and for a problem of this form it
needs at least as many hidden units as inputs (a proof that is not in this repository yet).

## The design

```
one edge     input x ──► 16 cells, on 8 pairs of wires (plus and minus) held at stepped voltages
one sum      the wires add the currents of all its edges ──► ONE amplifier ──► the sum

measured curves ──► fit_devices.py ──► data/devices.tsv ──► run_cells.py ──► results/ ──► tables.py
of the device        the device's law                        trains the edges               every table
```

- **A cell** is a diode in series with a memristor. Below a corner voltage the diode blocks. Above it the current
  rises, as steeply as the resistance of the memristor allows. The resistance is the one trained number of a cell.
- **An edge** has 16 cells. The stepped voltages of the wires spread the corners of the cells over the range of the
  input, which is sent as a voltage from 0 to 0.5 V. The curve of the edge is the current on its plus wires minus the
  current on its minus wires. One plain resistor adds a straight line.
- **A sum** is read by one amplifier, whose gain is shared by all the edges of the sum.

Why each part is there:

- **The diode.** A device that only bends draws poor curves, however many are added: 16 memristors without a diode
  miss 9% of a smooth curve, and with a diode each they miss 0.02%. The diode also keeps reverse voltage off the
  memristor.
- **High-resistance states.** The device is read most cheaply there. A standard network trained in the usual way
  fails there (published: a median error of 41.6%), because the current of the device bends with the voltage. In the
  cell the bend itself costs no accuracy; its scatter from device to device does (the table of chips, below).
- **The low input range.** Sending the input as 0 to 0.5 V instead of 0 to 1 V cuts the energy of a read about six
  times, at the same accuracy on smooth curves.

## What is measured and what is simulated

- *Measured, by others.* The current of one SiOx memristor against voltage, in 53 states (Barmpatsalos and Mehonic,
  Zenodo 2021, doi 10.5281/zenodo.5728039, CC BY 4.0; the file is in `data/`).
- *Published.* The energy of a weight of a standard network on this device: 5.25 fJ in high-resistance states and
  2.80 pJ in low-resistance states (Joksas et al., Advanced Science 2022, arXiv 2112.06887: equation 11, read pulses of
  50 ns, crossbar only).
- *Fitted here.* The law of that paper, I = c V exp(b √V), to every state: 49 of the 53 are kept. In the 21
  high-resistance states (429 kΩ to 1.905 MΩ) the bend b is 0.74 to 2.78, median 1.96, and it scatters by 0.38 about
  its trend with the resistance. In the 12 low-resistance states (290 Ω to 1,169 Ω) it is 0.19, with a scatter of 0.05.
- *Simulated here.* The cell, the training of the edges, the energy of a read, and the chips with variation.
- *Assumed.* The saturation current of the diode, 1 nA. The energy of an amplifier, 1.4 pJ: a design figure, not a
  measurement.

## The method

An edge is trained to draw curves of the Fourier study (`fourier/`): six curves of each family, smooth, less smooth
and not smooth. Only the resistances of the cells are trained, from six random starts; the best start counts. The
score is the share of the curve's variance that is missed, after a constant and a straight line are taken out.

## Results

**Parts and energy of one answer.** A network with two sums and one output, against a standard network with as many
hidden units as inputs, both with the memristors in high-resistance states. Nothing is trained for this table: it is
a count, multiplied by the energies above.

| Inputs | Cells: memristors, amplifiers, energy | Standard network: memristors, amplifiers, energy | Energy, standard over cells |
|---|---|---|---|
| 16 | 544, 3, 5.5 pJ | 544, 17, 25 pJ | 4.6 |
| 64 | 2,080, 3, 9.2 pJ | 8,320, 65, 113 pJ | 12 |
| 256 | 8,224, 3, 24 pJ | 131,584, 257, 705 pJ | 29 |
| 1,024 | 32,800, 3, 84 pJ | 2,099,200, 1,025, 6.9 nJ | 83 |

In low-resistance states, where the published standard network is trained in the usual way, the standard network
takes 0.78 nJ, 12 nJ, 184 nJ and 2.9 µJ.

The last column depends on what one read of an edge costs:

| Edge of 16 cells | One read | 16 inputs | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| diode and plain resistor, input as 0 to 1 V | 109 fJ | 3.2 | 6.1 | 12 | 30 |
| diode and measured memristor, input as 0 to 1 V | 226 fJ | 2.1 | 3.4 | 5.9 | 15 |
| diode and plain resistor, input as 0 to 0.5 V | 29 fJ | 4.9 | 14 | 37 | 109 |
| **diode and measured memristor, input as 0 to 0.5 V** | **39 fJ** | **4.6** | **12** | **29** | **83** |

**How many cells an edge needs.** Diodes with plain resistors, input as 0 to 1 V. Share of the variance missed, median
of the six curves.

| Cells | Pairs of wires × cells on a wire | Smooth | Less smooth | Not smooth | One read |
|---|---|---|---|---|---|
| 8 | 4 × 1 | 0.43% | 3.5% | 26% | 72 fJ |
| 16 | 8 × 1 | 0.03% | 0.57% | 14% | 109 fJ |
| 32 | 16 × 1 | 0.03% | 0.54% | 9.9% | 194 fJ |
| 32 | 8 × 2 | 0.02% | 0.33% | 14% | 228 fJ |

Sixteen cells are enough for the two smoother families, and more cells do not help. A poor diode (ideality 2) gives
nearly the same: with 16 cells 0.03%, 0.97% and 15%. Curves that are not smooth are drawn poorly by every layout.

**The measured memristor in the cell.** 16 cells; share of the variance missed, and the energy of one read.

| Cell | Input as 0 to 1 V: smooth, less smooth, one read | Input as 0 to 0.5 V: smooth, less smooth, one read |
|---|---|---|
| diode and plain resistor | 0.03%, 0.57%, 109 fJ | 0.03%, 0.96%, 29 fJ |
| diode and measured memristor | 0.03%, 0.82%, 226 fJ | 0.02%, 1.2%, 39 fJ |
| measured memristor, no diode | 8.8%, 9.7%, 952 fJ | 9.4%, 9.7%, 138 fJ |

The memristor's own bend costs nothing on smooth curves and little on less smooth ones. Without the diode the
memristors miss 9 to 10% whatever the range. The largest current of a cell is 1.5 µA at 0.5 V and 5 µA at 1 V.

**Chips whose devices differ from the plan.** Each trained edge of diodes and memristors is put on 200 chips. On a
chip every resistance is written with an error, and every memristor has its own bend: on the trend, or with the
measured scatter of 0.38. The gain of the amplifier, the line and the constant stay as trained. The table gives the
median error of the drawn curve, as a multiple of the curve's own variance: 1 means that the curve is lost.

| Smooth curves | Written exactly | Within 5% | Within 10% | Within 25% |
|---|---|---|---|---|
| input as 0 to 0.5 V, bends on the trend | 0.0002 | 0.87 | 3.5 | 23 |
| input as 0 to 0.5 V, bends as measured | 3.4 | 4.7 | 7.1 | 26 |
| input as 0 to 1 V, bends on the trend | 0.0002 | 0.56 | 2.3 | 15 |
| input as 0 to 1 V, bends as measured | 17 | 18 | 20 | 33 |

With variation, the errors on less smooth curves are about twice as large.

**As trained here, an edge does not tolerate the variation between devices.** With the resistances written within 5%,
more than half of a smooth curve is lost; with the measured scatter of the bend, all of it. The error grows with the
square of the writing error: to keep a smooth curve within 1%, the resistances would have to be written within about
0.6%. The likely reason, reasoned and not tested: the curve is the small difference between the large currents on the
plus and the minus wires, so a small error in every resistance is a large error in the difference.

This does not touch the count of parts and energy, which counts the hardware. It does touch any claim that the design
works on a real chip.

## Limits

- The energy of an amplifier is a design figure. The tables give memristors and amplifiers apart, so that another
  figure can be put in.
- No network of these sizes was trained. That the two networks reach the same error is taken from the proof, and from
  single edges trained on single curves.
- One device was measured, in 53 states. Its states stand in for different devices when the scatter is drawn.
- The device's law is fitted up to 0.5 V. At 1 V it gives the measured current within 15% for 14 of the 21
  high-resistance states, and is off by more than 50% for two. The results at 0.5 V stay inside the fitted range.
- The published energy of a weight is for its paper's own task; the energy of an edge is for inputs spread evenly
  over the range.
- Converters at the inputs and at the output are the same for both networks and are not counted.
- A comparison with filters and with sigmoid circuits is not made here.

## What is missing

1. **Training with the variation in the loop.** The paper that measured the device met the same problem: on
   high-resistance devices a standard network trained in the usual way had a median error of 41.6%, and 9.1% or 7.1%
   (with regularisation) when the behaviour of the devices was taken into account during training (Joksas et al.,
   section 3.2). The same has to be done for the edges, and the table of chips repeated. Not written, not run.
2. **Writing each cell by its current at the working voltage**, not by its resistance at 0.1 V. This would take the
   scatter of the bend out of the error; how much remains is not known.
3. **A network.** Cells against a standard network on the measured device, 16 to 256 inputs, at equal error. Not
   written.
4. **The energy of one amplifier and of one sigmoid circuit from the literature.**

## Running it

`tables.py` prints every table above from the stored results, without training; press Run. `run_cells.py` trains every
edge that is not yet in `results/` (several hours on one processor), and from then on also stores the trained
resistances, which the stored results do not have. `fit_devices.py` fits the device again from the file in `data/`.
`checks/equations.py` checks the cell against the equations of its circuit in seconds; `checks/recovery.py` trains for
about a minute.

