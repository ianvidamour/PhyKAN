# Measurements the memristor work needs

Nothing here is requested of anyone by this page.

**Aim.** To list the measurements that would turn the assumptions of the memristor work into numbers, and to say what each one decides.

**Where it stands.** A list. Nothing has been measured for this work; one public data set of another device is in hand.

## The problem

Every memristor number here is simulated, and each rests on an assumption about one of three things: the device, the unit built around it, or the wire that joins many devices. A measurement is worth making when it can change a conclusion, so each line below names the conclusion it decides and what is assumed in its place today.

The order matters. The device alone decides the law of the current. The unit decides whether the model of the circuit is right. Several devices on a wire decide the design on crossing wires. A later line is worth measuring only when the earlier ones hold.

## One device

| # | Measurement | Decides | Assumed today |
|---|---|---|---|
| 1 | Current against voltage at several programmed states, both polarities, in amperes, up to the largest voltage a unit puts across the device | the device law (one way or both), I₀, α, R_S, how they move with the state, and the units | exp law; ranges of the paper's code; α and R_S rise with the state |
| 2 | The voltages at which the state is written up and down (SET and RESET); how long a state holds at the reading voltage | the allowed input range of a unit | inputs up to 1 V; in the repository's study the device sees up to 1.55 V (hand check of 2 January) |
| 3 | One state programmed many times in one device; the same state in many devices | the writing error and the spread | `design/`: a smooth curve within 1% needs resistances written within about 0.6% |
| 4 | One reading repeated 100 times; again after an hour and after a day; at two temperatures | reading noise and drift: how often a readjustment is needed | none |
| 5 | Number of programmings a device survives | whether training on the chip is possible | not used |

## One unit

| # | Measurement | Decides | Assumed today |
|---|---|---|---|
| 6 | Output against input of one unit as drawn, at several states, with the resistor values used, beside `unit.py` | the circuit equations, the direction of the device, the fixed resistors: the model check in one picture | the equations of the code |
| 7 | The amplifier: the largest output it can give, its error at zero input, its noise, the energy of one read | the energy count and the largest output | 1.4 pJ, a design figure; a published part needs 56 pJ |

## Several devices on crossing wires

| # | Measurement | Decides | Assumed today |
|---|---|---|---|
| 8 | Several cells on one wire into one amplifier: is the current the sum of the single cells? | leak paths and wire resistance | an exact sum |
| 9 | The diode in series: the small current it passes when blocked, and how gradually it opens (its ideality) | where each cell's corner lies, and the number of cells a curve needs | 1 nA; ideality 1 or 2 |
| 10 | Time and energy of one read of a cell | the energy count | 50 ns |

## In hand already

- 53 measured states of one SiOx memristor (public data, `design/data/`): line 1 for one device of another kind, its law fitted up to 0.5 V. One device, no writing statistics.
- A published study of networks trained with such devices: its figures for the energy of a standard memristor network are the yardstick of `design/count.py`.

## For the filter board

The eight questions of `hardware_transfer/README.md`; they concern the four-filter network, not the memristors.
