# The memristor unit: its model, and the check of it

**Aim.** To have one model of the memristor unit that is known to be right, before any network or any count is built on it.

**Where it stands.** The equations in the code are right. The transfer equation printed in the submitted Methods is wrong, and no result depends on it. The exact solution of the equations takes the place of the paper's trained copy of the circuit. Three things remain that only the circuit's author can settle. One program prints every number of this page: `check_model.py` (a minute, no training).

## The problem

In a memristor PhyKAN the curve on a connection is made by an electronic circuit, the unit. A voltage goes in, a voltage comes out, and the shape of that curve is what training adjusts. Every memristor number in this work is computed from the equations of that one circuit. If they are wrong, everything built on them is wrong.

There are three descriptions of the unit and they do not agree: the text of the submitted Methods, the paper's published code, and the study in this repository (`paper_unit/`). This page sets them side by side, says which one our check supports, and lists what is still open.

## The unit

```
 input v ──┬── amplifier that reverses the sign ── memristor ──┬── output V
           │                                                   │
           └───────────────────── R ───────────────────────────┤
                                                               RL
                                                               │
                                                             ground
```

A memristor is a resistor that remembers. The current it passes at a given voltage depends on a state that is written into it beforehand and then stays. The one used here passes almost no current at a low voltage, and a rapidly growing current above a threshold.

The input reaches the output by two paths. One is direct, through the resistor R. The other goes through an amplifier that reverses the sign of the input, and then through the memristor. At a low input the memristor passes no current, so the output is a fixed share of the input: a straight line. The voltage across the memristor is the output minus the reversed input, V + v, and it grows with the input. Above the threshold the memristor draws current away from the output, and the curve turns down. So the curve is a straight rise with one rounded corner, a peak, and the memristor decides where the corner is.

Two equations say this, with V the output, v the input and I the current through the memristor.

- The currents that meet at the output must balance (Kirchhoff's law): V = R_L((v − V)/R − I). R_L is the resistor between the output and ground.
- The memristor: I = I₀ exp(α(V + v − R_S I)). I₀ is the small current it passes with no voltage across it, α says how fast the current grows with the voltage, and R_S is a resistance inside the device that limits the current once it is large.

R_L, R, R_S, α and I₀ are the five settings of a unit. They decide how steep the rise is, where the corner is and how sharp it is.

**The exact solution.** V = ρv − (ρR/k) ω(z), with ρ = R_L/(R + R_L), k = α(ρR + R_S) and z = ln(kI₀) + α(1 + ρ)v. Here ω(z) is the number w that solves w + ln w = z: almost zero for a very negative z, close to z for a large one. The first term is the straight rise and the second is the corner (`unit.py`).

## The three descriptions

| | Text of the submitted Methods | The paper's published code | This repository's study (`paper_unit/`) |
|---|---|---|---|
| Balance of currents | V = R_L((v − V)/R **+** I) | V = R_L((v − V)/R − I) | as the paper's code |
| Voltage across the memristor | v **−** V | V + v | as the paper's code |
| The memristor conducts | in both directions (a sinh in place of the exp) | in one direction | in one direction |
| What training adjusts in a unit | "five control parameters, an input bias and an output gain" | the five settings, each freely and separately; a shift of the input; a gain on the output: 7 numbers | R and R_L fixed; one state that moves I₀, α and R_S together; shift and gain: 3 numbers |
| The state of the memristor | one state sets I₀, with "similar dependencies" for α and R_S; an equation for how it changes in time | none | one state, which does not change in time |
| Ranges of the settings | not given | R_L 1 to 100, R 1 to 10, R_S 0.01 to 1, α 10 to 50 per volt, I₀ 10⁻⁷ to 10⁻⁵ | R = 3.75 and R_L = 1000, from an example in the paper's code; the rest as the paper's code |
| A second resistance inside the device | present | absent | absent |
| Input voltage of a unit | not given | the output of a sigmoid plus the trained shift, with no limit | −1 to 1.7 V |
| How the curve is computed | a numerical solver, then a trained copy of the circuit | the same: 4 million solutions, then a network trained to imitate them | the exact solution |

## What the check shows

1. **The code's equations are the right ones; the printed equation is wrong.** Three things that do not depend on each other say so.
   - The drawing. Balancing the currents at the output of the drawn circuit gives the code's equations.
   - The shape. With the printed equation the curve never turns down (0 of 2,000 random units), so it could not make a peak. With the code's equations it turns in 1,999 of 2,000.
   - The paper's own curves. Read off the five panels of the supplement, they are matched by the code's equations within 0.07 to 0.17 mV; one pixel of the images is 0.15 mV. The printed equation misses them by 9 to 30 mV.

   The paper's code describes three circuits, and the printed equation joins the current balance of one to the memristor equation of another. **The text is to be corrected. No result changes.**

2. **The exact solution is the solution.** Put back into the two equations it leaves a rest of 3 × 10⁻¹⁴. It agrees with a library's ω function and with a general root finder to 10⁻¹⁵ V, and with the numerical solver of the paper's code to 2 × 10⁻⁷ V. Its gradient, with respect to the input and to every setting, agrees with small differences to 2 × 10⁻⁹.

3. **The paper's trained copy is right inside the inputs it has seen, and only there.** Between 0 and 1 V it follows the exact solution within 0.83 mV on average; it is off by more than 5 mV at 0.13% of the points, at most by 53 mV. So the networks of the submitted paper computed with the right curve. Below 0 V it is off by 49 mV on average and above 1 V by 12.5 mV, because a copy knows nothing of the circuit where it has seen no data. In the paper's networks the input of a unit has no limit. **Open: whether it left 0 to 1 V in the trained networks, which are not stored here.**

4. **One direction or both: the same curve for positive inputs, a different one for negative inputs.** A memristor that conducts both ways passes half the current of one that conducts one way, for the same I₀. Once I₀ is halved the two curves agree within 0.03 mV; with the same I₀ they differ by up to 52 mV, which is a shift of the corner and nothing else. For negative inputs they differ in kind: conducting both ways gives a second corner, the mirror image of the first; conducting one way gives a straight line. In both codes the input of a unit can be negative. **Open: which device is meant.** The symbol of the memristor in the drawing includes a diode. A diode conducts one way, and then the code and every stored result stand as they are.

5. **The study in this repository uses a stricter unit than the paper.** The paper's code lets training move five settings in every unit. In a circuit, R and R_L are resistors and the memristor has one state to write. The repository's study takes that strictly: two fixed resistors and one state. Its circuit file agrees with `unit.py` to 10⁻¹⁵ V, so it computes what it says. But it fixes R_L at 1000, outside the range of 1 to 100 of the paper's own data: its curves rise at 0.996 V per volt, and the curves printed in the supplement at 0.2 to 0.96. **Open: which settings a real unit can change, and the values of the fixed ones.** Until then its results are those of the strict unit, not of the paper's.

## To confirm by the circuit's author

1. The two equations above, with an amplifier that only reverses the sign (gain 1) and a reference voltage of zero. The paper's code sets a reference of 0.5 V and does not use it for this circuit.
2. The memristor: one direction, with a diode in series, or both? Which end faces the amplifier?
3. Which of R_L, R, R_S, α and I₀ can be set in a finished unit: the state of the memristor alone, or resistors that can be programmed as well?
4. How α and R_S move with the state, and whether I₀ moves on a straight or a logarithmic scale.
5. The values of R and R_L meant for the unit: 3.75 and 1000 in the example, 1 to 10 and 1 to 100 in the data of the copy.
6. The units of the resistances and of I₀. With ohms and amperes the current at the corner would be several to tens of milliamperes.
7. The second resistance inside the device that the text has: part of R_S, or left out?
8. The largest voltage across the memristor that does not change its state. It sets the allowed range of the input.

## To correct in the manuscript, once confirmed

- The transfer equation of the Methods (two signs).
- "Requires an iterative least-squares step": an exact solution exists.
- What was simulated: a memristor that conducts one way, five free settings, no state that changes in time.
- The ranges, the units, and the input range of a unit against the range of the trained copy.

## Running it

`check_model.py` prints the eight checks behind this page; press Run. `read_printed_curves.py` reads the supplement's curves off the image files of the manuscript again, into `printed_curves.tsv`. `read_trained_copy.py` stores the paper's trained copy as plain numbers, in `trained_copy.npz`; both tables are already here.
