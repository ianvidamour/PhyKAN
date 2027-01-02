# Memristor PhyKANs on smooth, less smooth and not smooth functions

**Question.** Does the advantage of the PhyKAN on smooth functions remain when each filter is replaced by a memristor circuit?

**The curve.** The circuit has an input voltage v, an output voltage V and a current I through the memristor:

- resistors: V = R_L((v − V)/R − I)
- memristor: I = I₀ exp(α(V + v − R_S I))

**Its exact solution.**

1. The first equation gives V = ρ(v − RI), with ρ = R_L/(R + R_L).
2. Putting this into the second leaves only I: ln I = ln I₀ + α(1 + ρ)v − kI, with k = α(ρR + R_S).
3. With w = kI, this becomes w + ln w = z, where z = ln(kI₀) + α(1 + ρ)v.
4. The solution is the Wright omega function, w = ω(z). So **V = ρv − (ρR/k) ω(z)**: a straight line that turns a rounded corner.

**Trained numbers.** Three per curve, as for a filter: the gain, a shift of the input, and the state of the memristor. The state, from 0 to 1, sets I₀, α and R_S together.

**Networks.** The three PhyKANs of the Fourier study (0, 1 and 2 hidden layers, 61 parameters), with memristor curves.

**Two versions.** In the first, as submitted, the trained shift can make the input voltage of a circuit negative (from −1 to 1.7 V). The circuit was designed for positive voltages. In the second version, the shift can only be added, so the voltage is always between 0 and 1.7 V. The bend of a curve can then only lie towards the low end of the input. To place bends at the high end as well, every second curve receives 1 − x instead of x; in hardware, this is one inverting stage per input. Both versions have 61 parameters and follow the same protocol. The second is run with `run_positive.py`, after the first.

**Protocol.** That of the Fourier study, unchanged. The kept memristor networks are compared with every network kept there, on the same 60 new functions of each family.

**Assumptions.** R and R_L are fixed at the values of the circuit's example script. The ranges of I₀, α and R_S are those of the submitted paper; that α and R_S increase with the state is our reading of the published device model.
