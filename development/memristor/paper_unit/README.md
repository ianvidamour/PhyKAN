# Memristor PhyKANs on smooth, less smooth and not smooth functions

> The parts "Where it stands", "Results" and "Running it" are a draft of 2 January 2027; their wording is not yet approved.

**Where it stands.** Run complete, four tables stored, no figure. The unit here is stricter than the unit of the submitted paper: two fixed resistors and one state, where the paper's code lets training move five settings (`../model/MODEL.md`, point 5). So these are the results of the strict unit. They wait for the circuit's author to say which unit can be built.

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

**Protocol.** That of the Fourier study, unchanged. The kept memristor networks are compared with every network kept there, on the same 60 new functions of each family.

**Assumptions.** R and R_L are fixed at the values of the circuit's example script. The ranges of I₀, α and R_S are those of the submitted paper; that α and R_S increase with the state is our reading of the published device model.

**Results.** One memristor network is kept for all three families: no hidden layer, 61 parameters. The table gives the error of the best kept network of each other kind, divided by the error of the memristor network, after the longest training (10,000 steps); above 1 the memristor network is better. Sixty new functions in each family, each error the median of 25 new networks (`figures/figure_memristor/extracted_data/tests.tsv`).

| Against | Smooth | Less smooth | Not smooth |
|---|---|---|---|
| Standard network, sigmoid | 7.2 | 3.6 | 1.5 |
| Additive network | 0.45 | 1.05 (level, p = 0.32) | 0.91 |
| PhyKAN with filters | 0.085 | 0.44 | 0.73 |

The memristor network beats the standard network in all three families. The additive network is level with it or ahead, and the PhyKAN with filters is ahead everywhere, by 12 times on smooth functions.

**Running it.** `keep.py` and `compare.py` write the four tables again from the stored results, in seconds. `checks/agreement.py` checks the circuit file and the trainer in about a minute. `run_stage1_choose.py` and `run_stage2_measure.py` train; they skip every file that is already in `results/`.
