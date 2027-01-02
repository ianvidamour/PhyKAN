# Theory: how the number of parameters grows with the number of inputs

> **Under development.** These proofs await review. For recalibration, start with [one sum and two readings](../recalibration/MATHS.md).
> [Section 6](PROOFS.md#6-recalibration-under-development) contains the calculations. The
> [comparison at equal accuracy](../recalibration/READINGS.md) is a separate working proof.

**Aim.** To prove, for tasks with many inputs, when the wiring of the PhyKAN and of the additive network reaches a
given error with fewer parameters than the networks it is compared with, how this saving grows with the number of
inputs, and where it stops. This is the scaling argument of the paper.

**Where it stands.** 21 statements, each with its proof in [PROOFS.md](PROOFS.md). The main ones were derived again,
step by step, for these pages. What was only read, or cannot be checked again, is listed under "What is not
certain". Section 6 treats calibration. The other sections concern representation and size. No
simulation was run for this folder. The references were checked on the web on 2 January 2027.

## The problem

On a chip every parameter is a component that is built, set and kept in place. So for hardware the question is how
the size of a network must grow when its task gets more inputs.

The studies of this repository cannot answer it: they compare networks of about the same size on tasks with few
inputs (five in the Fourier study, with 61 to 65 parameters). Mathematics can answer it, for the tasks where the
answer can be proven. The question of these pages:

> A task has D inputs and must be computed within a given error. How many parameters does each kind of network
> need as D grows?

## The system

**The task.** D inputs x_1, ..., x_D and one output y = F(x_1, ..., x_D).

**The three networks.** They differ only in where their nonlinear functions are: before the inputs are added, or
after.

```
                       before the sum                    after the sum

The wiring             x_1 ──[curve φ_1]──┐
(PhyKAN,               x_2 ──[curve φ_2]──┼──(+)── s ──[nonlinear function ψ]── y
 additive network)     x_D ──[curve φ_D]──┘

Standard network       x_1 ──[weight]─────┐
(H such sums; every    x_2 ──[weight]─────┼──(+)── s_h ──[nonlinear layers]──── y
 sum takes every       x_D ──[weight]─────┘
 input)

Table for each input   x_1 ──[table g_1]──┐
                       x_2 ──[table g_2]──┼──(+)──────────────────────────────── y
                       x_D ──[table g_D]──┘
```

| Network | A nonlinear curve on each input, before the sum | A nonlinear function of the sum | Parameters where the inputs enter |
|---|---|---|---|
| The wiring | yes | yes | 3·K for each input and each sum |
| Standard network with H units in its first layer | no: a weight | yes | H·D weights |
| Table for each input | yes | no: the output is the sum | the stored values of D tables |

- **The wiring:** y = ψ(φ_1(x_1) + ... + φ_D(x_D)); with m sums, y = ψ(s_1, ..., s_m). Each curve φ_i is drawn by K
  elements with three parameters each. In the PhyKAN the element is a band-pass filter, in the additive network a
  sigmoid. The two have the same wiring, and results 1 to 4 below hold for both alike.
- **The standard network:** any number of layers; only its first layer enters the proofs.
- **The table for each input:** one stored curve for each input, the curves added (the additive model of
  statistics). It stands for every method that treats the inputs one at a time, however accurately.

## The idea

Each of the other two networks is the wiring without one of its two nonlinear stages. The standard network has no
nonlinear curve on the single input. The table has no nonlinear function of the sum. So each of them needs more
parameters, or fails, exactly on the tasks that need the stage it lacks, and one measurable property of the task
says by how much.

For a task of the wiring's own form, both properties are in one equation:

    ∂y/∂x_i  =  φ_i′(x_i) · ψ′(s)          s = φ_1(x_1) + ... + φ_D(x_D)

| In the task | The network that computes it exactly | The property that measures the distance from this case |
|---|---|---|
| every slope φ_i′ is constant: the curves are straight lines | a standard network with one first-layer unit | N_i: the variance of φ_i(x_i) that no straight line explains |
| the slope ψ′ is constant | a table for each input | ι: the share of the variance of y that no sum of single-input functions explains |
| neither is constant | only the wiring | both |

## The results

Each result has the same four parts: the claim in its title, why it holds, what is proven, what it means.

### 1. Against a standard network, the saving grows in proportion to the number of inputs

**Why.** The first layer of a standard network forms H weighted sums of the inputs, and every later layer sees
only these H numbers. With H smaller than D, the inputs can change in D − H independent directions without
changing any of the H sums, and along these directions the output of the network cannot change. If the task puts a
different nonlinear curve on each input, the output of the task does change along them. So the network is wrong
there. If the curves were straight lines, the task would be one weighted sum and one unit would carry it: this is
why only the nonlinear parts N_i count.

**What is proven.** In every setting that was worked out, the part of the task that is lost is set by 1 − H/D.

| Setting | Result | Statement |
|---|---|---|
| The task is to be computed exactly | the first layer needs D units | Theorem 4 |
| A sum of curves; Gaussian inputs; mean-square error | the nonlinear parts of at least D − H curves are lost | Theorem 5 |
| Any function of the sum; any bounded inputs; worst-case error | the error is at least half of what the output moves when a share 1 − H/D of the inputs goes to the ends of its range | Theorem 6 |
| The output depends on inputs together (products of pooled sums); Gaussian inputs | the share of the output that is lost is at least 1 − H/D | Theorem 7 |
| Every reading is compared with a reference that moves | the smallest error is known exactly: (1 − (H/D)²)/2 for the squared mean of the comparisons | Theorem 8 |

**What it means.** To keep its error small the standard network needs H close to D, and every first-layer unit
has a weight for every input: about D² weights in the first layer alone. The wiring needs 3·K·D parameters for
one sum, where K is set by the shape of the curves and does not depend on D.

| Inputs D | Standard network, first layer (D²) | The wiring, K = 3 (3·K·D) | Ratio D/(3K) |
|---|---|---|---|
| 9 | 81 | 81 | 1 |
| 32 | 1,024 | 288 | 3.6 |
| 100 | 10,000 | 900 | 11 |
| 1,000 | 1,000,000 | 9,000 | 111 |

More layers do not change this for the standard network: the proofs allow any layers after the first. The PhyKAN
and the additive network have the saving equally, because it comes from the wiring.

### 2. Against a table for each input, the wiring computes a part of the task that no table reaches

**Why.** The output of a table for each input is g_1(x_1) + ... + g_D(x_D). When one input moves, the output
changes by an amount that does not depend on the other inputs. If the task applies a nonlinear function ψ to the
sum, the change does depend on the other inputs, through the sum. The part of the output in which two or more
inputs act together is out of reach of every table, however many values it stores.

**What is proven.** The share of the variance of the output that every table misses is exactly

    ι = 1 − Σ_i Var E[y | x_i] / Var y                                                  (Theorem 9)

| The function of the sum | Share that every table misses | Statement |
|---|---|---|
| a straight line | 0 | Theorem 9 |
| a square, the sum centred on its minimum | 1 − 1/D | Theorem 10 |
| a square, the mean of the sum one standard deviation from the minimum; two | one third; one ninth | Theorem 10 |
| a product of two sums | all of it | Theorem 11 |
| the square of a mean, worst case with no assumption on the inputs | an error of at least 1/8, where the wiring has 0 | Theorem 12 |

**What it means.** Against tables the wiring does not save parameters: it computes what tables cannot compute at
any size. This part of the task is large only when ψ has an extremum (a maximum or a minimum) inside the range
that the sum covers. One standard deviation away from the extremum, two thirds of the advantage are gone.

### 3. A task gives both advantages only if the sum stays near an extremum of ψ

**Why.** With D independent inputs the mean of the sum grows like D and its standard deviation like √D: the sum
moves less and less in proportion to its size. Over a range that is short against the length on which its slope
changes, a smooth function is nearly a straight line. Then result 2 gives nothing, and a table is nearly enough.

**What is proven.** For a smooth ψ and a sum that stays away from its extrema, ι ≈ ½ (Δ/ℓ)², where Δ is the
standard deviation of the sum and ℓ = |ψ′/ψ″| is the length on which the slope of ψ changes by its own size
(Proposition 13, an expansion to second order). When ℓ is of the size of the sum itself, ι falls like 1/D.

**What it means.** More inputs raise the saving over the standard network (result 1) and, for such a ψ, lower the
advantage over tables. An application shows both only if ψ keeps an extremum or a threshold inside the range of
the sum, however many inputs there are. Three ways in which this happens (reasoned from the formula, not proven):

- the contributions carry signs or phases and cancel, so that the sum stays near zero: fields that interfere, a
  balanced bridge;
- ψ is periodic: the sum is a phase or an angle;
- ψ is a threshold or a resonance.

This is the condition to hold an application against: many inputs, a different nonlinear curve on each, and a sum
that is read around an extremum.

### 4. More layers keep the saving and do not enlarge it

**Why.** What the first layer of a standard network has lost, no later layer gets back. In the other direction, a
deep network of the wiring is made of small blocks, and each block can be copied by a small network of another
kind.

**What is proven.** The bounds of result 1 hold for any layers after the first. A network of straight pieces that
is given the same wiring reaches the same error with a number of units proportional to D, at any depth
(Theorem 14).

**What it means.** The saving that grows with D belongs to the wiring, against a first layer in which every unit
takes every input. It does not belong to the filter, and stacking layers does not make it larger.

### 5. Filter or sigmoid: a factor of about two in elements, in either direction

**Why.** The curve of a filter is a peak and the curve of a sigmoid is a step. A peak made of steps needs two of
them, one up and one down.

**What is proven.** For d inputs that each need a peak: d filters, or at least 2d − 1 units whose curves only
rise (Theorem 17). For curves with steps the count goes the other way (reasoned, not proven). The filter of the
first PhyKAN, a high-pass and a low-pass in series, is the filter with centre and sharpness restricted to a
sharpness of at most 1/2 (Theorem 16).

**What it means.** Between the PhyKAN and the additive network the mathematics gives a tie up to a constant
factor, which does not grow with the inputs or with depth. Which of the two is built is decided by the circuit.

## What the paper can say, and what it cannot

| Claim | Supported | By |
|---|---|---|
| For tasks that put a different nonlinear curve on each input, the wiring needs parameters in proportion to D, a standard network in proportion to D², at the same error | yes: Gaussian inputs in mean square, any bounded inputs in the worst case | Theorems 4 to 8 |
| This holds however deep the standard network is | yes | Theorems 4 to 8 |
| A nonlinear function of the sum is needed for products, squares and every task in which inputs act together; no table replaces it | yes, with the exact share | Theorems 9 to 12 |
| The PhyKAN scales better than the additive network | no: the same wiring, a factor of about two in elements | Theorems 14 and 17 |
| The advantage over a standard network whose first layer is thinned by hand, one input for each unit | no: that network is the wiring drawn with other elements | Theorem 14 |
| The wiring trains faster, or tolerates noise better | not addressed by these pages | |

## Where it ends

| Limit | Statement |
|---|---|
| Below about 3·K inputs the count favours the standard network | Theorem 4, the count |
| No advantage over a table where the sum stays away from the extrema of ψ | Proposition 13 |
| Many sensors read through few sums: the ratio of the energies is a constant, it does not grow with the sensors | Proposition 20 |
| Pooled sensing with the usual noise laws: the curve on each input is known and the same for all, so weights suffice | Proposition 21 |

## Every statement, its source and its state

"Derived": every step was derived again for these pages. "Read": the argument was read and found plausible.
"Ours": derived in this project and not found in the literature after a limited search; no priority is claimed.
References [R..] are at the end of [PROOFS.md](PROOFS.md).

| No. | What it says | Source | State |
|---|---|---|---|
| Lemma 0.1 | A standard network sees its inputs only through the sums of its first layer | known [R1] | derived |
| Lemma 0.2 | Two settings that look the same: the error is at least half the difference that the task requires | known [R2] | derived |
| Proposition 1 | The effect of an input is a factor of that input alone times a factor of the sum; a test for the equations of a task | elementary; the converse is classical [R12, R13] | derived (one direction) |
| Remark 2 | With 2D + 1 sums the wiring computes every continuous function; a task is suitable when it needs few | known [R14, R15, R16] | cited; [R15] as quoted in [R16] |
| Proposition 3 | A product of two sums needs two sums | elementary | derived |
| Theorem 4 | Exact computation needs D first-layer units | ours | derived |
| Theorem 5 | Sum of curves, Gaussian inputs: the nonlinear parts of D − H curves are lost | ours; tools [R3] | derived; one correction to the earlier note |
| Theorem 6 | The same in the worst case, with any function of the sum | a special case of [R1, R4] | derived |
| Theorem 7 | Inputs that act together: the share lost is at least 1 − H/D | ours; tools [R3, R11] | derived |
| Theorem 8 | Readings compared with moving references: the exact smallest error | technique of [R4, R5]; related [R6, R7]; the joint statement was not found | derived; table calculated |
| Theorem 9 | A table for each input misses exactly the share ι | known [R9, R10] | derived |
| Theorem 10 | The square of a sum: ι in closed form | ours, a calculation on [R9] | derived |
| Theorem 11 | A product of two sums: a table explains nothing | elementary | derived |
| Theorem 12 | The square of a mean: every table is wrong by at least 1/8 | known [R8] | derived |
| Proposition 13 | Far from the extrema of ψ a table is nearly enough: ι ≈ ½(Δ/ℓ)² | ours | an expansion; its numerical check cannot be repeated |
| Theorem 14 | Given the same wiring, straight pieces need units in proportion to D, at any depth | known kind [R17] | derived |
| Proposition 15 | Each layer that goes up and down doubles the turns and halves the tolerance | known [R18] | derived |
| Theorem 16 | The first PhyKAN filter is the filter with centre and sharpness, with sharpness at most 1/2 | elementary | derived; calculated |
| Theorem 17 | A peak costs one filter, or two units that only rise | ours | derived for units that only rise |
| Proposition 18 | At fixed depth of at least two hidden layers and equal budgets, the ratio of dense to nonlinear-edge sum counts tends to √(3K) as width grows | architectural count | draft |
| Proposition 19 | Correcting one sum leaves relative mean squared error V/A² for the inverse fit and V/(A² + V) for the best affine fit, for A ≠ 0 | least squares | draft |
| Proposition 20 | Many sensors, few sums: a constant energy ratio | ours, arithmetic | derived |
| Proposition 21 | Usual noise laws: the curve on each input is known | textbook; converse [R19] | derived; the converse cited from memory |

## What is not certain

| Point | What has to be done before it is used |
|---|---|
| Theorems 5 and 7 are proven for independent Gaussian inputs only | state the assumption wherever they are used; other distributions are open |
| Theorems 5, 7, 8: not found in the literature, after a limited search | a proper search before any claim of priority |
| Proposition 13 is an expansion; the script of its numerical check was not kept | repeat the check |
| The three ways in which a sum stays near an extremum (result 3) | reasoned; each needs its own example |
| Theorem 17 for a unit with one minimum (SiLU): read, not derived again | derive it, or leave SiLU out of the statement |
| "Curves with steps favour the sigmoid" | reasoned; state it as reasoning |
| References carried in the same sums as the readings: the two lower bounds (2r + 1 sums for exactness; error of order √η with r + 1 sums) | read, not certified; only the construction and its error were derived |
| Proposition 1, the converse [R12, R13], and Proposition 21, the converse [R19]: the papers exist as listed, their text could not be opened | read the theorems, and find who proved the converse of Proposition 1, before citing them in a paper |
| The number of the theorem in [R11], and the numbering of [R1] and [R4] in their journal versions | confirmed only from the arXiv versions or from later papers; check against the printed texts |
| A paper accepted at a 2027 conference asks the nearest question, which part of the scaling comes from the structure (under related work in PROOFS.md) | read it and place our statements against it before the paper claims this ground |

## What is left out

| Left out | Why | Where it is |
|---|---|---|
| The mathematics of filters that act in time | a different approach, kept apart from this one | `~/Code/PhyKAN_experiments/time_filters/` |
| The memristor identity | provisional; exact only for a device that conducts one way | `development/memristor/` |
| How often a real chip needs recalibration and what it costs | depends on measured drift, noise, available controls and task tolerance | [proposal and working maths](../recalibration/) |
| Networks written out with explicit filter settings (the 7 to 8.5% quoted in Theorem 7 comes from one) | calculated examples that such settings exist, not trained networks | `~/Code/PhyKAN_notes/MatchedComparisons/` |

## The files

| File | Content |
|---|---|
| [README.md](README.md) | this page: the problem, the three networks, the idea, the five results and what they mean, every statement with its source and state |
| [PROOFS.md](PROOFS.md) | the proofs, step by step, each statement in the same order: in words, statement, proof, what it gives, what it does not cover, where it comes from; then the references |
