# The proofs

**Aim.** Every statement of [README.md](README.md) with its proof written out, each step naming what it uses, so
that a reader can check it.

**How each statement is laid out.** The same order for all:

1. *In words:* what it says.
2. *Statement:* the precise claim with its assumptions.
3. *Proof:* numbered steps.
4. *What it gives:* the consequence for the comparison of networks, with numbers.
5. *What it does not cover.*
6. *Where it comes from* (ours, or known, with the reference) and *how it was checked.*

**The system.** A task has D inputs x = (x_1, ..., x_D) and one output. Three networks are compared; the diagram
is in README.md.

    the wiring              y = ψ(s_1, ..., s_m),  s_j = Σ_i φ_ij(x_i)
                            a nonlinear curve on each input, then a nonlinear function of the sums
    a standard network      g(x) = G(Wx + b),  W with H rows, G arbitrary
                            weighted sums first; all the layers after the first are inside G
    a table for each input  g(x) = g_1(x_1) + ... + g_D(x_D)
                            a curve on each input, nothing after the sum

The PhyKAN (filters draw the curves) and the additive network (sigmoids draw them) are the two networks with the
wiring here.

**Notation, the same everywhere.**

    D          number of inputs
    φ_i        the curve on input i (a function of one variable)
    s          a sum of curves, s = φ_1(x_1) + ... + φ_D(x_D); m is the number of such sums
    ψ          the function applied after the sums
    H          number of units in the first layer of a standard network; more generally, the number of quantities
               that a network keeps of its inputs
    K          number of elements (filters, sigmoids) that draw one curve; each has three parameters
    ‖f‖        the largest absolute value of f on the stated ranges (worst-case error)
    E, Var     mean and variance under the stated distribution of the inputs

**The sections.**

| Section | Question | Statements |
|---|---|---|
| 0 | the two tools of every lower bound | Lemmas 0.1 and 0.2 |
| 1 | which tasks the wiring computes, and how to see it in the equations of a task | Propositions 1 and 3, Remark 2 |
| 2 | what a standard network loses for lack of a nonlinear curve on each input | Theorems 4 to 8 |
| 3 | what a table for each input loses for lack of a nonlinear function of the sum | Theorems 9 to 12, Proposition 13 |
| 4 | what more layers change | Theorem 14, Proposition 15 |
| 5 | filter or sigmoid | Theorems 16 and 17 |
| 6 | recalibration, under development | Propositions 18 and 19 |
| 7 | where the advantage ends | Propositions 20 and 21 |
| 8 | statements in the notes that are not on the main line | |

**Marks.** *Checked by derivation:* every step was derived again for this page. *Checked by calculation:* a
program confirmed the formula on examples, and is named. *Read:* the argument was read and found plausible, not
derived again.

---

## 0. Two tools used in every lower bound

Every lower bound of sections 2 and 3 is made in the same way. Find two settings of the inputs that a network cannot
tell apart: Lemma 0.1 gives them for a standard network. Then measure how far apart the task puts them: Lemma 0.2
turns that distance into an error.

### Lemma 0.1 (a standard network sees its inputs only through the sums of its first layer)

**In words.** A standard network cannot tell apart two settings of the inputs that give its first layer the same
sums. With fewer first-layer units than inputs there are always such settings.

**Statement.** Let g(x) = G(Wx + b) with W an H × D matrix. If W x = W x′, then g(x) = g(x′). In particular g is
constant along every direction v with W v = 0, and such directions fill a space of dimension at least D − H.

**Proof.** g depends on x only through Wx + b. The null space of W has dimension D − rank W ≥ D − H
(rank–nullity theorem). ∎

*Where it comes from.* Elementary. For neural networks: Beise, Dias Da Cruz and Schröder (2021) [R1], Remark 2 of
the arXiv version: a first layer with fewer units than inputs has a weight matrix with a non-trivial kernel, so a
function that is not constant on any subspace cannot be approximated to arbitrary accuracy.

### Lemma 0.2 (two settings that look the same: the error is at least half the difference that the task requires)

**In words.** If a network gives the same answer at two settings of the inputs where the outputs of the task differ,
it is wrong at one of them by at least half the difference.

**Statement.** Let F be the target and let a predictor P give the same output at two inputs a and a′. Then

    max( |F(a) − P(a)|, |F(a′) − P(a′)| )  ≥  |F(a) − F(a′)| / 2.

Conversely, if a predictor is told only a summary E(x), the smallest worst-case error it can have is exactly half
the largest gap of F between two inputs with the same summary, and it is reached by answering the midpoint of the
possible values.

**Proof.** 1. P(a) = P(a′) =: p. By the triangle inequality |F(a) − F(a′)| ≤ |F(a) − p| + |p − F(a′)|, so one of
the two terms is at least half the left side.
2. For the converse, fix a value e of the summary and let lo(e), hi(e) be the smallest and largest value of F on
the inputs with E(x) = e (infimum and supremum if they are not attained). Answering (lo + hi)/2 has error at most
(hi − lo)/2 on these inputs, and by step 1 no answer does better. ∎

*Where it comes from.* Classical: it is the "radius of information" of information-based complexity, Packel and
Traub (1987) [R2].

---

## 1. The form of the wiring, and how to recognise it in the equations of a task

The wiring computes tasks of the form y = ψ(s_1, ..., s_m), each s_j a sum of one nonlinear curve for each input.
This section gives the equation that characterises the form (Proposition 1), says how general the form is (Remark
2), and shows that products are inside it (Proposition 3). The two other networks are special cases of the same
equation: in a standard network the curves φ_i are straight lines (weights); in a table for each input the function
ψ is a straight line.

### Proposition 1 (the effect of an input on the output is a factor of that input alone times a factor of the sum)

**In words.** In the wiring, how strongly an input acts on the output is the slope of its own curve times the slope
of the function of the sum. This gives two tests that are applied to the equations of a task before any network is
trained.

**Statement.** Let F(x) = ψ(s_1, ..., s_m) with s_j = Σ_i φ_ij(x_i), all functions twice differentiable. Then

    ∂F/∂x_i = Σ_j φ_ij′(x_i) · ∂ψ/∂s_j ,
    ∂²F/∂x_i∂x_k = Σ_{j,l} ∂²ψ/∂s_j∂s_l · φ_ij′(x_i) φ_kl′(x_k)   for i ≠ k.

For one sum: ∂F/∂x_i = φ_i′(x_i) · ψ′(s), a factor that depends only on input i times a factor that is the same for
all inputs. Consequently:

    (a)  (∂F/∂x_i) / (∂F/∂x_k) = φ_i′(x_i) / φ_k′(x_k) depends on the two inputs i and k only, and on no third;
    (b)  the matrix of second derivatives is a diagonal matrix plus a matrix of rank at most m.

**Proof.** The chain rule. For (b): off the diagonal the matrix is Jᵀ (∇²ψ) J with J the m × D matrix φ_ij′(x_i),
and a product with an m-rowed factor has rank at most m. ∎

**What it gives.** (a) and (b) are tests on the equations of a task, before any fitting: they say whether the task
has the form of the wiring, and with how many sums.

*Where it comes from.* Necessity, as stated, is elementary. That condition (a) is also sufficient for the form with
one sum belongs to the theory of separable functions, which begins with Leontief (1947) [R12]; the additive form
for three or more factors is Debreu (1960) [R13]. **Neither paper could be read for this page, and who proved the
converse was not confirmed** (a secondary source names Goldman and Uzawa, 1964). To be read before it is cited.
*Checked by derivation* (necessity only).

### Remark 2 (with 2D + 1 sums the wiring computes every continuous function; a task is suitable when it needs few)

Every continuous function of D variables on a cube can be written with 2D + 1 sums,
F(x) = Σ_{j=0}^{2D} ψ_j(Σ_i φ_ij(x_i)): Kolmogorov (1957) [R14]. So the wiring with enough sums loses nothing. The
inner curves of that theorem are not smooth, and a few elements cannot draw them. The useful condition on a task
is therefore: few sums, and curves that a few elements draw. A function with one sum, ψ(Σ_i φ_i(x_i)), is called a
nomographic function. Goldenbaum, Boche and Stańczak (2015) [R16] define it so for sensors whose signals add in a
shared channel, and cite Buck for two facts: without continuity every function has this form (1979) [R15], and
with continuous curves such functions are rare, nowhere dense among the continuous functions (1982) [R15]. Buck's
papers were not read for this page; the two facts are given as [R16] cites them.

### Proposition 3 (a product of two sums is inside the wiring, with two sums)

**In words.** A product of two pooled quantities is computed by the wiring at the price of one more sum.

**Statement.** s_1 · s_2 = ((s_1 + s_2)² − (s_1 − s_2)²) / 4: the wiring with the two sums s_1 + s_2 and s_1 − s_2
and a square after each. One sum does not suffice where the matrix of the mixed second derivatives has rank two.

**Proof.** The identity is algebra. The second part is Proposition 1 (b). ∎

*Where it comes from.* Elementary.

---

## 2. Against a standard network: the nonlinear curve on each input

A standard network forms weighted sums of its inputs before any nonlinear function acts. Settings of the inputs that
give its first layer the same sums are the same setting for all its later layers (Lemma 0.1). If the task puts a
different nonlinear curve on each input, such settings need different outputs. The five statements count this loss
in five settings: exact computation (Theorem 4), mean-square error for a sum of curves (Theorem 5), worst-case error
with any function of the sum (Theorem 6), mean-square error when inputs act together (Theorem 7), and the exact
smallest error when every reading is compared with a reference that moves (Theorem 8). In all five the loss is set
by H/D, the ratio of first-layer units to inputs. So a standard network needs about as many first-layer units as
inputs, and the saving of the wiring grows in proportion to the number of inputs.

### Theorem 4 (to compute the task exactly, a standard network needs as many first-layer units as inputs)

**In words.** If every input has its own nonlinear curve, no standard network with fewer first-layer units than
inputs computes the task exactly, whatever its later layers.

**Statement.** Let F(x) = ψ(φ_1(x_1) + ... + φ_D(x_D)) on a product of open intervals, all functions continuously
differentiable, ψ′ ≠ 0 on an open set of values that the sum takes, and no φ_i a straight line on any interval. If
a standard network g(x) = G(Wx + b) equals F everywhere, then W has rank D: the first layer has at least D units.

**Proof.**
1. Let v be any direction with W v = 0. By Lemma 0.1, F(x + t v) = F(x) for all small t, so the derivative of F
   along v is zero at every x: Σ_i v_i φ_i′(x_i) ψ′(s(x)) = 0.
2. On the open set of x where ψ′(s(x)) ≠ 0 this gives Σ_i v_i φ_i′(x_i) = 0. The set contains a product of small
   intervals.
3. On such a product, change x_i alone: every other term stays fixed, so v_i φ_i′(x_i) is constant on an interval.
   φ_i is not a straight line there, so φ_i′ is not constant, hence v_i = 0.
4. This holds for every i, so v = 0. The only direction that W removes is zero, so rank W = D. ∎

**What it gives.** The count of parameters. A first layer of D units that each see D inputs has D² weights. The wiring has K
elements for each input and sum, with three parameters each: 3·K·D·m parameters. For one sum the two counts meet
at D = 3K inputs (nine for K = 3); at 100 inputs they are 10,000 against 900. This counts the least that a full
first layer needs; a first layer thinned by hand, one input for each unit, is the wiring itself.

*Where it comes from.* Ours (31 December 2026); the argument is elementary.
*Checked by derivation.* The proof given here does not need G to be differentiable, which the earlier note assumed.

### Theorem 5 (a sum of curves, Gaussian inputs: the nonlinear parts of at least D − H curves are lost)

**In words.** The same with an error. When the task is a sum of one nonlinear curve for each input, a first layer of
H units loses at least the nonlinear parts of D − H of the curves. The straight-line parts cost nothing, because one
unit carries them all.

**Statement.** Let x_1, ..., x_D be independent standard Gaussian variables and f(x) = φ_1(x_1) + ... + φ_D(x_D),
each φ_i with finite variance. Split the variance of each curve into the part explained by the best straight line,
L_i, and the rest, N_i (its non-linear part). Let g(x) = G(Wx + b) be any standard network with H < D units in its
first layer. Then

    E[(f − g)²]  ≥  the sum of the D − H smallest N_i.

If all curves are equally non-linear, N_i = N, the network misses at least the share 1 − H/D of the non-linear
variance D·N.

**Proof.**
1. *Reduction to a projection.* Let P be the orthogonal projection onto the space spanned by the rows of W. Its
   rank is r ≤ H, and W = W P, so g is a function of Px. Among all functions of Px the one closest to f in mean
   square is the conditional mean E[f | Px] (the defining property of conditional expectation), and by Pythagoras

       E[(f − g)²]  ≥  E[(f − E[f | Px])²]  =  Var f − Var E[f | Px].

2. *Hermite expansion.* Let h_0, h_1, h_2, ... be the Hermite polynomials normalised to be orthonormal under the
   standard Gaussian (h_0 = 1, h_1(t) = t). Write φ_i = Σ_p a_pi h_p. Then Var φ_i = Σ_{p≥1} a_pi², the best
   straight line explains L_i = a_1i², and N_i = Σ_{p≥2} a_pi². The inputs are independent, so
   Var f = Σ_i (L_i + N_i).
3. *Splitting one input.* Let e_i be the i-th unit vector. Then x_i = (P e_i)·x + ((I − P) e_i)·x. The two terms
   are independent Gaussians, because Px and (I − P)x are uncorrelated and jointly Gaussian. The first has variance
   e_i·P e_i = P_ii, the second 1 − P_ii. So, when 0 < P_ii < 1,

       x_i = √P_ii · ξ_i + √(1 − P_ii) · ζ_i,

   with ξ_i a standard Gaussian that is a function of Px, and ζ_i a standard Gaussian independent of Px. (For
   P_ii = 0 or 1 one of the two terms is absent and the formulas below hold with that term dropped.)
4. *Two classical identities.* For independent standard Gaussians ξ, ζ and α² + β² = 1:

       (a)  E[ h_p(α ξ + β ζ) | ξ ] = α^p h_p(ξ)          (h_p is an eigenfunction of the Ornstein–Uhlenbeck operator)
       (b)  E[ h_p(ξ) h_q(ξ′) ] = ρ^p if p = q, and 0 otherwise,   for standard Gaussians ξ, ξ′ with correlation ρ.

   (b) is Proposition 11.31 of O'Donnell (2014) [R3]. (a) follows from (b): by (b) the function
   ξ ↦ E[h_p(α ξ + β ζ) | ξ] has the coefficient α^p on h_p and zero on every other h_q, and the h_q are a complete
   basis (Proposition 11.30 there); it is stated for whole expansions as Proposition 11.37.
5. *The conditional mean.* By step 3 and identity (a), E[h_p(x_i) | Px] = P_ii^{p/2} h_p(ξ_i). Hence
   E[f | Px] = Σ_i Σ_p a_pi P_ii^{p/2} h_p(ξ_i). The correlation of ξ_i and ξ_j is
   (P e_i)·(P e_j) / √(P_ii P_jj) = P_ij / √(P_ii P_jj), because P P = P. Identity (b) then gives

       Var E[f | Px]  =  Σ_{p≥1} Σ_{i,j} a_pi a_pj (P_ij)^p.

6. *The straight-line part, p = 1.* Σ_{i,j} a_1i a_1j P_ij = a_1·P a_1 ≤ |a_1|² = Σ_i L_i, because a projection
   does not lengthen a vector.
7. *The non-linear part, p ≥ 2.* |P_ij| ≤ √(P_ii P_jj) ≤ 1 (Cauchy–Schwarz), so |P_ij|^p ≤ P_ij². Also
   |a_pi a_pj| ≤ (a_pi² + a_pj²)/2. Therefore

       Σ_{i,j} a_pi a_pj (P_ij)^p  ≤  Σ_i a_pi² Σ_j P_ij²  =  Σ_i a_pi² P_ii,

   the last step because Σ_j P_ij² = (P P)_ii = P_ii. Summing over p ≥ 2: the non-linear part is at most
   Σ_i N_i P_ii.
8. *Counting.* 0 ≤ P_ii ≤ 1 and Σ_i P_ii = trace P = r ≤ H. A sum Σ_i N_i p_i with 0 ≤ p_i ≤ 1 and Σ p_i ≤ H is
   largest when the whole weight sits on the H largest N_i. So Σ_i N_i P_ii ≤ the sum of the H largest N_i.
9. Steps 1, 2, 6, 7, 8 together: E[(f − g)²] ≥ Σ_i (L_i + N_i) − Σ_i L_i − (sum of the H largest N_i), which is the
   statement. ∎

**What it gives.** A network that may lose at most a share ε of the nonlinear part of equally nonlinear curves needs
H ≥ (1 − ε) D first-layer units: 99 units for 100 inputs at ε = 1%. How close the bound is: if the curves have no
straight-line part (L_i = 0 for all i, for example even curves), it is reached exactly: let the H units pass the H
inputs with the largest N_i; then G can add their curves and the error is the sum of the other N_i. In general one
unit is needed to carry the straight-line parts of the inputs that are not passed, so the smallest error lies
between the sum of the D − H smallest N_i and the sum of the D − H + 1 smallest.

**What it does not cover.** Inputs that are not Gaussian or not independent. For uniform inputs the
exploratory runs go the same way, but this is not proven.

*Where it comes from.* Ours (31 December 2026). The tools are classical (step 4). We did not find the statement in
this form in the literature; it was searched only briefly, so no claim of priority is made.
*Checked by derivation* for this page. One correction came out of it: an earlier note said "the bound is reached";
that holds exactly only when the curves have no straight-line part, as written above.

### Theorem 6 (the same in the worst case, with any function of the sum)

**In words.** The same with no assumption on how the inputs are distributed, and with any function applied to the
sum: the worst-case error is at least half of what the output of the task moves when a share 1 − H/D of the inputs
goes to the ends of its range.

**Statement.** Let x_i range over the interval [c_i − r_i, c_i + r_i]. For each input let ℓ_i ≥ 0 be a function
with ℓ_i(c_i) = 0 and ℓ_i ≥ a > 0 at both ends of the interval. Let

    T(x) = (1/D) Σ_i ℓ_i(x_i),        F(x) = ψ(T(x)),

and let μ(t) be the smallest value of |ψ(s) − ψ(0)| over s ≥ t. Then every standard network g with H < D units in
its first layer has

    ‖F − g‖  ≥  μ( a (1 − H/D) ) / 2.

The wiring represents F exactly with one sum.

**Proof.**
1. *A walk inside the box.* Put x = c + R v with R = diag(r_i) and v in the cube [−1, 1]^D. Start at v = 0 and call
   a coordinate free while it is strictly inside (−1, 1). While more than H coordinates are free, the matrix W R
   restricted to the free coordinates has more columns than its rank, so there is a non-zero direction δ, supported
   on the free coordinates, with W R δ = 0. Move along δ until a free coordinate reaches −1 or 1; it is no longer
   free. Repeat.
2. The walk ends with at most H free coordinates, so at least D − H coordinates of v are −1 or 1, and W R v = 0
   throughout.
3. By Lemma 0.1, g(c) = g(c + R v).
4. T(c) = 0, and T(c + R v) ≥ a (D − H)/D because at least D − H of the ℓ_i are at an end of their interval.
   Hence |F(c + R v) − F(c)| ≥ μ(a (1 − H/D)).
5. Lemma 0.2 with the two inputs c and c + R v gives the statement. ∎

**What it gives.** An example. With a ≥ 0.65 and a ψ that has moved by more than 0.10 once T ≥ 0.05, an error of at most 0.05 needs
a (1 − H/D) < 0.05, that is H > 12 D/13. At 32 inputs: at least 30 units, so at least 960 weights in a full first
layer. The constants belong to the example, not to the theorem.

**What it does not cover.** It bounds how many quantities must cross the first layer. It does not say
that the weights must be many: a first layer in which each unit sees one input is allowed by it, and that network
is the wiring, drawn with other elements (Theorem 14).

*Where it comes from.* The walk of step 1 is elementary linear algebra; the same geometric fact is in Siegel (2024),
Propositions 1 and 2 [R4], and the first-layer obstruction in [R1]. The formula with ℓ_i, a and μ was not found in
those sources; it is a short specialisation of them.
*Checked by derivation.* *Checked by calculation* for the case of Theorem 8 (below).

### Theorem 7 (inputs that act together, Gaussian inputs: the share lost is at least 1 − H/D)

**In words.** The same when the output is not a sum of curves but depends on inputs together, for example a product
of two pooled sums: the share of the output that a standard network loses is at least 1 − H/D.

**Statement.** Let x_1, ..., x_D be independent standard Gaussian variables and F a function with mean zero and
finite variance that is (i) even in every input, and (ii) unchanged by a group of permutations of the inputs that
can carry any input to any other. Then for every standard network g with H units in its first layer,

    E[(F − g)²] / E[F²]  ≥  1 − H/D.

Products of pooled sums of even curves are of this kind (Theorem 11 with u_i even and equal).

**Proof.**
1. As in Theorem 5, step 1: E[(F − g)²] ≥ E[F²] − E[(E[F | Px])²], P the projection onto the rows of W, rank r ≤ H.
2. *Hermite expansion in D variables.* F = Σ_{n≥1} F_n, where F_n collects the products of Hermite polynomials of
   total degree n; the F_n are orthogonal. F_n is given by a symmetric array T_n with n indices, each running over
   the inputs: F_n is the sum over all index lists of T_n[i_1, ..., i_n] times the product of Hermite polynomials
   in which input i has the degree that i has among the indices (polynomials with leading coefficient 1). With
   this normalisation E[F_n²] = n! |T_n|², |·| the root of the sum of squares.
3. *What conditioning does.* E[F_n | Px] is given by the array in which P has been applied to every index of T_n.
   Reason: for the generating function e(t) = exp(t·x − |t|²/2), whose expansion in t produces all Hermite
   products, E[e(t) | Px] = exp(Pt·x − |Pt|²/2) = e(Pt), because (I − P)x is independent of Px and
   E exp(((I − P)t)·x) = exp(|(I − P)t|²/2). Comparing powers of t gives the claim. (This is the statement that
   conditioning on a subspace is the "second quantisation" of the projection; Janson (1997), Theorem 4.9 [R11].
   The proof above is complete without it.)
4. Applying P to the indices 2, ..., n cannot increase the sum of squares. So
   E[(E[F_n | Px])²] ≤ n! |P applied to the first index of T_n|².
5. *The rows are orthogonal.* Write T_n as a matrix M with rows numbered by the first index. Because F is even in
   every input, an entry of T_n is non-zero only if every input appears an even number of times among its indices.
   Take two rows i ≠ j and a common remainder β of n − 1 indices. If the entry (i, β) is non-zero, i appears an odd
   number of times in β; then in (j, β) input i appears an odd number of times, so that entry is zero. Hence the
   rows have no non-zero entry in the same column, and M Mᵀ is diagonal.
6. *The rows are equally long.* A permutation of the inputs that leaves F unchanged leaves T_n unchanged when
   applied to all indices, and carries row i to row π(i). By (ii) every row can be carried to every other, so all
   rows have squared length |T_n|²/D.
7. Steps 5 and 6: |P M|² = trace(P M Mᵀ) = (|T_n|²/D) trace P = (r/D) |T_n|².
8. Steps 4 and 7 summed over n: E[(E[F | Px])²] ≤ (r/D) Σ_n n! |T_n|² = (r/D) E[F²] ≤ (H/D) E[F²]. With step 1
   this is the statement. ∎

**What it gives (calculated, not trained).** D = 128 inputs in groups, one to 64 products of pooled sums of an even
curve. For a relative error of 10% (1% of the variance) the standard network needs H ≥ 0.99 D: 127 units, so at
least 16,256 weights in a full first layer. The wiring reaches 7 to 8.5% with two hidden sums for each product, by
an explicit construction with filters (`~/Code/PhyKAN_notes/MatchedComparisons/INTERACTION_LIMIT.md`).

**What it does not cover.** Targets that are not even (for an even target without the symmetry (ii), H/D
is replaced by the sum of the H largest row shares, which can be weak when few inputs matter); inputs that are not
Gaussian; and any network that puts a nonlinear curve on each input before it adds, which is the wiring.

*Where it comes from.* Derived in this project (note `INTERACTION_LIMIT.md`, 31 December 2026); the tools are
classical [R3, R11]. The statement was not searched in the literature, so no claim of priority is made.
*Checked by derivation* for this page (steps 3, 5, 6, 7 in particular).

### Theorem 8 (readings compared with references that move: the smallest error is known exactly)

**In words.** Every reading is compared with its own reference, and the comparisons are pooled. If a network can
keep only H numbers about the readings before they meet the references, its smallest possible error is known
exactly. It is the error of keeping H complete comparisons out of D.

**Setting.** Readings x_i in [−1, 1] and references z_i in [0, 1], all free to vary independently. A local feature
q_i : [−1, 1] → [0, 1], continuous, with q_i(0) = 0 and q_i(±1) = 1, and with a continuous inverse on one flank
(example: q_i(x) = x²). The local score and the target are

    s_i = 1 − (q_i(x_i) − z_i)²,        F(x, z) = G(s_1, ..., s_D),

with G continuous, non-decreasing in every score, and such that restoring missing scores helps most when the kept
scores are perfect: for every set S of kept indices, T its complement, and kept values y,

    G(y, 1_T) − G(y, 0_T)  ≤  G(1) − G(1_S).                                                        (1)

Here 1_S is the vector that is 1 on S and 0 elsewhere. Condition (1) holds for G(s) = ψ(Σ_i w_i s_i) with w_i ≥ 0
and ψ increasing and convex, and for sums of products of scores with non-negative coefficients.

**Statement.** Define

    R_H = [ G(1) − max over sets S of H indices of G(1_S) ] / 2.

The smallest worst-case error is exactly R_H in each of these three cases:

    (a)  references fixed at z = 0;  the network keeps any H weighted sums of the readings
    (b)  references free;  the network keeps any continuous map E(x) into H numbers, and later sees all of z
    (c)  references free;  the network keeps H sums of separate continuous functions of single readings and single
         references

For G(s) = (mean of the scores)², R_H = (1 − (H/D)²)/2.

**Proof.**
*Lower bound, case (a).* The walk of Theorem 6, steps 1 to 3, gives a point v with at least D − H coordinates
equal to ±1 and the same kept sums as the origin. At the origin every score is 1 − (0 − 0)² = 1, so F = G(1). At v
the scores of the coordinates at ±1 are 1 − (1 − 0)² = 0; the other scores, at most H of them, are at most 1. G is
non-decreasing, so F(v) ≤ max_S G(1_S). Lemma 0.2 gives error at least R_H.

*Lower bound, case (b).*
1. Let ρ_i be the continuous inverse of q_i on one flank, q_i(ρ_i(u)) = u for u in [0, 1]. Then
   Ê(u) = E(ρ_1(u_1), ..., ρ_D(u_D)) is a continuous map from the cube [0, 1]^D into H numbers.
2. *A family of points with many coordinates at the ends.* Choose D distinct real numbers t_1, ..., t_D. For a unit
   vector σ = (σ_0, ..., σ_H) put p_i(σ) = Σ_k σ_k t_i^k, the value at t_i of a non-zero polynomial of degree at
   most H. Such a polynomial has at most H roots, so at most H of the p_i(σ) vanish, and the (H+1)-th smallest of
   the |p_i(σ)| is positive. It is a continuous function of σ on the unit sphere, which is compact, so it has a
   positive minimum β. Define

       u_i(σ) = ( 1 + clip(p_i(σ)/β, −1, 1) ) / 2.

   Then u is continuous, u(−σ) = 1 − u(σ), and at least D − H coordinates of u(σ) are 0 or 1.
3. *Borsuk–Ulam theorem* [R5]: every continuous map from the sphere in H + 1 dimensions into H numbers takes the
   same value at some pair of opposite points. Applied to σ ↦ Ê(u(σ)): there is a σ with Ê(u) = Ê(1 − u),
   u = u(σ).
4. Take the references z = u. With the readings ρ(u) every score is 1 − (u_i − u_i)² = 1, so F = G(1). With the
   readings ρ(1 − u) the score of every coordinate with u_i in {0, 1} is 1 − (1 − 2 u_i)² = 0, so
   F ≤ max_S G(1_S) as in case (a). The network keeps the same E and sees the same z in both cases, so it answers
   the same. Lemma 0.2 gives error at least R_H. For H = 0 use u = (0, ..., 0) and u = (1, ..., 1) directly.

*Lower bound, case (c).* A sum of separate functions of the readings and of the references is a continuous function
of the readings plus a term that a decoder seeing z can add itself. So case (c) is contained in case (b).

*Upper bound, all three cases.* Let S attain the maximum in R_H. Keep, for the indices in S: the readings
themselves in case (a); the features q_i(x_i) in case (b); the H sums q_i(x_i) − z_i in case (c). In each case the
scores y of the indices in S are known. Answer the midpoint [G(y, 0_T) + G(y, 1_T)] / 2. G is non-decreasing, so
the target lies between the two values, and by (1) half their distance is at most R_H. ∎

**What it gives.** When the references move, a network that adds separate functions of readings and references
before they have met keeps, at best, H complete comparisons out of D. If each reading meets its reference before
the sum, one sum and a function after it give the target exactly.

**Numbers for G = (mean)², D = 32** (*checked by calculation*, `~/Code/PhyKAN_experiments/inputs_scaling/second_reading.py`:
the lower bound found by the walk is never below the formula, and the midpoint answer reaches it exactly).

| Kept quantities H | 1 | 8 | 16 | 24 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|
| Smallest worst-case error | 0.4995 | 0.4688 | 0.3750 | 0.2188 | 0.0605 | 0.0308 | 0 |

**What it does not cover.** Condition (1) is needed: for G = the largest score and 0 < H < D the formula gives 0, but a
network that keeps H scores can still be wrong by 1/2. The readings and references must be able to take the
combinations used in the proof; correlated or restricted inputs can change the answer.

*Where it comes from.* The proof technique of case (b) is Siegel (2024), Lemma 1 and the proof of Proposition 2
[R4]; the polynomial family of step 2 is one explicit choice of his subspace. Indexed local maps with a collision
argument are also in Syed, Nambiar and Siegel (2026) [R6], and the loss from too few kept quantities for symmetric
functions in Wagstaff et al. (2022) [R7]. The joint statement, the same exact curve R_H in the three cases under
condition (1), was not found in these sources. A search cannot exclude it under another name.
*Checked by derivation* (all steps) and *by calculation* (the table).

---

## 3. Against a table for each input: the nonlinear function of the sum

A table for each input is any predictor of the form g(x) = g_1(x_1) + ... + g_D(x_D): one free curve for each input,
the curves added, nothing after the sum. It is the additive model of statistics. It has a nonlinear curve on each
input, as the wiring has, so section 2 gives the wiring no advantage over it. The advantage is the nonlinear
function ψ of the sum, and it exists only where ψ has an extremum (a maximum or a minimum) inside the range that the
sum covers. Theorem 9 gives the share of the output that every table misses; Theorems 10 to 12 evaluate it for
squares and products; Proposition 13 says when it vanishes.

### Theorem 9 (a table for each input misses exactly the share ι of the output)

**In words.** However many values it stores, a table for each input explains only the part of the output that is a
sum of functions of single inputs. The rest, ι, is the part in which inputs act together. It is computed from the
task alone.

**Statement.** Let the inputs be independent and F have finite variance. Write F_0 = E[F] and
F_i(x_i) = E[F | x_i] − F_0. Among all sums of one-input curves, the closest to F in mean square is
F_0 + F_1(x_1) + ... + F_D(x_D), and the share of the variance that it misses is

    ι = 1 − Σ_i S_i,        S_i = Var E[F | x_i] / Var F.

No table for each input, of any size and with any number of readings, misses less.

**Proof.**
1. Let A_i be the set of functions of x_i alone with mean zero and finite variance. For i ≠ k and a in A_i, b in
   A_k: E[a b] = E[a] E[b] = 0, by independence. So the sets A_i are orthogonal to each other and to the constants.
2. The sums of one-input curves are exactly the constants plus A_1 + ... + A_D. Because these pieces are mutually
   orthogonal, the closest point of their sum to F is the sum of the closest points in each piece.
3. The closest constant is E[F] = F_0. The closest function of x_i alone is the conditional mean E[F | x_i]; its
   part of mean zero is F_i.
4. By orthogonality the variance explained is Σ_i Var F_i = Σ_i Var E[F | x_i]. ∎

**What it gives.** A number that is computed from the task alone, before any network is trained. ι = 0 exactly when
the task is a sum of functions of single inputs. Otherwise ι is the error of the best table, as a share of the
variance of the output. Theorems 10 to 12 and Proposition 13 evaluate it.

*Where it comes from.* Known. The decomposition into orthogonal parts of one, two, ... inputs is Hoeffding (1948)
[R9]; the shares S_i are the first-order sensitivity indices of Sobol' (1993) [R10].
*Checked by derivation.*

### Theorem 10 (the square of a sum: the share that a table misses, in closed form)

**In words.** For the simplest nonlinear function of a sum, the square, ι has a closed form. It shows when tables
fail: when the sum moves across the minimum of the square.

**Statement.** Let z_i = φ_i(x_i) be independent, each with mean zero, variance σ², fourth moment k σ⁴ and third
moment zero. Let s = a + z_1 + ... + z_D and F = s². Then

    ι = 2 (D − 1) / ( 2 (D − 1) + k − 1 + 4 c D ),        c = a² / (D σ²).

c is the squared distance of the mean of the sum from the minimum of the square, in units of the variance of
the sum. Special cases: a = 0 and Gaussian z (k = 3): ι = 1 − 1/D. Many inputs: ι → 1 / (1 + 2c).

**Proof.**
1. s² = a² + Σ_i (2 a z_i + z_i²) + 2 Σ_{i<j} z_i z_j.
2. The middle term is a sum of one-input functions. Each has variance 4a²σ² + Var(z_i²) + 4a E[z_i³]
   = 4a²σ² + (k − 1)σ⁴, the third moment being zero. Together: D (4a²σ² + (k − 1)σ⁴).
3. Each product z_i z_j, i < j, has mean zero and variance σ⁴. It is orthogonal to every function h of one input:
   E[z_i z_j h(x_i)] = E[z_i h(x_i)] E[z_j] = 0, and likewise for a third input. Two different products are
   orthogonal for the same reason. There are D (D − 1)/2 of them, so the last term has variance
   4 σ⁴ · D (D − 1)/2 = 2 D (D − 1) σ⁴.
4. By Theorem 9 the table explains the variance of step 2 and misses that of step 3. Dividing,
   ι = 2D(D − 1)σ⁴ / [2D(D − 1)σ⁴ + D(k − 1)σ⁴ + 4a²Dσ²], which is the statement after division by Dσ⁴. ∎

**What it gives.** Tables fail where the sum moves across the minimum of the square. With the mean of the sum one
standard deviation away from the minimum (c = 1) a table still misses one third, and two standard deviations away (c
= 4) one ninth.

*Where it comes from.* Ours (31 December 2026); a direct calculation on the decomposition of [R9].
*Checked by derivation.* The stored exploratory runs agree for k = 1.5: 92.3, 96.4, 98.1% missed at 4, 8, 16
inputs against 92.3, 96.6, 98.4 from the formula.

### Theorem 11 (a product of two sums: a table explains nothing)

**In words.** For a product of two sums over separate groups of inputs, a table for each input explains nothing at
all.

**Statement.** Let the inputs be independent and split into two groups L and R. Let A = Σ_{i in L} u_i(x_i) and
B = Σ_{i in R} u_i(x_i), every u_i with mean zero, and F = A·B. Then E[F | x_i] = 0 for every input, so ι = 1: the
best sum of one-input curves is the constant zero.

**Proof.** For i in L, B is independent of x_i and of A, so E[A B | x_i] = E[A | x_i] E[B] = 0. The same for i in
R. Also E[F] = E[A] E[B] = 0. Theorem 9 gives the statement. ∎

**What it gives.** A product of two pooled quantities is entirely out of reach of tables for each input. The wiring
computes it with two sums and a square after each (Proposition 3).

*Where it comes from.* Elementary; it is the statement that a pure interaction has no main effects [R9].
*Checked by derivation.*

### Theorem 12 (the square of a mean, worst case: every table is wrong by at least 1/8)

**In words.** The same failure in the worst case instead of on average, with no assumption on the distribution of
the inputs: for the square of a mean, every table is wrong somewhere by at least 1/8, and the wiring is exact.

**Statement.** Let D be even, the scores s_i free in [0, 1], t their mean, and F = t². Every sum of one-input
curves g has ‖F − g‖ ≥ 1/8, however many values each curve may store, and g = t − 1/8 reaches 1/8. The wiring
with one sum and ψ(t) = t² has error 0.

**Proof.**
1. Split the inputs into two halves A and B. Consider the four settings in which all scores of A are 0 or all are
   1, and the same for B. F takes the values F(0,0) = 0, F(1,0) = F(0,1) = 1/4, F(1,1) = 1.
2. For every g that is a sum of one-input curves, g(1,1) − g(1,0) − g(0,1) + g(0,0) = 0, because each curve
   appears twice with each sign.
3. For F the same combination is 1 − 1/4 − 1/4 + 0 = 1/2. So the four errors F − g, taken with the signs +, −, −,
   +, add up to 1/2, and one of them is at least 1/8 in absolute value.
4. For g = t − 1/8: F − g = t² − t + 1/8. On [0, 1], t² − t lies between −1/4 and 0, so the error lies between
   −1/8 and 1/8. ∎

**What it gives.** The failure of tables does not rest on independent inputs or on an average. It is there for every
distribution that reaches the four settings of step 1.

*Where it comes from.* Known: it is an elementary case of the approximation of a function of several variables by
sums of functions of one variable, Diliberto and Straus (1951) [R8]; sums over the corners of a rectangle with
alternating signs, as in step 2, are the basic tool of that theory.
*Checked by derivation.*

### Proposition 13 (a smooth function of a sum that stays far from its extrema: a table is nearly enough)

**In words.** If the sum stays in a region where the function after it has no extremum, that function is nearly a
straight line there, and a table is nearly enough. With many independent inputs this is the usual case, because the
sum moves little in proportion to its size.

**Statement (to second order).** Let s = s̄ + r, with r the sum of D independent terms of mean zero and total
variance Δ². Let ψ be smooth with ψ′(s̄) ≠ 0 and put ℓ = |ψ′(s̄)/ψ″(s̄)|, the length over which the slope of ψ
changes by its own size. For Δ small against ℓ,

    ι ≈ (1/2) (Δ/ℓ)².

**Derivation.** ψ(s) ≈ ψ(s̄) + ψ′ r + ψ″ r²/2. The term ψ′ r is a sum of one-input functions with variance ψ′²Δ².
In r², the products of two different inputs carry the variance 2D(D − 1)σ⁴ ≈ 2Δ⁴ (Theorem 10, step 3), times
(ψ″/2)². Their ratio is the statement.

**What it gives.** If the sum stays far from every extremum of ψ, ℓ is of the size of the sum itself, which grows
like D, while Δ grows like √D. Then ι ≈ σ²/(2Dμ²) falls like 1/D: the advantage over a table shrinks as the inputs
grow, exactly where the saving over the standard network grows (section 2). Both together need a ψ with an extremum
or a threshold inside the range that the sum covers, so that ℓ does not grow with the sum: a sum that stays near
zero because its contributions cancel, a periodic ψ, a threshold or a resonance. These three cases are reasoned from
the formula; they are not proven.

*Where it comes from.* Ours (31 December 2026). *Not a theorem:* it is an expansion, valid where Δ is small against
ℓ. It was checked numerically once (cube, logarithm, exponential: formula and calculation agree within 0.02), but
the script of that check was not kept. **To be checked again before it is used.**

---

## 4. More layers: the saving is kept and not enlarged

Every lower bound of section 2 allows any number of layers after the first (they are inside G). So a deeper standard
network does not recover what its first layer lost. Theorem 14 gives the other half: a network that is given the
same wiring, with another element, is not left behind as the wiring gets deeper. Proposition 15 adds what depth
costs in tolerance.

### Theorem 14 (given the same wiring, a network of straight pieces needs units in proportion to the inputs, at any depth)

**In words.** Give another network the same wiring, and let it draw every curve with straight pieces in place of
filters or sigmoids. It reaches the same error with a number of units proportional to the number of inputs, however
deep the wiring is. So depth gives no element a growing advantage over another.

**Setting.** A balanced tree with D = 2^n leaves: at height j = 0, ..., n − 1 there are D/2^{j+1} blocks, each a
function of two numbers (at the leaves: of two inputs). The blocks may all differ. Assume:
(i) for every level, the exact map from the outputs of that level to the final output changes by at most B times
the largest change of its arguments (B ≥ 1, the same for all levels), on ranges wide enough to hold the values
that the approximate blocks below produce;
(ii) every block can be approximated within δ by a network of straight pieces (ReLU units) of size at most
C_0 + C_1 δ^{−1/2}. This holds for blocks made of a bounded number of smooth one-variable curves, sums and
sigmoids: a curve with second derivative at most M on an interval of length R is matched within M R²/(8 n²) by n
straight pieces.

**Statement.** For every ε > 0 there is a network of straight pieces with the same wiring, with error at most ε and
size at most

    D · C_0 + (D · C_1 / 2) · √(B/ε) · (1 − r)^{−3/2},        r = 2^{−2/3}.

The size is proportional to D.

**Proof.**
1. Replace the blocks level by level from the bottom, level j within δ_j. When level j is replaced, all later
   levels are still exact, and every output of level j is off by at most δ_j for the inputs it actually receives.
   By (i) the final output moves by at most B δ_j. By the triangle inequality the total error is at most B Σ_j δ_j.
2. Choose δ_j = (ε/B)(1 − r) r^j. Then Σ_j δ_j ≤ ε/B, so the error is at most ε.
3. Size: Σ_j (D/2^{j+1}) (C_0 + C_1 δ_j^{−1/2}). The first part is at most D C_0. In the second,
   δ_j^{−1/2} = √(B/ε) (1 − r)^{−1/2} r^{−j/2} and 2^{−j} r^{−j/2} = 2^{−2j/3} = r^j, so the sum over j is at most
   √(B/ε) (1 − r)^{−1/2} / (1 − r). ∎

**What it gives.** The accurate, expensive blocks are needed at the top, where the blocks are few. So between two
networks with the same wiring the difference is a constant factor at any depth. The saving that grows with the
inputs belongs to the wiring, against a first layer in which every unit takes every input. It does not belong to the
element that draws the curves.

*Where it comes from.* Derived in this project (note `STRUCTURE_WIDTH.md`); the result is of a known kind:
Mhaskar, Liao and Poggio (2017) [R17] give a bound of the same kind, a number of units proportional to
(D − 1) ε^(−2/r), for functions of smoothness r composed along a binary tree (Theorem 2, also of the companion
review listed with [R17]). The allocation of the
errors in step 2 is an elementary optimisation.
*Checked by derivation.*

### Proposition 15 (each layer that goes up and down doubles the turns, and halves the tolerance)

**In words.** A network whose layers each go up and down once draws a curve with 2^m turns after m layers. This is
what depth buys, and what it costs: settings that need opposite answers come as close as 2^−m of the range.

**Statement.** Let I be an interval and let each of m stages map I continuously onto I twice: once going up and
once coming down. Then their composition crosses the whole of I at least 2^m times. A function of straight pieces
with error below 1/2 (range scaled to 1) needs at least 2^m pieces, and two inputs that require opposite
decisions lie within 2^{−m} of the length of I.

**Proof.** By induction. One stage crosses I twice. If the first m − 1 stages cross I on 2^{m−1} subintervals, then
on each of them the m-th stage, applied to a quantity that runs over all of I, goes up and comes down once: two
crossings. The 2^m crossing intervals have disjoint interiors, so the shortest has length at most 2^{−m} of I.
At their ends the composition is alternately at the bottom and at the top of I, so a function with error below
1/2 must turn at least 2^m − 1 times, and every turn needs a new straight piece. ∎

**What it gives.** A reason for care with depth on a chip: m layers of this kind tolerate an error of less than 2^−m
of the range at the input of the first of them.

*Where it comes from.* Known: Telgarsky (2016) [R18].
*Checked by derivation.*

---

## 5. The element: a filter or a sigmoid

Sections 2 to 4 hold for any element that draws the curves: they are statements about the wiring. This section
compares the two elements. The curve of a filter is a peak, the curve of a sigmoid is a step. The difference between
them is a constant factor in the number of elements: in favour of the filter for curves with peaks (Theorem 17), in
favour of the sigmoid for curves with steps.

### Theorem 16 (the first PhyKAN filter is the filter with centre and sharpness, with sharpness at most 1/2)

**In words.** The filter of the first PhyKAN, a high-pass and a low-pass in series, and the filter with a centre and
a sharpness (the Q filter) draw the same family of curves, except that the first cannot be sharper than Q = 1/2.

**Statement.** The filter of the first PhyKAN is a first-order high-pass with corner H in series with a first-order
low-pass with corner L, with gain G:

    B(f) = G · f/√(f² + H²) · L/√(f² + L²),        f, H, L > 0.

With A = G L/(H + L), f_c = √(H L), Q = √(H L)/(H + L):

    B(f) = A / √( 1 + Q² (f/f_c − f_c/f)² ),        and Q ≤ 1/2, with equality exactly when H = L.

Conversely, a filter with centre f_c and sharpness Q is such a pair if and only if Q ≤ 1/2, with
H, L = (f_c / 2Q)(1 ± √(1 − 4Q²)).

**Proof.**
1. (f² + H²)(f² + L²) = f⁴ + (H² + L²) f² + H²L² = (f² − HL)² + (H + L)² f², using H² + L² = (H + L)² − 2HL.
2. Divide numerator and denominator of B by (H + L) f: B = [G L/(H + L)] / √(1 + ((f² − HL)/((H + L) f))²).
3. (f² − HL)/((H + L) f) = [√(HL)/(H + L)] (f/√(HL) − √(HL)/f) = Q (f/f_c − f_c/f).
4. (H + L)/2 ≥ √(HL) (arithmetic and geometric means), so Q ≤ 1/2, with equality when H = L.
5. Conversely, H L = f_c² and H + L = f_c/Q make H and L the roots of x² − (f_c/Q) x + f_c² = 0, which are real
   exactly when 1 − 4Q² ≥ 0. ∎

**What it gives.** Training the centre and the sharpness directly keeps three parameters for each filter and removes
the limit Q ≤ 1/2: sharper peaks at the same count. A form used in the other proofs: with u = ln(f/f_c), f/f_c −
f_c/f = 2 sinh u, so B = A / √(1 + 4Q² sinh² u). On a logarithmic frequency axis the curve is symmetric about its
centre.

*Where it comes from.* Elementary algebra; the second form is the standard response of a second-order band-pass
filter. *Checked by derivation* and *by calculation* (largest difference between the two forms 4 × 10⁻¹⁶,
`second_reading.py`).

### Theorem 17 (a peak costs one filter, or two units that only rise)

**In words.** A curve with a peak needs one filter, or two units whose curves only rise. So for tasks whose single-
input curves are peaks, the PhyKAN needs about half the elements of the additive network, at any number of inputs.

**Setting.** A group of d inputs reaches the rest of the network only through one number, p_1(x_1) + ... + p_d(x_d).
Each p_i is a sum of units a·φ(b x + c) + e with φ continuous and monotone (a sigmoid, a ReLU). What the task
needs of input i is a response u_i(x_i) with a peak: its largest value is at c_i, and at two shoulders c_i ± h_i
inside the range it is lower than at the peak by at least A > 0.

**Statement.**
(a) If two inputs have one unit each, there are two settings of these inputs with the same p_1 + p_2 for which
    u_1 + u_2 differs by at least A. An input with no unit gives such a pair by itself.
(b) So if the task must tell such settings apart, at most one input of the group can have a single unit: the group
    needs at least 2d − 1 units. If each u_i is the curve of one filter, d filters give the responses exactly.

**Proof.**
1. A single unit is monotone in x, so the changes of p_i from the centre to its two shoulders have opposite signs,
   or one of them is zero.
2. If a change is zero, the centre and that shoulder give the same p_i while u_i differs by at least A (the other
   input stays at its centre). This also covers an input with no unit.
3. Otherwise choose on input 1 the shoulder where p_1 rises, by α > 0, and on input 2 the shoulder where p_2 falls,
   by β > 0. Suppose α ≤ β (otherwise exchange the two inputs and the signs). Move input 1 to its shoulder. p_2 is
   continuous, so between its centre and its shoulder input 2 passes a point where p_2 has fallen by exactly α.
4. At that setting p_1 + p_2 is what it is with both inputs at their centres. But u_1 has dropped by at least A and
   u_2 has not risen, because it was at its maximum. This is (a).
5. For (b): by step 2 no input may have zero units, and by (a) no two inputs may have one unit. So at least d − 1
   inputs have two or more units, and the last has at least one: 2(d − 1) + 1. ∎

**What it gives.** For curves with peaks the filter saves about a factor of two in elements against an element that
only rises: such elements need at least 2d − 1, and two of them for each input draw a bump (the difference of two
steps). The factor does not grow with the number of inputs or with depth (Theorem 14). For curves with steps the
count goes the other way: one sigmoid draws a step, and a single filter does not draw a step that stays flat. This
second half is reasoned, not proven.

**What it does not cover.** The statement needs the group to reach the network through one number. A second route
for the same input, or units that take several inputs, are outside it.

*Where it comes from.* Derived in this project (notes `PEAK_GAP.md` and `DECISION_SCALING.md`). The version there
also covers a unit with one minimum (SiLU) under an extra condition on the tails of the peak; that extension was *read*,
not derived again, and is not needed for the comparison of filters with sigmoids.
*Checked by derivation* (the monotone case, as written here).

---

## 6. Recalibration under development

[Short explanation and worked example](../recalibration/MATHS.md) ·
[Worst error from separate input sweeps](../recalibration/ERROR_LIMIT.md) ·
[When the same accuracy requires different numbers of readings](../recalibration/READINGS.md)

### Proposition 18. Counting sums at equal parameter budgets

**Question.** If we fit one gain and offset to every sum, how many pairs do we fit?

**Assumptions.** Fully connected consecutive layers with $d$ inputs, $q$ outputs and $L$ hidden layers
of width $w$. Both networks have the same depth. Use the [arm study's parameter counts](../../robot_arm/networks.py#L60).
Each edge in PhyKAN or the additive model has $K$ elements with three parameters each. The standard
network has a bias at every node. The other two have output biases only.

**Count.** Let $E$ count connections and $C$ count sums, including the outputs.

    E = d w + (L − 1) w² + w q        input, internal and output connections
    C = L w + q                       hidden and output sums

    Standard network parameters       E + C
    PhyKAN or additive parameters     3 K E + q
    Gain and offset values            2 C for either network

**Proof of the large-width result.** Keep $d,q,K,L$ fixed and let both widths grow, with the ratio
of the two parameter budgets tending to one.

1. For $L\ge2$ the term in $w^2$ eventually dominates. With widths $w_s$ and $w_p$ the leading
   terms are $(L-1)w_s^2$ and $3K(L-1)w_p^2$.
2. Divide and take the square root. The ratio $w_s/w_p$ tends to $\sqrt{3K}$.
3. Since each network has $Lw+q$ sums, $C_s/C_p$ has the same limit. For $K=2$ the ratio
   approaches 2.45. It stays bounded as the networks grow.
4. With **one** hidden layer the square term vanishes. The budgets are $(d+q+1)w_s+q$
   and $3K(d+q)w_p+q$. Now the limit is $3K(d+q)/(d+q+1)$.

**What that buys.** With arbitrary separate gains and offsets, exact local restoration and noiseless
direct observations of individual sums at known targets, two distinct readings per nonconstant sum
are necessary and sufficient to identify each pair. One reading fits infinitely many pairs. Correct
earlier layers first. For $C$ such sums this procedure takes $2C$ scalar readings. Several values
can come from the same input presentation. Shared errors or accepting some output error can reduce
the requirement. Noise, clipping and changes in curve shape can increase it or prevent restoration.

**At equal task accuracy.** Use the actual widths that meet the accuracy requirement. In the same
wide-network limit with at least two hidden layers, if the ratio of PhyKAN to standard parameter
budgets tends to $R$ with $0<R<\infty$, the ratio of counts $C_s/C_p$
approaches $\sqrt{3K/R}$ by step 2. The count favours PhyKAN if $R<3K$. This assumes both designs
can use the same per-sum correction. It gives no bound on $R$ or on calibration energy.

*Source.* The original project count (31 December 2026), with assumptions and finite counts made explicit.

### Proposition 19. What a gain and an offset can recover

**Question.** How much error must remain at a single sum? Use paired values of the intended sum $z$
and the measured sum $u$. Average over the same inputs throughout. This can be a fixed list or a
distribution with finite second moments. Subtract the mean of each signal first. This handles the
offset. We use $z,u$ below for these centred quantities. Write $S=E[z^2]>0$.

**Step 1. Separate the gain from everything else.** Write

$$
A=\frac{E[zu]}{S},\qquad r=u-Az,\qquad V=\frac{E[r^2]}{S}.
$$

Here $A$ is the fitted gain. The remainder $r$ satisfies $E[zr]=E[zu]-AS=0$. We have made
no assumption about independent inputs or the source of the error. $V$ is the residual power
relative to the intended signal power.

**Step 2. Compute the error of any correction.** Multiply $u$ by $k$ and restore the intended mean.
The centred error is $(kA-1)z+kr$. The cross term vanishes, so the relative mean squared error is

$$
\frac{E[(ku-z)^2]}{S}=(kA-1)^2+k^2 V.
$$

**Step 3. Compare the two fits.**

| Rule | Multiplier $k$ | Relative mean squared error |
|---|---|---|
| [Transfer code](../../hardware_transfer/transfer.py#L256), fit the measured signal then undo its gain | $1/A$ | $V/A^2$ |
| Best straight line predicting the intended signal from the reading | $A/(A^2+V)$ | $V/(A^2+V)$ |

For the first row substitute $1/A$. For the second, differentiate the quadratic in step 2.
Its derivative is $2k(A^2+V)-2A$. The second answer also equals $1-\mathrm{corr}(z,u)^2$.
If $A=0$ the inverse is undefined and the best linear prediction is the intended mean. If the
reading is constant use that mean directly. If the target is constant it needs no fit.

**Step 4. Relate this to the gains of individual contributions.** Suppose $z=\sum_i z_i$ and
$u=\sum_i a_i z_i$. Assume the centred $z_i$ are pairwise uncorrelated. Then $S=\sum_i E[z_i^2]$.
Write $w_i=E[z_i^2]/S$. Substituting into step 1 gives

$$
A=\sum_i w_i a_i,\qquad r=\sum_i(a_i-A)z_i,\qquad V=\sum_i w_i(a_i-A)^2.
$$

Thus the contributions that vary most count most. With equal variances this is the original
Proposition 19. For a common nonzero gain, $V=0$ and both rules are exact.

**If curve shapes also change.** Suppose each measured contribution after centring is
$a_i z_i+e_i$, where $a_i$ is fitted separately so $E[z_i e_i]=0$. If different input pairs
$(z_i,e_i)$ are independent and the read noise $n$ is independent and centred, $A$ is unchanged.
The new remainder is the old one plus $\sum_i e_i+n$. Squaring and averaging gives

$$
V=\underbrace{\sum_i w_i(a_i-A)^2}_{\text{gain differences}}
 +\underbrace{\frac{\sum_i E[e_i^2]}{S}}_{\text{shape changes}}
 +\underbrace{\frac{E[n^2]}{S}}_{\text{read noise}}.
$$

Group the elements driven by the same input into one contribution. For correlated inputs use
steps 1–3 directly. A common physical cause, such as temperature, can change individual shapes.
Only an affine change of the sum is guaranteed to disappear.

**What to check.** For a target relative RMS error $\epsilon$ with $0<\epsilon<1$, the inverse
meets it exactly when $V\le\epsilon^2 A^2$ and $A\ne0$. The best affine fit meets it when
$V\le\epsilon^2 A^2/(1-\epsilon^2)$ for a nonconstant reading. These statements use the distribution
on which the line was fitted. A finite reference set gives no guarantee on new inputs or on control
performance. Quantised or constrained corrections may have larger errors.

*Source.* Elementary least squares. The original project calculation (31 December 2026) gives the
second row for equal-variance contributions. [Arithmetic checks](../recalibration/check_maths.py)
cover both rows.

---

## 7. Where the advantage ends

Three limits are already stated. Between two networks with the same wiring the difference is a constant factor
(Theorem 14). There is no advantage over a table where the sum stays away from the extrema of ψ (Proposition 13).
Between filter and sigmoid the difference is a factor of about two (Theorem 17). Two more limits were found when a
use with many sensors was examined.

### Proposition 20 (many sensors read through few sums: the ratio of the energies does not grow with the sensors)

**In words.** When many sensors are read through a few sums to save conversions, the energy of the wiring and the
energy of reading every sensor in turn both grow in proportion to the number of sensors. Their ratio is a constant.

**Statement.** Let c be the energy of one conversion, t of one table reading and addition, e of one element for one
answer, v of turning one value into a frequency. Reading all D sensors in turn and computing costs D (c + t). The
wiring with m sums and K elements on a connection costs D m K e + D v + m c. Their ratio tends to
(c + t)/(m K e + v) for D far above m: a constant. The number of sensors cancels.

**Proof.** Divide both by D and let m c/D go to zero. ∎

**What it gives.** In this use the ratio of the two energies is a fixed number, above or below 1 according to the
circuit. It does not grow with the number of sensors, so the use gives no scaling argument.

### Proposition 21 (pooled sensing with the usual noise laws leaves no curve to learn)

**In words.** For pooled sensing with the usual noise laws (counts, Gaussian noise) the function to apply to each
reading before the sum is fixed by the noise law and is the same for every sensor. There is no curve to learn, and
weights suffice.

**Statement.** Let a hidden cause θ set the law of each sensor reading, the readings independent given θ, with laws
of the exponential kind, p_i(x | θ) = h_i(x) exp(η_i(θ) T(x) − A_i(θ)). Then for every θ the evidence is a straight
sum of one fixed function of the readings:

    log-likelihood(θ) = Σ_i η_i(θ) T(x_i) − Σ_i A_i(θ) + terms without θ.

T is set by the kind of noise (T(x) = x for counts and for Gaussian noise of known spread) and is the same for
every sensor. So the curve before the sum is known and shared, and weights suffice.

**Proof.** Take the logarithm of the product of the laws. ∎

**What it gives.** In this use the sum of single-input functions is there, but the function is known. A network that
learns curves adds nothing to a weighted sum of T(x).

*Where they come from.* 20 is arithmetic of ours. 21 is textbook statistics (sufficient statistics of exponential
families); its converse, that only such laws allow a fixed number of sums for any number of readings, is the
theorem of Pitman, Koopman and Darmois (1935–1936) [R19]. The three papers exist as listed; their content is
cited from memory: **to be read before it is cited.**

---

## 8. Statements that are in our notes and are not on the main line

Each is given with its state. The proofs are in the notes named and were not written out again here.

| Statement | State | Where |
|---|---|---|
| Product of k independent blocks, each predicted with relative error e after the best gain: the relative error of the product is √(1 − (1 − e²)^k) ≤ √k·e. Proof: E[(Πf − Πp)²] = 1 − 2Π(1 − e_i²) + Π(1 − e_i²), because E[p_i f_i] = E[p_i²] = 1 − e_i². | checked by derivation and by calculation | `~/Code/PhyKAN_notes/MatchedComparisons/SCALING.md` 1 |
| r groups whose references travel in the same sums: exact recovery needs 2r + 1 sums; r + 1 sums give any small error δ/2 through Y = t + δM, Z = δQ + (1 + δ)·mean(t²); with noise η on the sums the error is of order √η with r + 1 sums and of order η with 2r + 1. | the construction and its error: checked by derivation and by calculation (exponents 0.50 and 1.00). The two lower bounds: read, not certified | `.../SHARED_REFERENCE.md` |
| If the D curves of a layer, sampled on a grid, form a matrix of rank r, then r shared curves with straight fan-out draw them all; with fewer, the error is the sum of the squared singular values left out. | known: the best approximation of a matrix by one of lower rank, Eckart and Young (1936) [R20] | `.../EngineeringProblems/WiFi/MATH.md` |
| Share missed by any sum of h products a_i(x) b_i(z) of a product of k independent pair functions: at least 1 − h/2^k. | read | `.../INTERACTION_LIMIT.md`, last section |
| A controller of bounded-variation curves on E connections, with tolerance η_v at node v, can be replaced by a network of straight pieces with at most E + Σ_v H_v/η_v pieces, H_v = (Σ √V_e)². | read | `.../DECISION_SCALING.md` A |
| Number of readings needed to learn a sum of one-input curves does not grow as a power of D. | known: Stone (1985) [R21]; with an unknown function after one sum, Horowitz and Mammen (2007) [R22]; for networks, Schmidt-Hieber (2020) [R23] | `~/Code/PhyKAN_experiments/inputs_scaling/MATHS.md` 3.6 |
| A positive continuous response φ whose ratio between any two readings is unchanged when all readings shift by the same amount is an exponential, C·exp(αr). Proof: φ(r + b)/φ(r) does not depend on r, so the increments of log φ add, and a continuous function with that property is a straight line (the functional equation of Cauchy). | read; elementary | `.../EngineeringProblems/WiFi/MATH.md` |

---

## References

Every entry was checked on the web on 2 January 2027 against the publisher's record, the arXiv page or a review
database: authors, title, journal, volume, pages, year. Where a numbered result is quoted, the note after the
entry says from what the number was confirmed. "Not read" means the paper's own text could not be opened; the
statement taken from it is then flagged where it is used.

**Cited in a proof or for a statement**

[R1] H.-P. Beise, S. Dias Da Cruz, U. Schröder. On decision regions of narrow deep neural networks. *Neural
Networks* 140 (2021) 121–129. arXiv:1807.01194. *Remark 2 read in version 4 on arXiv; the numbering of the journal
version was not confirmed.*

[R2] E. W. Packel, J. F. Traub. Information-based complexity. *Nature* 328 (1987) 29–33.

[R3] R. O'Donnell. *Analysis of Boolean Functions.* Cambridge University Press, 2014. Also arXiv:2105.10386, with
the same numbering. *Propositions 11.30, 11.31 and 11.37 read in the arXiv edition.*

[R4] J. W. Siegel. Sharp lower bounds on the manifold widths of Sobolev and Besov spaces. *Journal of Complexity* 85
(2024) 101884. arXiv:2402.04407. *Propositions 1 and 2 and Lemma 1 read in version 4 on arXiv; the numbering of the
journal version was not confirmed. The width formula that it extends is due to A. B. Khodulev, A remark on the
Aleksandrov diameters of finite-dimensional sets, Functional Analysis and Its Applications 23 (1989) 165–167.*

[R5] K. Borsuk. Drei Sätze über die n-dimensionale euklidische Sphäre. *Fundamenta Mathematicae* 20 (1933) 177–190.
A textbook account: J. Matoušek, *Using the Borsuk–Ulam Theorem*, Springer, 2003.

[R6] A. Syed, A. Nambiar, J. W. Siegel. Embedding dimension lower bounds for universality of Deep Sets and Janossy
pooling. arXiv:2605.08377 (2026). *A preprint.*

[R7] E. Wagstaff, F. B. Fuchs, M. Engelcke, M. A. Osborne, I. Posner. Universal approximation of functions on sets.
*Journal of Machine Learning Research* 23 (151) (2022) 1–56.

[R8] S. P. Diliberto, E. G. Straus. On the approximation of a function of several variables by the sum of functions
of fewer variables. *Pacific Journal of Mathematics* 1 (1951) 195–210.

[R9] W. Hoeffding. A class of statistics with asymptotically normal distribution. *Annals of Mathematical
Statistics* 19 (1948) 293–325.

[R10] I. M. Sobol'. Sensitivity estimates for nonlinear mathematical models. *Mathematical Modeling and
Computational Experiment* 1 (1993) 407–414.

[R11] S. Janson. *Gaussian Hilbert Spaces.* Cambridge Tracts in Mathematics 129, Cambridge University Press, 1997.
*The book was not at hand: Theorem 4.9 (page 46) is the number under which two later papers cite this statement.*

[R12] W. Leontief. Introduction to a theory of the internal structure of functional relationships. *Econometrica*
15 (1947) 361–373. *Not read.*

[R13] G. Debreu. Topological methods in cardinal utility theory. In K. J. Arrow, S. Karlin, P. Suppes (eds.),
*Mathematical Methods in the Social Sciences, 1959*, Stanford University Press, 1960, pp. 16–26. *Not read.*

[R14] A. N. Kolmogorov. On the representation of continuous functions of many variables by superposition of
continuous functions of one variable and addition. *Doklady Akademii Nauk SSSR* 114 (1957) 953–956 (in Russian).

[R15] R. C. Buck. Approximate complexity and functional representation. *Journal of Mathematical Analysis and
Applications* 70 (1979) 280–298; and Nomographic functions are nowhere dense. *Proceedings of the American
Mathematical Society* 85 (1982) 195–199. *Not read; cited as in [R16].*

[R16] M. Goldenbaum, H. Boche, S. Stańczak. Nomographic functions: efficient computation in clustered Gaussian
sensor networks. *IEEE Transactions on Wireless Communications* 14 (2015) 2093–2105. arXiv:1310.7123. The earlier
paper of the same authors on sums formed by the radio channel: Harnessing interference for analog function
computation in wireless sensor networks. *IEEE Transactions on Signal Processing* 61 (2013) 4893–4906.

[R17] H. Mhaskar, Q. Liao, T. Poggio. When and why are deep networks better than shallow ones? *Proceedings of the
AAAI Conference on Artificial Intelligence* 31 (2017). *Theorem 2 was read there for the project's literature note.
For this page the same statement was confirmed as Theorem 2 of the companion review:* T. Poggio, H. Mhaskar,
L. Rosasco, B. Miranda, Q. Liao. Why and when can deep – but not shallow – networks avoid the curse of
dimensionality: a review. *International Journal of Automation and Computing* 14 (2017) 503–519. arXiv:1611.00740.

[R18] M. Telgarsky. Benefits of depth in neural networks. *29th Annual Conference on Learning Theory*, Proceedings
of Machine Learning Research 49 (2016) 1517–1539.

[R19] G. Darmois. Sur les lois de probabilité à estimation exhaustive. *Comptes Rendus de l'Académie des Sciences,
Paris* 200 (1935) 1265–1266. B. O. Koopman. On distributions admitting a sufficient statistic. *Transactions of
the American Mathematical Society* 39 (1936) 399–409. E. J. G. Pitman. Sufficient statistics and intrinsic
accuracy. *Proceedings of the Cambridge Philosophical Society* 32 (1936) 567–579. *Not read.*

[R20] C. Eckart, G. Young. The approximation of one matrix by another of lower rank. *Psychometrika* 1 (1936)
211–218.

[R21] C. J. Stone. Additive regression and other nonparametric models. *Annals of Statistics* 13 (1985) 689–705.

[R22] J. L. Horowitz, E. Mammen. Rate-optimal estimation for a general class of nonparametric regression models
with unknown link functions. *Annals of Statistics* 35 (2007) 2589–2619.

[R23] J. Schmidt-Hieber. Nonparametric regression using deep neural networks with ReLU activation function. *Annals
of Statistics* 48 (2020) 1875–1897.

**Related work, not used in a proof**

These papers ask nearby questions. A paper that claims the results of this folder has to be placed against them.

- Y. Ni, Y. Guo, J. Luo, W. Wu, L. Huang. Kolmogorov-Arnold networks: curse of dimensionality and structural bias.
  arXiv:2610.21480 (2026). It asks which part of the scaling comes from the structure and which from the
  architecture, for spline networks. The nearest published question to the one of this folder.
- Y. Wang, J. W. Siegel, Z. Liu, T. Y. Hou. On the expressiveness and spectral bias of KANs. International
  Conference on Learning Representations, 2025. arXiv:2410.01803. How spline networks and standard networks
  represent each other.
- Q. Gong, W. Kang, F. Fahroo. Approximation of compositional functions with ReLU neural networks. *Systems &
  Control Letters* 175 (2023) 105508. Size of a network of straight pieces for a function composed along a graph
  (compare Theorem 14).
- M. Kohler, A. Krzyżak. Nonparametric regression based on hierarchical interaction models. *IEEE Transactions on
  Information Theory* 63 (2017) 1620–1630. Learning from data when the target is built from functions of few
  variables (compare [R21] to [R23]).
- S. Limmer, J. Mohammadi, S. Stańczak. A simple algorithm for approximation by nomographic functions. *53rd Annual
  Allerton Conference on Communication, Control, and Computing*, 2015, pp. 453–458. arXiv:1504.05474. Fitting a
  function with one sum, and its relation to tables for each input.
