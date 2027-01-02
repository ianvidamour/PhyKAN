# How much error will remain after correcting one sum?

**Working proof.** We need the smallest possible **worst absolute error**. This is useful when
even one large error matters. The [average squared error](../theory/PROOFS.md#proposition-19-what-a-gain-and-an-offset-can-recover)
answers a different question.

## First fix the gain

Let $z$ be the intended sum and $u$ the chip reading. We will use $ku+b$ to estimate $z$.
Choose a trial gain $k$. Before setting the offset $b$, the error is $e=ku-z$.

Suppose its smallest value is $-2$ and its largest is $+6$. An offset of $-2$ moves the ends
to $-4$ and $+4$. No offset can shrink the gap of 8. **The best worst error is half the gap.**

In general, if the smallest and largest errors are $m$ and $M$, the best offset is
$-(M+m)/2$. The error left is $(M-m)/2$.

## How to find the gap without testing every combination

Assume both the intended node and the chip add contributions, one curve per input. A contribution
can contain many filters, sigmoids or cells. Assume we can set the inputs independently over the
ranges being checked. Take noiseless readings with fixed drift.

1. Read the sum once at a chosen reference input. Call the error there $e_0$.
2. Move input 1 alone. Record the smallest and largest **changes** from $e_0$. Repeat for each
   input, always returning the others to their reference values. Call these changes $l_i,h_i$.
3. The smallest possible error is $m=e_0+\sum_i l_i$. The largest is $M=e_0+\sum_i h_i$.

**Proof of step 3.** Changing input 1 adds exactly the same change whether input 2 is at its
reference or elsewhere. So all the changes add. To attain the largest total, put each input at
the value that gives its largest change. Do the same for the smallest. This proves both equalities.

For instance, if the two sweeps give changes spanning 0.06 and 0.02, their total gap is 0.08.
At this gain the best offset leaves a worst error of 0.04.

## Now choose the gain

The readings $u$ and targets $z$ are already stored. We can try any gain without another chip reading.
The exact limit over the allowed gains is

$$
\boxed{\text{smallest worst error}
=\frac12\min_k \sum_i \big(h_i(k)-l_i(k)\big).}
$$

For a finite grid, each gap is the largest difference between two straight lines in $k$.
It is convex, so the remaining search is one-dimensional and convex. For discrete gains evaluate
the allowed values. If the offset has limits or rounding, use the allowed value nearest the midpoint
correction and recompute the worst of the two endpoints.

**Decision.** If this minimum exceeds the allowed error, no gain and offset on this sum can meet
the tolerance over the tested inputs. More accurate estimation of those same two numbers cannot help.

**A check on the assumption.** Change two inputs separately and then together. For additive hardware
the change when both move must equal the sum of the two separate changes. A discrepancy beyond
measurement uncertainty rules out the simple model. A few agreements cannot prove it everywhere.

## What the reading count means

With $D$ inputs and $n$ levels each, one reference and $D(n-1)$ further scalar readings suffice.
For 16 inputs at nine levels this is **129 readings** for the exact worst error over $9^{16}$ combinations.
This is a sufficient count for checking a sum. A dense linear sum has the same property and can
often be checked just at the endpoints. This count establishes no advantage over sigmoid hardware.

- **Ideal memristor ramps.** If the two sets of curves are piecewise linear, check the endpoints
  and every bend of either curve. Between bends the error is linear, so this also covers the continuous
  range. With the eight fixed levels in the [ideal model](../memristor/calibration/writing_in_order.py),
  the exact inputs are $0,1/8,\ldots,1$. The script rounds to a 400-point grid. Those nearby samples
  do not give an exact guarantee at the bends.
- **Smooth filters and real cells.** The result holds on the grid. Extending it between samples
  requires a bound on variation or more measurements. Read noise also needs a margin.
- **Later layers.** If only some combinations are reachable, the full-box result is an upper bound
  on the reachable error. If the circuit couples inputs, the proof of step 3 fails. This is a test of
  one sum. Closed-loop performance still requires a separate test.
