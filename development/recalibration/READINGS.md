# Can fewer readings suffice at the same output accuracy?

**Working proof for review.** This is a deliberately narrow comparison of two ways to build the
first layer. It does not use equal parameter counts. [Start with one sum](MATHS.md).

## The physical assumption

Only the first sums acquire unknown, fixed offsets. A reading gives the value of one such sum for
a known input, without noise. The calibration procedure can choose which sum to read next. It can
reuse all the readings and apply any subsequent correction. The input wiring stays fixed. At run time
the rest of the network sees only the first sums. There is no extra path from the original inputs.

    PhyKAN or additive network     xᵢ → curve p → one sum  → rest of network
    Standard network              xᵢ → weights → many sums → rest of network
                                                  ↑
                                      offsets and readings here

The standard network may have any number of layers and any later operations. Only direct readings of
first sums count as available calibration data, even if a first sum is itself the output. Neither
design can use later outputs for calibration. The guarantee is worst case, with a deterministic rule.

## The same task for both

Each of $D$ inputs lies between $-1$ and $1$. A peak $p$ has the same height at $x$ and $-x$ and
falls as the distance from zero increases. The desired output is the average height

$$
F(x)=\frac{1}{D}\sum_{i=1}^D p(x_i).
$$

**With curves before summation**, assume the circuit already realises this function. An offset
changes its reading to $F(x)+b$. One reference input reveals $b$. Subtract it. If an unknown
nonzero gain also changes, two different reference levels suffice.

**With linear sums first**, write these sums as $Wx+c$. Row $j$ has weights $w_{ji}$.
Allow any fixed offsets $b_j$ satisfying

$$
|b_j|\le t\sum_i |w_{ji}|.
$$

Here $t$ is a fraction of that sum's maximum excursion from its centre. The guarantee must hold
for every allowed offset and input. A fixed offset at the first circuit's sum can have any size
within its correction range.

## A two-input example of the obstruction

Suppose we read only the row that adds the inputs. It cannot detect a displacement of $+0.01$
in the first input and $-0.01$ in the second. In any other row the same displacement looks
exactly like a fixed offset. A chip with those offsets can therefore make the whole first layer
look as if the inputs had moved. The correct average peak height can change when the inputs move.

## The bound

Choose $a\ge0$ with $a+2t\le1$. The peak drops by $\Delta=p(a)-p(a+2t)$ over this interval.
For a standard network using at most $r<D$ scalar readings, some allowed case has absolute output error

$$
\boxed{\text{worst error}\ \ge\ \frac{\Delta}{2}\left(1-\frac rD\right).}
$$

**Why.** Readings can leave two different situations looking identical. If their correct answers
differ by 0.04, the same answer in both situations must miss by at least 0.02 in one of them.

1. Follow the calibration procedure on a chip with zero offsets. Keep the rows of $W$ it reads.
   Find a vector $v$ with $|v_i|\le t$ that gives zero on those rows, with at least $D-r$ entries
   equal to $+t$ or $-t$. The construction is below.
2. Consider offsets $+Wv$ on one chip and $-Wv$ on another. Both satisfy the stated bound by the
   triangle inequality. All rows read in step 1 have zero offset in both cases. The procedure therefore
   sees the same sequence of readings and chooses the same correction, even when it chooses rows adaptively.
3. Choose $x_i$ equal to $+a$ or $-a$ with the sign of $v_i$ (use $+a$ for zero). Give the first chip
   $x$ and the second chip $x+2v$. Both inputs are in range. **All** first sums now agree because
   $Wx+c+Wv=W(x+2v)+c-Wv$. The two chips must return the same answer.
4. On the second input, at least $D-r$ distances from zero rise from $a$ to $a+2t$. The other
   distances cannot decrease. The desired averages therefore differ by at least
   $\Delta(D-r)/D$. Half this gap proves the bound.

**Construction for step 1.** Start with $v=0$. While more than $r$ coordinates are free, the at
most $r$ row equations have a nonzero solution direction on those free coordinates. Move in that
direction until a coordinate reaches $+t$ or $-t$. Freeze it. Repeat. This is the box argument
of [Theorem 6](../theory/PROOFS.md) applied to the measured rows. Take $t>0$. At $t=0$ the bound is zero.

## Numbers to check

Use the [Q-filter formula](../../common/phykan.py#L64) with $Q=5$ and frequency ratio
$f/c=2^x$. Here $x$ is the log frequency ratio in octaves. This specifies a test function, independent
of the board's frequency encoder.

$$
p(x)=\frac{1}{\sqrt{1+25(2^x-2^{-x})^2}}.
$$

Take $D=16$, $a=0.10$, and $t=0.01$. These are illustrative assumptions. The drop is
$p(0.10)-p(0.12)=0.82166-0.76845\approx0.05321$.

- With nine readings the lower bound is $0.05321\times7/32\approx0.01164$.
- To guarantee an absolute error of at most 0.01, the standard network therefore needs **at least
  ten** readings. Ten need not suffice. The single peak sum needs **one** for an offset.
- With $t=0.001$ the drop is only 0.00535. The lower bound becomes uninformative at the same
  tolerance. It cannot establish an advantage at that drift level.

If a known increasing function $\psi$ follows the average, step 4 gives half the gap between
$\psi(p(a))$ and $\psi(p(a)-\Delta(1-r/D))$. Thus the argument also covers a hidden sum.

## What if the peaks also change?

Suppose the peak errors, averaged across inputs, give an extra error $e(x)$ in the sum.
Subtracting the observed error at a reference $x_0$ removes the offset and leaves
$e(x)-e(x_0)$. Thus if $|e(x)|\le0.005$ everywhere, one reading still guarantees error at most
0.01 for the average. This is an assumption about curve stability, separate from the offset size.
[The single-input checks](ERROR_LIMIT.md) give a way to bound the spread of this error on a grid.

## Where the comparison stops

The offsets in the proof can vary separately. One shared offset would be identified by one reading
in either architecture. A circuit that sums sigmoid currents before any drifting readout may have
the same benefit as the filter circuit. Arbitrary shifts of peaks, thresholds or cell responses
invalidate the one-reading guarantee. For example, a shifted peak gives different heights at $+a$
and $-a$ although the target is the same. These distinctions need physical evidence before using
the bound to compare chips. This is a worst-case argument about readings, with no claim of priority.
