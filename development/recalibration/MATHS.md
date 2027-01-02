# What can we fix by reading a sum?

**Working draft for review.** Start with one node. Assume the hardware stays fixed while we take
the readings. The same argument applies to initial calibration and later recalibration.

**Main result.** If the contributions add, we can check whether correcting the sum will meet a
given tolerance by [varying one input at a time](ERROR_LIMIT.md). This also works when the individual
curves have changed shape.

## 1. What can two readings recover?

Let $z$ be the sum we want and $u$ the sum the chip gives us. We can read and correct $u$ before
the next nonlinear operation. We know the intended $z$ for each reference input.

    inputs → contributions → sum u → correct gain and offset → next operation
                              ↑
                         read here

Suppose the chip multiplies the sum by a fixed number $a$ and adds a fixed number $b$.

$$
u = a z + b.
$$

For instance, when we ask for 0 and 2, suppose we read 1 and 4.

1. The chip's output changed by 3 when the intended sum changed by 2. The gain is $a=3/2$.
2. When we asked for zero we read 1. The offset is $b=1$.
3. For every subsequent reading we subtract 1 and divide by $3/2$.

**Proof.** For any two different reference sums, subtract the two equations to get
$a=(u_2-u_1)/(z_2-z_1)$. Then $b=u_1-a z_1$. Substitution gives $(u-b)/a=z$ whenever $a\ne0$.
One point alone allows infinitely many lines. If only the offset is unknown, one point suffices.

If every node obeys this rule, correct the first layer first. Its outputs are now right, so the next
layer receives the intended inputs. Repeat up to the output. This works for sigmoid networks too.
It assumes noiseless readings, access to the sums, sufficient adjustment range and unchanged activations.

## 2. What could defeat the correction?

Take two contributions $x$ and $y$. Both examples have a desired sum $z=x+y$.

| Change | Chip reading | Can one gain undo it? |
|---|---|---|
| Both gains rise by 10% | $1.1x+1.1y$ | Yes, divide by 1.1 |
| One rises by 10%, the other falls by 10% | $1.1x+0.9y$ | No, if the inputs can vary separately |

In the second row the inputs $(9/11,0)$ and $(0,1)$ give **the same chip reading**, 0.9.
The correct answers are $9/11$ and 1. A correction that sees only the reading cannot tell them
apart. It must miss by at least half the gap, $1/11$, in one case.

On $0\le x,y\le1$ the correction $(10u+1)/11$ reaches this limit. Substitute the chip reading
and subtract $x+y$. The error is $(1-2y)/11$, always between $-1/11$ and $1/11$.
Even unlimited reference measurements cannot beat this limit using the sum alone.

**An exact test for nonlinear connections.** Assume the target sum varies. Each input can be set
separately and contributes its own curve. One gain and offset recover the sum exactly if and only
if the measured curves satisfy

$$
\text{measured curve}_i=a\,\text{intended curve}_i+b_i .
$$

The nonzero gain $a$ must be the same for every curve. The offsets $b_i$ can differ.

**Proof.** If all gains are equal, add the curves. The offsets add to one constant. Conversely, suppose
$u=a z+b$ everywhere. Hold every input except one fixed. Subtract the readings for two values of
that input. Everything else cancels, so the change in the chip's curve must be $a$ times the intended
change. Repeat for each input. The same $a$ must work throughout. Apply this to the whole curve
from one input, including all filters or cells that draw it.

In practice, compare the change on the chip with each nonzero intended change. Two different
ratios rule out exact recovery in the noiseless case. [The error limit](ERROR_LIMIT.md) gives
the smallest worst error even when exact recovery fails.

## 3. When could PhyKAN need fewer readings?

There are two different comparisons.

- **Equal parameter budget.** In the [three-hidden-layer arm designs](../../robot_arm/models.py)
  at about 2,000 parameters, PhyKAN has 35 sums and a dense sigmoid network has 89. With an
  independently unknown gain and offset at each sum, the procedure above uses 70 and 178 scalar
  readings respectively. These are design counts. Accuracy at these widths is an open question.
  The previously reported 39 and 87 sums refer to the [different layouts selected in the pilot](../../robot_arm/README.md).
- **Equal output accuracy.** [A worked example with a proof](READINGS.md) shows when even an
  optimally chosen subset of the standard network's sums can require more readings. The key assumption
  is that the drift occurs at the sums while the curves feeding them stay stable.

The first comparison also applies to additive sigmoids with the same wiring. Neither comparison
establishes an energy saving, a longer time between calibrations or an advantage over additive sigmoids.
Several sums can be read in parallel on the same reference input.

## 4. What does the repository actually do?

[CartPole](../../hardware_transfer/transfer.py#L241) uses 400 reference states. It fits the line from
the intended sum to the reading and inverts it. The best fit in the reverse direction gives a different
answer when the points scatter. [Proposition 19](../theory/PROOFS.md#proposition-19-what-a-gain-and-an-offset-can-recover)
derives both **mean squared** errors. The [saved test](../../hardware_transfer/chip_errors.py)
introduces static component errors. It does not measure how often a chip needs recalibration.

For a [memristor pair](../memristor/calibration/README.md), multiplying both currents by the same
factor multiplies their difference by that factor. If this holds across all pairs feeding a sum, the
gain correction works if the other terms also scale or are compensated. A change in the bend of
a current curve can break it. Fitting an extra line in the input of **each connection** requires
additional controls. Count those separately.

[Check the arithmetic](check_maths.py) · [Derivations for the two fits and the node count](../theory/PROOFS.md#6-recalibration-under-development)
