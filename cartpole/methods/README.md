# CartPole methods

The [comparison protocol](methods.pdf) describes the main CartPole study with the original PhyKAN filter.
It trains the gain and the two cutoff frequencies of each filter.

The separate `--setups q` option in the [CartPole configurations](../setups.py) trains signed peak amplitude,
centre frequency and sharpness instead. The [shared derivation](../../common/FILTER_PARAMETERISATION.md)
explains the relation between the filters and why the original cascade is limited to $Q\leq 0.5$.
