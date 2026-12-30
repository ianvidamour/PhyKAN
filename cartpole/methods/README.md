# CartPole methods

The [comparison protocol](methods.pdf) describes the CartPole study: the method, the task, the training and every
network compared, with the three critics.

PhyKAN is used with two filters. The corner filter, the original one, trains the gain and the two cutoff frequencies.
The Q filter ("PhyKAN Q" in the [table of networks](../setups.py)) trains the signed peak amplitude, the centre
frequency and the sharpness. The [shared derivation](../../common/FILTER_PARAMETERISATION.md)
explains the relation between the filters and why the original cascade is limited to $Q\leq 0.5$.
