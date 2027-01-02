# Restoring the focus of a two-photon microscope after a drift

A pilot. Eight segments set the phase of the light, and one detector reads the fluorescence. After a drift the focus
must be restored with few exposures. A network learns the signal as a function of the eight phases, and the correction
is computed from it. Everything is simulated; the numbers fit no real microscope.

**Result** (`pilot/tuned.txt`; 12 systems, three fluorescent points, 24 dim exposures; signal restored, higher is
better). PhyKAN with two hidden units 70.0%, standard SiLU 65.9%, standard sigmoid 64.0%. The PhyKAN is ahead of the
SiLU on all 12 systems. A method without a network, the gradient from paired probes, restores 72.2%.

**What is missing.** The additive network was not run. The signal is not a plain sum of one curve per input. As built,
the correction reduces to a small matrix, so no advantage in hardware follows.
