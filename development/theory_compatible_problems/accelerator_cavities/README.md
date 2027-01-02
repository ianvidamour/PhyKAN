# Radiation from the cavities of a superconducting accelerator

A pilot. Sixteen cavities stand beside one detector. Above its onset a cavity emits electrons, and the detector reads
the radiation of all. The input is the gradient of each cavity, and the output is the dose. The simulation is built
from published numbers (Goldenberg et al., arXiv 2411.07018); the accelerator's data are not public.

**Result** (`pilot/results/`; three simulated stretches; share missed, in percent, at 200, 800 and 5,880 readings).
PhyKAN 0.075, 0.022, 0.012. Additive network 0.069, 0.016, 0.007. Standard network of the same size 7.0, 0.11, 0.047.
The formula of the emission is ahead throughout (0.012, 0.004, 0.001), and a table for each cavity is level up to 800
readings and ahead at 5,880. Where cavities act on each other (version "energy"), a standard network of the same size
is ahead at 800 readings.

**What is missing.** The constants of the emission law were written from memory and must be read again in a source.
Only three stretches. Version "energy" was stopped before 5,880 readings.
The stored tables print without training: `python networks.py report` and `python simple.py report`, from `pilot/`.
