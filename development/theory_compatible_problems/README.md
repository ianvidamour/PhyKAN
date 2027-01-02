# Theory-compatible problems

Further examples for the theory, not finished. The theory says: where the answer is built from one unknown curve per
input, a network with that wiring (the PhyKAN or the additive network) needs far fewer parameters or readings than a
standard network. Each problem here shows that lead in a simulation. That is their only role; one of them may become
a fourth main example. Each folder holds a pilot, with its code in `pilot/` as it was run.

| Problem | Inputs | Lead over the standard networks | Filter against sigmoid | A dedicated method | What is missing |
|---|---|---|---|---|---|
| `wind_turbines/`: steady power from ten turbines, learned from reward | 10 blade positions | 0.8% of the pulsation left against 45 to 47%, at 121 parameters | level at 121 (0.8% both); at 61 the additive network leads (4.4% against 15.6%) | waves locked to each turbine leave 1.0% at 121 and 12.4% at 61 (calculated) | more sets and starts (six sets, one start); a modern turbine has smooth curves, which the waves solve |
| `accelerator_cavities/`: radiation predicted from few readings | 16 cavity gradients | 0.075% missed against 7.0% at 200 readings; 0.012% against 0.047% at 5,880 | level; the additive network slightly ahead (0.069% and 0.007%) | the formula is ahead throughout (0.012% and 0.001%); a table per cavity is level up to 800 readings | the constants of the emission law read again in a source; more than three simulated stretches |
| `microscope_focus/`: a focus restored after a drift | 8 phase segments | 70.0% of the signal restored against 65.9% (SiLU) and 64.0% (sigmoid), with 24 dim exposures | the additive network was not run | the gradient from paired probes is ahead (72.2%) | the additive network; the signal is not a plain sum, so the PhyKAN has hidden units |

A table that wins on a small problem does not rule the problem out: a table grows with the number of inputs.
