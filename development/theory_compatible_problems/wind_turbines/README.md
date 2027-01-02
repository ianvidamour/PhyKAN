# Ten wind turbines on one grid connection

A pilot. Each blade that passes the tower makes a dip in the power of its turbine. A battery adds the power that
cancels the sum of the dips. The input is the blade position of each turbine, and the answer is a sum of one curve per
turbine (Dolan and Lehn, IEEE Trans. Energy Conversion 21, 2006). Assumed: the speeds, a battery that follows at once,
steady wind.

**Result** (`pilot/results/`; six sets, one start; pulsation left, learned from reward). At 121 parameters: PhyKAN Q
0.8%, additive sigmoid 0.8%, standard sigmoid 46.6%, standard SiLU 45.3%. At 61 parameters the additive sigmoid leads
(4.4% against 15.6%). With an unpredictable part as strong as the pulsation, at 121 parameters, the PhyKAN leaves 1.1%
and the additive sigmoid 5.6%.

**What is missing.** More sets and starts. The engineering method, waves locked to each turbine, leaves 1.0% at 121
parameters on this turbine, and it solves a modern turbine, whose curves are smooth.
