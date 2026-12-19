# PV PhyKAN: learning-rate grid and dependent width sweep

This extends the measured five-point width-20 sweep to its full local 3×3 actor/critic learning-rate neighbourhood. Only the four missing corners are trained, with seeds 0–2, 2,000 episodes, one hidden layer with six filters per edge, critic/target critic action divided by ten, and the −1 voltage boundary penalty. The original files are not modified. Endpoint comparisons use the same 256-draw primary and secondary scoring banks as the five-point experiment. Both banks sample the simulator's training curve pool; they are not independently held-out curves.

The winner is the highest mean across the three repeats on the primary scoring bank. After all nine cells are measured and the heatmap is saved, a dependent sweep automatically trains widths 2–10, 12, 15 and 20 at the winning rates. There are ten fresh training seeds per width (10–19, shared across widths), 120 runs total. Other settings are unchanged. The sweep records both common-bank endpoint scores and original-protocol scores separately.

`status.json` tracks the current phase. `heatmap_winner.json` records the winning pair. `width_summary.csv` and `width_endpoints.csv` are produced after all width runs are scored.
