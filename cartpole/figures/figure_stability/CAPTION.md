# Is the result stable?

**a**, The result as stored: per training budget, the percentage of the 450 final networks that never drop the pole from any of the 100 test starts in 100 s (as in figure_budget, panel b).

**b**, The same 450 networks per point, with the same weights, tested from 100 new starting positions (test seed 2,000,000 in place of 1,000,000). Nothing is retrained; only the test changes.

**c**, The whole method run again with new runs: the learning rate is picked again with 25 new networks per rate, then 450 new networks are trained at the chosen rate and tested from the original 100 starts. No network is shared with a or b (run numbers start at 75,000 in place of 50,000).

**d**, The learning rate the method chose at each budget, first repeat (filled) and second repeat (open), one band per setup. Grey lines in a band are the rates 0.001, 0.003, 0.01, 0.03, 0.1 (and any other rate that was chosen), from bottom to top.

Bars in a–c: 95% Wilson intervals; points are shifted slightly sideways so the bars do not overlap. The teal number above a budget counts the SiLU setups that PhyKAN fixed has significantly more no-drop networks than: Fisher's exact test on the no-drop counts, two-sided, Holm-corrected over the 18 comparisons of that panel (3 SiLU setups × 6 budgets), p < 0.05.

Data: cartpole/results/budget/results450.json (a), new_test_starts.json (b, made by cartpole/checks/new_test_starts.py), results450_repeat2.json (c, made by `python cartpole/analysis/budget450.py --repeat 2`). make_figure.py recomputes every Fisher-Holm p-value and checks it against these files; the plotted numbers are written to extracted_data/plotted.tsv.
