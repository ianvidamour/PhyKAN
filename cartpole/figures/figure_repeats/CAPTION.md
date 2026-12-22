# The two repeats compared, setup by setup

One panel per setup. Per training budget, the percentage of the 450 final networks with no drop (100 starts, 100 s each), in the first repeat (filled) and the second repeat (open, new runs, rate picked again). Bars: 95% Wilson intervals. Above a budget where the two repeats chose different learning rates, the two rates are written (first repeat above, second below); they are bold where the two no-drop counts differ significantly: Fisher's exact test, two-sided, Holm-corrected over the 24 pairs (4 setups × 6 budgets), p < 0.05.

Data: cartpole/results/budget/analysis/silu_repeat1_vs_2.json, made by `python cartpole/analysis/repeats.py` from silu_repeat1.json and silu_repeat2.json. make_figure.py recomputes the Holm p-values and checks them against that file; the plotted numbers are in extracted_data/plotted.tsv.
