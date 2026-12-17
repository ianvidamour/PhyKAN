# Continuous CartPole DDPG review

## ReLU and SiLU baselines

The review started by asking whether a smooth activation would improve the MLP baseline. In the recent DDPG comparison, SiLU improved the peak smoothed training duration at several widths. At width 40, for example, the ten-run mean rose from 452.6 with ReLU to 497.2 with SiLU, and the population SD fell from 135.0 to 3.2. ReLU had the higher mean at four of the ten widths. The result supports an advantage for SiLU at some settings and motivates tuning both activations. [Activation comparison](figures/ddpg_cartpole_relu_vs_silu.csv)

![DDPG comparison of recent ReLU and SiLU MLPs across ten actor sizes](figures/ddpg_cartpole_relu_vs_silu.png)

**Figure 1.** Ten DDPG training runs per activation at each width. Points show individual peak smoothed episode lengths, lines show means, and bands show one population SD. [Figure data](figures/ddpg_cartpole_relu_vs_silu.csv)

## Actor size and learning-rate tuning

The next question was whether the MLP baseline needed substantially more actor parameters than six-filter PhyKAN once its learning rates were tuned. The team recalled a negligible gap after tuning. The present archive does not establish the actor sizes behind that comparison. The parent CartPole data supply the historical three-layer, six-filter curve. The review folder also contains a separate two-layer, six-filter learning-rate grid with actor and critic checkpoints, and the recent fixed-rate ReLU and SiLU sweeps. The original selected MLP rates and grid trial-length arrays have not been recovered. The replacement grid is incomplete. It uses the existing three anchor widths, 20, 100, and 250, and ten repeats per actor/critic rate pair. [Historical scaling results](figures/ddpg_cartpole_parameter_scaling.csv) · [Rerun protocol](Hyperparameter%20Tuning/run_mlp_ddpg_review_grid.py) · [Rerun log](Hyperparameter%20Tuning/MLPs/DDPG/review_grid.log)

![DDPG parameter scaling for the archived six-filter and two-filter PhyKAN runs and the historical and recent MLP baselines](figures/ddpg_cartpole_parameter_scaling.png)

**Figure 2.** Available DDPG width sweeps by actor parameter count. Curves show means and bands show one population SD. The historical ReLU series uses 20 runs per width, and the other series use ten. The tuned MLP comparison remains pending. [Figure data](figures/ddpg_cartpole_parameter_scaling.csv)

## Reducing the filters per edge

The two-filter run is promising on its own terms. At width 10 the three-layer actor used 1,500 trainable parameters and every repeat had a peak smoothed training duration within one transition of the recorded cap. Width 8 averaged 498.8 with 1,008 parameters, while width 9 was less consistent. This result is sensitive to width and uses a training metric. [DDPG scaling results](figures/ddpg_cartpole_parameter_scaling.csv)

![Individual DDPG training runs for two-filter PhyKAN, showing ten of ten near the cap at width ten](figures/ddpg_two_filter_repeats.png)

**Figure 3.** Two-filter DDPG runs. Dots show individual runs and solid bars show the mean for each width. Counts use a smoothed peak of at least 498, within one transition of the legacy cap of 499. [Plotting script](plot_cartpole_review_details.py) · [Run arrays](PhyKAN_2filt/DDPG_Results/)

## Near-cap criterion and supplementary runs

The DDPG plots measure each run's maximum episode length after exponential smoothing with `alpha = 0.1`. Legacy outputs record the 500-transition ceiling as 499. For the new MLP grids, a run reaches the near-cap target when its smoothed peak is at least 499 on the 500-transition scale. The review question calls for that standard across repeats, so the rate table records how many of the ten runs pass and gives the minimum and mean peak. Rates are ranked by pass count, then minimum peak, then mean peak. A selected pair qualifies for the target only if all ten runs pass. [Grid summary](Hyperparameter%20Tuning/MLPs/DDPG/review_grid_summary.csv) · [Selected rates](Hyperparameter%20Tuning/MLPs/DDPG/review_selected_rates.csv)

**Supplementary experiment still to run.** The grid studies evaluated only the small, medium, and large anchor sizes. Use the selected actor and critic learning rates to run intervening widths and fill in the scaling curves. Specify the mapping from each intermediate width to its anchor rates before running it. A width between anchors tests whether the chosen rates transfer.
