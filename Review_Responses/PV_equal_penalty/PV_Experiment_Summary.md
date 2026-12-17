# Photovoltaic control experiments

## Parameter efficiency and architecture

The fixed-rate comparison uses a −1 voltage-boundary penalty for both models. Counts refer to the trainable actor parameters.

The historical 1,800-parameter PhyKAN averaged **91.8%** and the nearby 1,881-parameter two-layer MLP averaged **82.7%**, each across ten trained actors. The largest observed MLP mean was **94.2%** at 253,501 actor parameters. These figures describe the historical fixed-rate configurations.

At two filters per edge, the fixed-rate depth sweep gave different results at different actor budgets. At exactly **300 parameters**, the two-layer PhyKAN averaged **77.9%** and the one-layer model averaged **71.8%**. Around **600 parameters**, the one-layer model averaged **88.4%** at 600 and the two-layer model averaged **85.4%** at 624. Every mean uses ten scored actors.

[Historical PhyKAN scores](PV_KAN_scores.npy) · [−1 MLP scores](PV_MLP_Matched_Penalty_scores.npy) · [Architecture sweep](HPC_Data/Hyperparameter_Tuning/KANs/Architecture_Sweep)

![Fixed-rate scores by trainable actor parameter count for the historical comparison and the PhyKAN depth sweep](summary_figures/pv_penalty_architecture.png)

**Figure 1. Historical fixed-rate comparisons.** A shows PhyKAN and MLP trained under the −1 penalty. B shows the two scored PhyKAN depth sweeps with two filters per edge, with reference lines at 300 and 600 actor parameters. Points show the mean of ten trained actors per setting. Bands show one sample standard deviation across actors.

## Learning-rate selection changes the comparison

The initial follow-up grid crossed three actor rates and three critic rates, with three training seeds per pair. The adaptive searches revisited those same seeds and evaluation seeds. The highest selected PhyKAN mean was **93.0%** for the 1,800-parameter one-layer, six-filter model, up from **78.0%** at its grid baseline rates.

The one-layer MLP searches found selected means of **94.4%** at 61 parameters, **95.4%** at 601, and **86.9%** at 6,001. The 601-parameter MLP averaged 95.4% across three seeds, while the nearby 600-parameter one-layer, two-filter PhyKAN averaged **89.6%**. The MLP search scored 25 distinct rate pairs at this size and the PhyKAN search scored 12. These are means from the runs used to choose the rates. They show why the fixed-rate comparison alone gives an incomplete picture of parameter efficiency. The two-layer MLP search also raised its selected mean to **96.0%** at 1,007,001 actor parameters.

[PhyKAN trial records](HPC_Data/Hyperparameter_Tuning/KANs/Learning_Rate_Followups) · [One-layer MLP trial records](HPC_Data/Hyperparameter_Tuning/MLPs/1L/Learning_Rate) · [Two-layer MLP trial records](HPC_Data/Hyperparameter_Tuning/MLPs/2L/Learning_Rate_Followups)

![Baseline and selected learning-rate scores by actor parameter count, with the selected pair's three individual scores](summary_figures/pv_learning_rates.png)

**Figure 2. Learning-rate selection.** The square, diamond, and filled circle show the mean across three seeds at the baseline rates, the initial grid winner, and the final winner, respectively. The smaller points show the three individual scores for the final winner. Counts at right give the distinct rate pairs scored across the searches. The figure uses the scores that informed selection.

### Architecture sweep versus learning-rate optimisation

The architecture sweep varies width, depth, and filter count at fixed rates of 0.001 and 0.01. It has ten run labels per width and sets the evaluation seed from the run label. Its training script does not set the NumPy or PyTorch seed. Learning-rate optimisation varies the rates at width 20, explicitly seeds NumPy and PyTorch for training, and reuses training seeds 0–2 and evaluation seeds 1000–1002 for every rate pair. The planned parameter-budget stage uses the same optimisation runner with the selected rates, larger widths, and fresh seeds.

Both PhyKAN paths use the same −1 reward with the positive-power bonus check, replay sampling, actor–critic updates, and evaluation procedure. The archived sweep and optimisation bundles have byte-identical simulation and filter inputs. Their PhyKAN model code does differ numerically. The sweep archive computes the sigmoid with an explicit exponential, while the optimisation archive uses `torch.sigmoid`. The latter is also used by the current checkout for both paths.

I ran the current sweep and optimisation code at the same width, learning rates, training seeds, and evaluation seeds for 10 episodes. In all three checks across the one- and two-layer, two-filter architectures, the learned actor, critic, and target filter tensors matched exactly, as did the evaluation scores. Substituting the archived sweep sigmoid changed filter values and moved any of those short-run scores by at most **0.000008 percentage points**. This verifies the current update paths under the tested conditions. It does not determine the effect of the archived numerical difference over 2,000 episodes.

[Architecture sweep trainer](KAN_PV_Control_architecture_sweep.py) · [Optimisation runner](PV_LR_Tuning/pv_lr_models.py) · [Rate and budget job definitions](PV_LR_Tuning/run_pv_lr_followups.py) · [Matched-run check](HPC_Data/Hyperparameter_Tuning/Combined_Selection_Records/sweep_runner_check.json)

### Spread across PhyKAN runs

At 1,800 actor parameters, the ten historical PhyKAN scores ranged from **83.8% to 96.5%**, with a sample standard deviation of **4.5 percentage points**. In the learning-rate grid at the same nominal baseline rates, the three scores were **94.9%, 43.1%, and 96.0%**. The selected rates gave **88.8%, 95.0%, and 95.3%**. The higher selected mean came from seed 1 improving by 51.9 points while the other two scores fell. Seed 1 also had the lowest baseline score in each of the other three PhyKAN configurations. At the selected rates the 3,000-parameter PhyKAN still ranged from **66.8% to 93.6%**.

The historical runs already showed sizable spread at some smaller budgets. For example, the historical 180-parameter PhyKAN ranged from 49.4% to 90.2%. The historical and learning-rate runs share the power metric and nominal baseline rates, while their evaluation seeds and training seed protocols differ. The learning-rate runner also requires positive power for the improvement bonus. The selected pairs were chosen using the same three seeds shown here, so their narrower spread does not establish stability on fresh seeds.

As a check on the evaluation draws, I rescored three saved 600-parameter PhyKAN actors using each of the grid's three evaluation seeds. For a fixed actor the range was 0.24–1.36 percentage points, far smaller than the grid baseline spread. Evaluation seed 1001 did not consistently score lower on these actors. This check uses the two-filter checkpoints, and the saved tuning results do not allow the same reassessment of the low-scoring six-filter actor. [Evaluation-seed check](HPC_Data/Hyperparameter_Tuning/KANs/Architecture_Sweep/1L_2filt/evaluation_seed_check.json)

![Historical PhyKAN scores and paired baseline-to-selected learning-rate scores](summary_figures/pv_phykan_seed_spread.png)

**Figure 3. PhyKAN spread at width 20.** Grey points show the ten historical scores where available. Coloured lines pair each learning-rate grid seed at baseline and selected rates. Both points for a coloured seed use the same evaluation seed. All scores measure power relative to the sampled curve peak over 100 evaluation episodes.

[Figure generation script](plot_pv_experiment_summary.py)
