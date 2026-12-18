# How to tune a PhyKAN

**Start with a raw model, keep a small validation shortlist and give the best architectures a longer run.** In these experiments, spending the budget on an extra hidden layer helped the robot more than fine-tuning the output multiplier. For PV control the final actor sometimes lost much of the progress made earlier. Save intermediate checkpoints from the start.

Use the [executed study](PhyKAN_Optimisation.ipynb) for the measurements, the [refined smoothness summary](PhyKAN_Smoothness_Summary.ipynb) for the earlier counterexamples and the [study plan](Optimisation_Study/protocol.md) for the distinction between planned and exploratory runs. The grids below are starting points. The appropriate search depends on the task.

## 1. Decide what counts as success

- **Regression.** Set aside a test set before tuning. Make validation resemble use. If a robot must reach unseen combinations of angles, hold out combinations on validation too. Use a separate random split to measure interpolation. Track coordinate MSE and a high percentile of physical distance error.
- **Control.** Choose an operational metric, a fixed horizon and explicit constraint checks. For PV use average power relative to each curve's peak over 50 actions, plus the fraction of voltage proposals at or beyond a boundary. Compare policies on identical simulator draws. Reserve separate training seeds and evaluation draws for confirmation. Hold out entire curves if the requirement is transfer to new shading conditions.
- Use multiple starts. A practical screen is three paired seeds, followed by five or more fresh seeds for finalists. Report the worst run and the spread alongside the mean. More simulator starts cannot replace independent training runs.
- Keep a simple reference model. For new regression problems include a comparably tuned dense model, and an additive model if plausible. Section 11 of the refined summary shows an exponential target where output rescaling improved PhyKAN but the dense model still won all 24 comparisons.

## 2. Set the input and output units

Map bounded inputs using known physical limits. Pass values already in [0,1] directly to the continuous filter encoder. In this implementation the input frequency coefficients are 3.65 and 1.9. Record any clipping and track excursions outside the training range. Use training data alone for estimated transforms. Centre and standardise each regression output separately, then undo the transform before scoring. Keep these transforms with the model.

For an existing controller preserve its state and action conventions. The PV critic can use a rescaled action while the simulator still receives volts. Apply the same rescaling in critic training, target calculation and actor-gradient computation.

## 3. Choose how to spend the filter budget

With three parameters per filter, a dense stack with layer widths d₀…dₗ and fᵢ filters per edge uses **3 Σ dᵢ₋₁ dᵢ fᵢ** trainable parameters, excluding optional biases or learned output gains. A single hidden layer with h nodes, d inputs, q outputs and m/n filters per incoming/outgoing edge costs **3h(dm + qn)**.

- **Smooth additive scalar regression.** Start with one node and 10/20 filters and two nodes with 5/10. Both cost 210 parameters for five inputs. A single sum can work well when the separate coordinates contribute additively.
- **Interactions or multiple outputs.** Try two and four nodes first, then eight. Include a fixed-budget comparison where possible. In 5D, two nodes at 10/20 and four at 5/10 both cost 420 parameters. Reducing to one filter per edge to buy width can leave too little flexibility. A single hidden node forces all outputs to depend on a single summary.
- **Robot-like problems.** Start with six filters per edge, widths 4 and 8, one and two hidden layers. If validation keeps improving at width 8, add 12. A [6,12,12,3] model costs 4,536 parameters. The smaller [6,8,8,3] costs 2,448. Compare at the same training budget and record costs separately.
- **Screening order.** Test one hidden layer cheaply, then give the leading widths a second layer. Repeat the raw-versus-normalised comparison at the new depth. Selecting γ only on the shallow network can eliminate a strong deeper raw model.

**Robot starting configuration.** For the six-axis forward task at k = 0.05, try [6,12,12,3], six filters per edge, raw hidden sums, output ×1, Adam 0.01 and batches of 500. All five validation splits chose 8,000 updates, the limit tested. Plan a longer validation check. At that width and depth, mean test MSE was 0.000056 with raw sums versus 0.000123 at γ = 0.197. For a smaller budget, use [6,8,8,3] as a comparison.

## 4. Tune the hidden scale and output multiplier separately

First train with raw hidden sums and with **γ ≈ 0.197**. For the normalised option compute the mean and population variance of each node's incoming sum over the minibatch, with gradients through both. Apply the sigmoid to γ(z − mean) / (0.5√(variance + 10⁻⁵)). Leave the output sum unnormalised. At each checkpoint recalibrate layer by layer using training observations only. Freeze those statistics for prediction, including one-example calls.

- For smooth additive targets include **0.1**. With four nodes also try **0.05**. This last value improved clean four-node additive prediction by 8.12× but caused severe underfitting in the two-node model. These lower-scale findings are exploratory.
- For interactions retain raw and 0.197. Try **0.5 or 1** if the task is unlike the Fourier screen or the hidden range is restrictive. Neither larger scale won the planned Fourier selection. Both won some shallow robot splits. They relax the original sensitivity guarantee.
- Track the fraction of hidden values beyond ±0.881, separately from the fraction of output parameters transformed below 0.01 or above 0.99. If output parameters crowd their limits, try fixed multipliers **1, 2 and 4** during fitting, or allocate more filters to outgoing edges. Choose by validation error. Use [choose_scale](scale_selection.py) with `require_lower_saturation=False` for accuracy. Check physical range and noise amplification before increasing gain.

## 5. Tune optimisation and stop by validation

For continuous regression start with Adam at **0.01**, then try **0.003 and 0.03** on finalists. Use full batches for small designs like 256 samples, or start with minibatches of 500 for a 12,000-example robot set. Inspect 250, 500, 1,000, 2,000 and 4,000 updates. Extend to 6,000 and 8,000 if the boundary is winning. Keep the best checkpoint. If the wider or longer run still wins, report the search as budget-limited.

A small staged screen with three widths and four hidden options costs 12 fits per seed. Add two multipliers, two rates and one deeper fit for 17. If compute permits, carry the two best layouts forward and retune γ after changing depth. This costs more and reduces dependence on early choices.

## 6. Adapt the recipe for PV control

Start with the repository's one-hidden-layer, six-filter controller. Screen widths 4, 7, 12 and 20 before filling gaps. Use the existing −1 boundary penalty, discount 0.75 and target mixing coefficient 0.001 for comparability. For the action-scaled critic try actor Adam rates **0.0003, 0.001, 0.003** crossed with critic rates **0.001, 0.003, 0.01**. The archived width-20 grid selected **0.001 / 0.003**. Repeat rates at other widths if the budget permits. That grid was tuned at one width.

Save every 100 episodes to 2,000. Pick by mean power on common validation starts and evaluate on different starts. Inspect the distribution across independently trained actors. The six-filter width-20 winner fell from 93.19% in selection to 88.84% on other actors and starts. In a separate comparison, validation checkpointing recovered 3.50 percentage points on average. It did little for three of the five actors. No new actor training or hidden-scale intervention was tested in PV.

## 7. Diagnose remaining failures before expanding the search

- **Training and validation both high.** Try fitting a small clean subset. Check input range, output units, gradient magnitudes per layer and whether the best step is at the limit. Test raw sums, more output filters and additional hidden summaries one at a time.
- **Training improves while held-out combinations deteriorate.** Rebuild validation to include similar gaps. Compare narrower and wider layouts, use earlier checkpoints and test regularisation on the same split. No scale can supply missing information.
- **Saturation improves but accuracy does not.** Retain the better validation model. A hard cap can remove the diagnostic while worsening prediction.
- **Controller moves almost exclusively in one direction.** Compare critic rankings for forced ±2 V actions against simulated returns from the same states. Check action scaling, replay coverage and gradients. The [PV diagnostics](../PV_equal_penalty/PV_Seed_Diagnostics/README.md) found one critic preferred the beneficial positive action in only 3 of 182 qualifying states. Test a lower critic rate, action input divided by ten, or symmetric exploration in simulation before changing actor capacity.
- **One seed dominates the average.** Repeat on additional training seeds and check both early and final policies. If results remain unstable, prefer a smaller reliable model or retain the incumbent.

## 8. Lock and verify

Freeze the architecture, weights, input transforms, target centring and scale, hidden moments, output multiplier and chosen step together. Check that one-example and batched predictions agree. Re-evaluate in physical units on the untouched test set once. Report parameter count, training attempts, seed variability, high-percentile error and the strongest matched baseline. Treat discrete filter lookup, hardware noise and physical limits as a separate validation stage.

## Reproduce the study

From `Review_Responses/Smoothness_Checks`, open [PhyKAN_Optimisation.ipynb](PhyKAN_Optimisation.ipynb) to recompute comparisons from saved records. [Optimisation_Study](Optimisation_Study/) holds the runners, checkpoint parameters, selection results and [protocol](Optimisation_Study/protocol.md). The recorded environment used PyTorch 2.9.1+cu128 and an RTX 3060.

Run `python Optimisation_Study/check.py` to verify the underlying model, gradients, robot selections and restored predictions on CPU. The full reproduction commands below overwrite the generated results. Run in a copy if preserving the original measurements. GPU training requires the repository's existing data and utilities. The PV commands need the local six-filter and seed diagnostic archives.

```bash
cd Optimisation_Study
python gamma.py
python smaller.py
python analyse.py
python robot.py
python extend.py
python transfer.py
python pv.py
python pv_width.py
python pv_checkpoints.py
python check.py
```

In the CSVs, gamma zero bypasses hidden normalisation. The robot state files contain filters, training moments, output centre and standard deviation, and the chosen step indexed by run, width, depth, gamma, scale and learning rate. Use the round-trip CSV parser for exact keys as shown in [check.py](Optimisation_Study/check.py).
