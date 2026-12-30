# The data zips

The trained networks (`.npz` files) are too large for git. They travel as zip files, and this folder is where the
zips go. Git keeps this folder, this description, the list of checksums and the script that makes the zips, but
never the zips themselves (see `.gitignore`).

## Putting the data in place

1. Copy the zips into this folder, `zips/`.
2. Check that they arrived whole (from this folder; every line must say `OK`):

        cd zips
        shasum -a 256 -c SHA256SUMS
        cd ..

3. From the top folder of the repository, unpack them:

        unzip -n 'zips/*.zip'

Every path inside a zip starts at the top folder of the repository, so each file lands in its place.
`-n` never overwrites a file that is already there, so unpacking twice does no harm.
Then the figures rebuild from the networks, for example `python cartpole/figures/figure_main/extract_data.py`.
That script stops with the name of the first missing file if anything is missing.

You need only the zips of what you want to rerun: the figures, tables and statistics in git do not need any of them.

## The zips

| Zip | What it holds | Unpacks into |
|---|---|---|
| `cartpole_phykan_19.zip` | PhyKAN 19 parameters, corner filter: 28,775 networks | `cartpole/results/networks/repeat_*/standard_12deg_critic64/phykan/fixed_0.197/4-1-1-1/` |
| `cartpole_phykan_q_19.zip` | PhyKAN 19 parameters, Q filter: 28,450 | `…/phykan_q/fixed_0.197/4-1-1-1/` |
| `cartpole_silu_none_19.zip` | SiLU 19 parameters, no normalisation: 28,350 | `…/silu/no_normalisation/4-2-2-1/` |
| `cartpole_silu_fixed1_19.zip` | SiLU 19 parameters, fixed scale 1: 27,900 | `…/silu/fixed_1/4-2-2-1/` |
| `cartpole_silu_bn_23.zip` | SiLU 23 parameters, batch normalisation: 28,050 | `…/silu/batchnorm_from_1/4-2-2-1/` |
| `cartpole_phykan_16.zip` | PhyKAN 16 parameters, corner filter: 25,400 | `…/phykan/fixed_0.197_output_gain8/4-1-1/` |
| `cartpole_phykan_q_16.zip` | PhyKAN 16 parameters, Q filter: 25,450 | `…/phykan_q/fixed_0.197_output_gain8/4-1-1/` |
| `cartpole_silu_none_13.zip` | SiLU 13 parameters, no normalisation: 25,950 | `…/silu/no_normalisation/4-2-1/` |
| `cartpole_silu_fixed1_13.zip` | SiLU 13 parameters, fixed scale 1: 25,525 | `…/silu/fixed_1/4-2-1/` |
| `cartpole_silu_bn_15.zip` | SiLU 15 parameters, batch normalisation: 25,400 | `…/silu/batchnorm_from_1/4-2-1/` |
| `cartpole_relu_none_19.zip` | ReLU 19 parameters, no normalisation: 28,175 | `…/relu/no_normalisation/4-2-2-1/` |
| `cartpole_relu_fixed1_19.zip` | ReLU 19 parameters, fixed scale 1: 28,000 | `…/relu/fixed_1/4-2-2-1/` |
| `cartpole_relu_bn_23.zip` | ReLU 23 parameters, batch normalisation: 28,125 | `…/relu/batchnorm_from_1/4-2-2-1/` |
| `cartpole_sigmoid_none_19.zip` | Sigmoid 19 parameters, no normalisation: 29,725 | `…/sigmoid/no_normalisation/4-2-2-1/` |
| `cartpole_sigmoid_fixed0394_19.zip` | Sigmoid 19 parameters, fixed scale 0.394: 28,625 | `…/sigmoid/fixed_0.394/4-2-2-1/` |
| `cartpole_critic16_main.zip` | The five setups of the main comparison with the 16-unit critic, budgets 0 to 350k and 200k: 105,300 | `cartpole/results/networks/repeat_*/standard_12deg_critic16/` |
| `cartpole_critic16_small.zip` | The five smaller networks with the 16-unit critic, budgets 0 to 350k: 86,675 | `cartpole/results/networks/repeat_*/standard_12deg_critic16/` |
| `cartpole_critic8_main.zip` | The five setups of the main comparison with the 8-unit critic, budgets 0 to 350k: 86,825 | `cartpole/results/networks/repeat_*/standard_12deg_critic8/` |
| `cartpole_critic8_small.zip` | The five smaller networks with the 8-unit critic, budgets 0 to 350k: 87,125 | `cartpole/results/networks/repeat_*/standard_12deg_critic8/` |
| `cartpole_critic16_relu.zip` | The three ReLU setups with the 16-unit critic, budgets 0 to 350k: 51,700 | `cartpole/results/networks/repeat_*/standard_12deg_critic16/relu/` |
| `cartpole_critic8_relu.zip` | The three ReLU setups with the 8-unit critic, budgets 0 to 350k: 51,550 | `cartpole/results/networks/repeat_*/standard_12deg_critic8/relu/` |
| `fourier_choose.zip` | Fourier stage one, every training run: 459 | `fourier/results/choose/` |
| `fourier_measure.zip` | Fourier stage two, every training run: 123 | `fourier/results/measure/` |
| `fourier_reparametrization.zip` | The Fourier reparametrization pilot: 6 | `fourier/reparametrization/results/` |

Each CartPole zip holds all six repeats of one setup: the picking networks of every rate (`tuning/`), the 450
final networks of every budget (`test/`) and the tie tests (`tie_test/`). The main figure needs the first five
CartPole zips, the figure of the smaller networks the next five, the ReLU results the next three. Regression needs no zip: all its data is in git.
`obsolete/` folders are not packed.

## Making the zips again

    sh zips/make_zips.sh

It packs the `.npz` files on this computer, always in the same order, and writes `SHA256SUMS`. Commit the new
`SHA256SUMS` whenever the zips change, so that a copy can be checked against it.
