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
Then the figures rebuild from the networks, for example `python cartpole/figures/figure_budgets/extract_data.py`.
That script stops with the name of the first missing file if anything is missing.

You need only the zips of what you want to rerun: the figures, tables and statistics in git do not need any of them.

## The zips

| Zip | What it holds | Unpacks into |
|---|---|---|
| `cartpole_parameters_<count>_<network>.zip` | One CartPole network, one zip each | `cartpole/results/networks/parameters_<count>/<network>/` |
| `regression.zip` | Regression: every training run | `regression/results/networks/` |
| `fourier_choose.zip` | Fourier, stage one: every training run | `fourier/results/choose/` |
| `fourier_measure.zip` | Fourier, stage two: every training run | `fourier/results/measure/` |
| `fourier_reparametrization.zip` | Fourier: the comparison of the original, restricted and full Q filters | `fourier/reparametrization/results/` |
| `hardware_transfer.zip` | The 720 CartPole networks that `hardware_transfer/` reads (made by `hardware_transfer/make_zip.sh`) | `cartpole/results/networks/` |
| `memristor.zip` | Memristor study, under development: every training run | `development/memristor/` |
| `theory_compatible_problems.zip` | Microscope focus, a pilot: its stored networks and data | `development/theory_compatible_problems/` |

The name of a CartPole zip gives the number of parameters, the unit, the normalisation and the shape. For example,
`cartpole_parameters_19_phykan_fixed_4-1-1-1.zip` holds the PhyKAN with the corner filter, 19 parameters, the fixed
scale and the shape 4-1-1-1.

Each CartPole zip holds everything trained for that network, with every critic and all six repeats: the picking
networks of every rate (`tuning/`), the 450 final networks of every budget (`test/`) and the tie tests (`tie_test/`).
`SHA256SUMS` lists all the zips.

`obsolete/` folders are not packed.

## Making the zips again

    sh zips/make_zips.sh

It packs the `.npz` files on this computer, always in the same order, and writes `SHA256SUMS`. Commit the new
`SHA256SUMS` whenever the zips change, so that a copy can be checked against it.
