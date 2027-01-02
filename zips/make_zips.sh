#!/bin/sh
# Makes the data zips of the repository, in zips/, from the files on this computer (see zips/README.md).
#
#     sh zips/make_zips.sh
#
# Each zip holds paths from the top folder of the repository, so `unzip -n 'zips/*.zip'` run there puts every
# file in its place. Only the trained networks (.npz) go in: everything else is in git. obsolete/ is not packed.
set -eu
cd "$(dirname "$0")/.."
N=cartpole/results/networks

pack() {    # pack <name> <folder>...: every .npz under the folders, in a fixed order
    name=$1
    shift
    out=zips/$name.zip
    rm -f "$out" "$out.part"
    find "$@" -type f -name '*.npz' | LC_ALL=C sort | zip -q -0 -X -@ "$out.part"
    mv "$out.part" "$out"
    echo "$name.zip: $(unzip -Z1 "$out" | wc -l | tr -d ' ') files"
}

# CartPole: one zip per network, with its three critics and six repeats, e.g. cartpole_parameters_19_phykan_fixed_4-1-1-1
for network in "$N"/parameters_*/*; do
    pack "cartpole_$(basename "$(dirname "$network")")_$(basename "$network")" "$network"
done
# Regression
pack regression                regression/results
# Fourier
pack fourier_choose            fourier/results/choose
pack fourier_measure           fourier/results/measure
pack fourier_reparametrization fourier/reparametrization/results
# Under development
pack memristor                 development/memristor
pack theory_compatible_problems development/theory_compatible_problems

cd zips
shasum -a 256 *.zip > SHA256SUMS
echo "zips/SHA256SUMS written"
