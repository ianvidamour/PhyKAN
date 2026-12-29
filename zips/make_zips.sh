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
setup() {   # the folders of one CartPole setup, all six repeats
    echo $N/repeat_*/standard_12deg_critic64/$1
}

# CartPole, main comparison
pack cartpole_phykan_19        $(setup phykan/fixed_0.197/4-1-1-1)
pack cartpole_phykan_q_19      $(setup phykan_q/fixed_0.197/4-1-1-1)
pack cartpole_silu_none_19     $(setup silu/no_normalisation/4-2-2-1)
pack cartpole_silu_fixed1_19   $(setup silu/fixed_1/4-2-2-1)
pack cartpole_silu_bn_23       $(setup silu/batchnorm_from_1/4-2-2-1)
# CartPole, the smaller networks
pack cartpole_phykan_16        $(setup phykan/fixed_0.197_output_gain8/4-1-1)
pack cartpole_phykan_q_16      $(setup phykan_q/fixed_0.197_output_gain8/4-1-1)
pack cartpole_silu_none_13     $(setup silu/no_normalisation/4-2-1)
pack cartpole_silu_fixed1_13   $(setup silu/fixed_1/4-2-1)
pack cartpole_silu_bn_15       $(setup silu/batchnorm_from_1/4-2-1)
# CartPole, ReLU (the setups of the main comparison with ReLU in place of SiLU)
pack cartpole_relu_none_19     $(setup relu/no_normalisation/4-2-2-1)
pack cartpole_relu_fixed1_19   $(setup relu/fixed_1/4-2-2-1)
pack cartpole_relu_bn_23       $(setup relu/batchnorm_from_1/4-2-2-1)
# CartPole, the 16-unit critic (budgets 0 to 350k, and 200k for the main comparison): the five setups of the main
# comparison, then the smaller networks
C16=$N/repeat_*/standard_12deg_critic16
pack cartpole_critic16_main    $C16/phykan/fixed_0.197/4-1-1-1 $C16/phykan_q/fixed_0.197/4-1-1-1 $C16/silu/*/4-2-2-1
pack cartpole_critic16_small   $C16/phykan*/fixed_0.197_output_gain8/4-1-1 $C16/silu/*/4-2-1
# CartPole, the 8-unit critic (budgets 0 to 350k): the five setups of the main comparison, then the smaller networks
C8=$N/repeat_*/standard_12deg_critic8
pack cartpole_critic8_main     $C8/phykan/fixed_0.197/4-1-1-1 $C8/phykan_q/fixed_0.197/4-1-1-1 $C8/silu/*/4-2-2-1
pack cartpole_critic8_small    $C8/phykan*/fixed_0.197_output_gain8/4-1-1 $C8/silu/*/4-2-1
# CartPole, ReLU with the smaller critics (the three ReLU setups, budgets 0 to 350k)
pack cartpole_critic16_relu    $C16/relu
pack cartpole_critic8_relu     $C8/relu
# Fourier
pack fourier_choose            fourier/results/choose
pack fourier_measure           fourier/results/measure
pack fourier_reparametrization fourier/reparametrization/results

cd zips
shasum -a 256 *.zip > SHA256SUMS
echo "zips/SHA256SUMS written"
