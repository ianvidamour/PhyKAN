#!/bin/sh
# Makes zips/hardware_transfer.zip: the trained networks that the scripts of this folder read.
# Networks 1 to 20 of each of the six repeats, largest critic, longest training; both filters; 13, 16 and 19 parameters.
# Run, from the main folder of the repository:   sh hardware_transfer/make_zip.sh
set -eu
cd "$(dirname "$0")/.."
N=cartpole/results/networks
out=zips/hardware_transfer.zip
rm -f "$out"
for network in parameters_13/phykan_fixed_4-1     parameters_13/phykan_q_fixed_4-1 \
               parameters_16/phykan_fixed_4-1-1   parameters_16/phykan_q_fixed_4-1-1 \
               parameters_19/phykan_fixed_4-1-1-1 parameters_19/phykan_q_fixed_4-1-1-1; do
    find "$N/$network"/critic_64/repeat_[1-6]/budget_350000/test -name 'net000[1-9].npz' -o -name 'net001[0-9].npz' -o -name 'net0020.npz'
done | LC_ALL=C sort | zip -q -X -@ "$out"
echo "$out: $(unzip -Z1 "$out" | wc -l | tr -d ' ') files"
# its line in the list of checksums
cd zips
grep -v ' hardware_transfer.zip$' SHA256SUMS > SHA256SUMS.new || true
shasum -a 256 hardware_transfer.zip >> SHA256SUMS.new
LC_ALL=C sort -k 2 SHA256SUMS.new > SHA256SUMS
rm SHA256SUMS.new
