#!/bin/sh
# Compiles the trainer once per experiment, with that experiment's task.
# Linux: g++, for this processor; on processors with 512-bit vector instructions (AVX-512) loops use them
# (gcc's default is 256 bits). macOS: the C++ compiler found as c++ (Apple clang from the Command Line Tools, or another).
# Run from the package's top folder: sh common/fast_trainer/build.sh
set -eu
if [ "$(uname)" = "Darwin" ]; then CXX=${CXX:-c++}; ARCH=""; else CXX=${CXX:-g++}; ARCH="-march=native -mprefer-vector-width=512"; fi
for task in cartpole/cartpole.hpp; do
    name=$(dirname "$task")
    $CXX -std=c++17 -fPIC -shared -O3 -fno-math-errno -fno-strict-aliasing $ARCH \
        -include cmath -include "$task" common/fast_trainer/trainer.cpp -o "common/fast_trainer/trainer_$name.so"
done
