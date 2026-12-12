#!/bin/bash
# The rest of the paper-settings matrix at rho = 2 (CCZ4) on the laptop; the rho = 4 runs moved to the
# GPU machine's processor (through nr-farm).
cd "$(dirname "$0")/../../.."
for t in "shifted-gauge-wave-0.1 1" "shifted-gauge-wave-0.01 1" "gowdy-expanding 0.05"; do echo "$t"; done | RAYON_NUM_THREADS=2 xargs -P 2 -L 1 sh -c '
  out=benchmarks/results/testbeds/paper_settings/ccz4; mkdir -p "$out"
  ./target/release/nr-run testbed $0 --rho 2 --t-end 1000 --every 10 --ko $1 --kappa1 1 --gauge specified --scheme ccz4 --out "$out" | grep "=="'
echo "paper-settings rho = 2 rest finished"
