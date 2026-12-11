#!/bin/bash
# Roadmap 1g, decisive test: the A = 0.1 gauge wave in the specified gauge with damped CCZ4 (kappa1 = 1, as
# Daverio et al.'s kappa = 1/L), to t = 1000, rho = 1 and 2; Z4c crashes at t ~ 20-30.
cd "$(dirname "$0")/../../.."
for rho in 1 2; do
  RAYON_NUM_THREADS=2 ./target/release/nr-run testbed gauge-wave-0.1 --rho $rho --t-end 1000 --every 10 --ko 0.02 --kappa1 1 --gauge specified --scheme ccz4 --out benchmarks/results/ccz4 | grep "=="
done
echo "CCZ4 gauge-wave runs finished"
