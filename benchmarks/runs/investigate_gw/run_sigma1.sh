#!/bin/bash
# Roadmap 1g: the A = 0.1 gauge wave with Daverio et al.'s settings: KO sigma = 1 (same normalisation
# as ours), kappa = 1, C = 0.25, to t = 1000; damped CCZ4 (their only survivor) and damped Z4c.
cd "$(dirname "$0")/../../.."
for scheme in ccz4 z4c; do for rho in 1 2; do
  RAYON_NUM_THREADS=2 ./target/release/nr-run testbed gauge-wave-0.1 --rho $rho --t-end 1000 --every 10 --ko 1 --kappa1 1 --gauge specified --scheme $scheme --out benchmarks/results/ccz4/sigma1 | grep "=="
done; done
echo "sigma = 1 runs finished"
