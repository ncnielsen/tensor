#!/bin/bash
# Roadmap 1f with Daverio et al.'s dissipation (sigma = 1): the A = 0.1 gauge wave in the puncture
# gauge (1+log, Gamma driver), Z4c and CCZ4, kappa1 = 0.02 (as the benchmark matrix), rho = 1, 2, to t = 1000.
cd "$(dirname "$0")/../../.."
for scheme in z4c ccz4; do for rho in 1 2; do
  RAYON_NUM_THREADS=2 ./target/release/nr-run testbed gauge-wave-0.1 --rho $rho --t-end 1000 --every 10 --ko 1 --kappa1 0.02 --gauge puncture --scheme $scheme --out benchmarks/results/investigate_1f/sigma1 | grep "=="
done; done
echo "1f sigma = 1 runs finished"
