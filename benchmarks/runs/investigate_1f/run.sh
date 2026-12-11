#!/bin/bash
# Roadmap 1f: why does the A = 0.1 gauge wave in the puncture gauge diverge, more at higher resolution?
# Vary the Gamma-driver coefficient (3/4 vs 1/alpha^2) and the dissipation (0.02 vs 0.1); rho = 1, 2; t = 600.
cd "$(dirname "$0")/../../.."
for g in puncture puncture-ch; do for ko in 0.02 0.1; do for rho in 1 2; do
  echo "$g $ko $rho"
done; done; done | RAYON_NUM_THREADS=2 xargs -P 2 -L 1 sh -c '
  out=benchmarks/results/investigate_1f/$0_ko$1; mkdir -p "$out"
  ./target/release/nr-run testbed gauge-wave-0.1 --rho "$2" --t-end 600 --every 10 --ko "$1" --kappa1 0.02 --gauge "$0" --out "$out" | grep "=="'
echo "1f scans finished"
