#!/bin/bash
# Roadmap 1f, second part: the Gamma driver with coefficient 1 (as Cao & Hilditch 2012), gauge wave A = 0.1,
# dissipation 0.02 and 0.1, rho = 1 and 2, to t = 600 (compare with run.sh's coefficient-3/4 results).
cd "$(dirname "$0")/../../.."
for ko in 0.02 0.1; do for rho in 1 2; do echo "$ko $rho"; done; done | RAYON_NUM_THREADS=2 xargs -P 1 -L 1 sh -c '
  out=benchmarks/results/investigate_1f/puncture-ch_ko$0; mkdir -p "$out"
  ./target/release/nr-run testbed gauge-wave-0.1 --rho "$1" --t-end 600 --every 10 --ko "$0" --kappa1 0.02 --gauge puncture-ch --out "$out" | grep "=="'
echo "1f coefficient-1 scans finished"
