#!/bin/bash
# The benchmark matrix with the dissipation of Daverio, Dirian & Mitsou 2018 (sigma = 1 for the gauge
# waves, 0.05 for Gowdy; same normalisation as ours), damping kappa1 = 1, Courant 0.25, specified gauge,
# Z4c and CCZ4, to t = 1000. rho = 1 and 2 first, rho = 4 last. Two runs at a time, 2 threads each.
cd "$(dirname "$0")/../../.."
jobs() {
  for rhos in "1 2" "4"; do for rho in $rhos; do for scheme in z4c ccz4; do
    for t in gauge-wave-0.1 gauge-wave-0.01 shifted-gauge-wave-0.1 shifted-gauge-wave-0.01; do
      [ "$t" = gauge-wave-0.1 ] && [ "$rho" != 4 ] && continue   # rho 1, 2 done (ccz4/sigma1)
      echo "$t $rho $scheme 1"
    done
    echo "gowdy-expanding $rho $scheme 0.05"
  done; done; done
}
jobs | RAYON_NUM_THREADS=2 xargs -P 2 -L 1 sh -c '
  out=benchmarks/results/testbeds/paper_settings/$2; mkdir -p "$out"
  ./target/release/nr-run testbed $0 --rho $1 --t-end 1000 --every 10 --ko $3 --kappa1 1 --gauge specified --scheme $2 --out "$out" | grep "=="'
echo "paper-settings matrix finished"
