#!/bin/bash
# Why the gauge wave fails in the specified gauge (harmonic slicing, no shift): the growth rate of the
# error against resolution, output every crossing time. A rate that converges with resolution is a
# growing mode of the equations; one that keeps rising with resolution is numerical.
cd "$(dirname "$0")/../../.."
for ko in 0.02 0; do for rho in 1 2 4 8; do
  out=benchmarks/results/investigate_gw/ko$ko; mkdir -p "$out"
  RAYON_NUM_THREADS=2 ./target/release/nr-run testbed gauge-wave-0.1 --rho "$rho" --t-end 40 --every 1 --ko "$ko" --kappa1 0 --gauge specified --out "$out" | grep "=="
done; done
echo "gauge-wave growth-rate scan finished"
