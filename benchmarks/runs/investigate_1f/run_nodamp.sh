#!/bin/bash
# Roadmap 1f, third part: as Cao & Hilditch 2012, without constraint damping (kappa1 = 0), Gamma driver
# coefficient 1, gauge wave A = 0.1, rho = 1, dissipation 0.02 and 0.1, to t = 600.
cd "$(dirname "$0")/../../.."
for ko in 0.02 0.1; do
  out=benchmarks/results/investigate_1f/puncture-ch_nodamp_ko$ko; mkdir -p "$out"
  RAYON_NUM_THREADS=2 ./target/release/nr-run testbed gauge-wave-0.1 --rho 1 --t-end 600 --every 10 --ko "$ko" --kappa1 0 --gauge puncture-ch --out "$out" | grep "=="
done
echo "1f no-damping scans finished"
