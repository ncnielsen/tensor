#!/bin/bash
# The "Apples with Apples" testbeds to T = 1000, three configurations x four tests x rho = 1, 2, 4.
#   spec         the specified gauge, no dissipation, no constraint damping
#   spec_damped  the specified gauge, KO sigma = 0.02, kappa1 = 0.02
#   puncture     1+log + Gamma driver (eta = 2), sigma = 0.02, kappa1 = 0.02 (Cao & Hilditch 2012)
# Results: benchmarks/results/testbeds/<config>/<test>_<gauge>_rho<r>.csv (+ .provenance.txt).
# Usage (from the repository root): benchmarks/runs/testbeds/run_all.sh [parallel jobs, default 4]
set -u
cd "$(dirname "$0")/../../.."
cargo build -q --release -p nr-run || exit 1
P=${1:-4}
jobs=()
for rho in 4 2 1; do
  for cfg in "spec specified 0 0" "spec_damped specified 0.02 0.02" "puncture puncture 0.02 0.02"; do
    set -- $cfg
    for t in robust-stability linear-wave gauge-wave-0.01 gauge-wave-0.1; do
      jobs+=("$1 $2 $3 $4 $t $rho")
    done
    # the shifted gauge wave and Gowdy are defined with their own gauges: only in the specified gauge
    if [ "$2" = specified ]; then
      for t in shifted-gauge-wave-0.01 shifted-gauge-wave-0.1 gowdy-expanding gowdy-collapsing; do jobs+=("$1 $2 $3 $4 $t $rho"); done
    fi
  done
done
printf '%s\n' "${jobs[@]}" | RAYON_NUM_THREADS=2 xargs -P "$P" -L 1 sh -c '
  out=benchmarks/results/testbeds/$0; mkdir -p "$out"
  [ -f "$out/$4_$1_rho$5.csv" ] && { echo "skip $0 $4 rho$5 (done)"; exit 0; }
  ./target/release/nr-run testbed "$4" --rho "$5" --t-end 1000 --every 10 --ko "$2" --kappa1 "$3" --gauge "$1" --out "$out" | grep "=="'
echo "all testbeds finished"
