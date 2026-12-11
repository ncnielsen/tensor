#!/bin/sh
# Wait for the diagnostic runner (by PID, not by pattern), then run Gate B's multi-radius run.
cd /home/ncn/git/tensor
while kill -0 115336 2>/dev/null; do sleep 60; done
RAYON_NUM_THREADS=7 ./target/release/examples/phase_b baseline_radii b0 > simulation/results/phase_b/run_radii.log 2>&1
