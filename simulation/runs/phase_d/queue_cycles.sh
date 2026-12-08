#!/bin/bash
# Phase D queue 2: K = 3 and K = 2 turns, circular polarisation (K = 1, both signs).
# Waits for the confirmation ladders to finish, then runs; resumable (same command).
cd ~/git/tensor
R=simulation/runs/phase_d
while pgrep -f "phase_d .*_eps1e-1.run" >/dev/null && ! pgrep -f "phase_d .*k3_linear" >/dev/null; do sleep 60; done
exec env RAYON_NUM_THREADS=16 ./target-gpu/release/examples/phase_d $R/k3_linear.run $R/k3_eps1e-6.run $R/k3_eps2e-3.run $R/k3_eps1e-2.run $R/k3_eps3e-2.run $R/k3_eps1e-1.run $R/k2_linear.run $R/k2_eps1e-6.run $R/k2_eps2e-3.run $R/k2_eps1e-2.run $R/k2_eps3e-2.run $R/k2_eps1e-1.run $R/cp1_linear.run $R/cp1_eps1e-6.run $R/cp1_eps2e-3.run $R/cp1_eps1e-2.run $R/cp1_eps3e-2.run $R/cp1_eps1e-1.run $R/cm1_linear.run $R/cm1_eps1e-6.run $R/cm1_eps2e-3.run $R/cm1_eps1e-2.run $R/cm1_eps3e-2.run $R/cm1_eps1e-1.run
