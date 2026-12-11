#!/bin/bash
# Phase D pump rate 2 (dt = 0.375, K = 3, h = 0.075) on the CPU with classical
# RK4, alongside the GPU queue (added 9 Dec). The GPU runs the same points with
# the low-storage RK (r2g_*), so points done by both cross-check the integrator.
# About 20 h per point; resumable (same command).
cd ~/git/tensor
R=studies/spacetime-pumping/runs/phase_d
exec 9>/tmp/phase_d_cpu_queue.lock
flock -n 9 || { echo "queue_rate2_cpu.sh: already running (lock held)"; exit 1; }
FILES="$R/r2c_linear.run $R/r2c_eps1e-6.run $R/r2c_eps3e-2.run $R/r2c_eps1e-2.run $R/r2c_eps2e-3.run $R/r2c_eps1e-1.run"
./target-gpu/release/examples/phase_d --check $FILES > /dev/null || { echo "queue_rate2_cpu.sh: run-file check failed"; exit 1; }
exec env RAYON_NUM_THREADS=24 nice -n 10 ./target-gpu/release/examples/phase_d $FILES
