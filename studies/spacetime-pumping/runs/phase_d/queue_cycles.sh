#!/bin/bash
# Phase D queue 2: K = 3 and K = 2 turns, circular polarisation (K = 1, both signs),
# then the pump-rate ladders (dt = 1.5 with K = 2, dt = 0.5 with K = 3; added 8 Dec).
# Then the pump-rate-2 ladder with the low-storage RK (r2g_*, added 9 Dec; the CPU
# runs the same points with RK4, queue_rate2_cpu.sh), preceded by the out-of-plane
# spin pumps (sa_* spin aligned, sn_* anti-aligned; added 9 Dec) and K = 6 at rate 1.5
# (k6r05_*, after two extra weak r05 points), then the Komar check (r05k_*, added 10 Dec; needs the binary with `komar`)
# and the resolution check at h = 0.085 (r05f_*, added 9 Dec; Komar columns from 10 Dec).
# 10 Dec (after review): a third resolution h = 0.149 (r05c_*, with komar) before r05f, and the two saturated r05f points
# (eps1e-2, eps1e-1), which add least to the open question, moved to the very end.
# 10 Dec, second review: pulses of later turns arrive defocused (review A1), so the runs whose value
# depends on equal turns (k6r05_eps5e-2, r2g_*) go after the transient checks r05k, r05c, r05f.
# 10 Dec: f05_* (rate 1.5, K = 3, focus at the emitter: equal turns) after the r05f weak points.
# 10 Dec: f75_* (equal turns at the baseline rate, out-of-core) and r05x_* (box test, out-of-core) after f05.
# Resumable (same command).
cd ~/git/tensor
R=studies/spacetime-pumping/runs/phase_d
# Guards (review C4, C5, 10 Dec): refuse a second start of this queue (lock held by the
# runner for its lifetime), and parse every run file before the first point starts.
exec 9>/tmp/phase_d_gpu_queue.lock
flock -n 9 || { echo "queue_cycles.sh: already running (lock held)"; exit 1; }
FILES="$R/k3_linear.run $R/k3_eps1e-6.run $R/k3_eps2e-3.run $R/k3_eps1e-2.run $R/k3_eps3e-2.run $R/k3_eps1e-1.run $R/k2_linear.run $R/k2_eps1e-6.run $R/k2_eps2e-3.run $R/k2_eps1e-2.run $R/k2_eps3e-2.run $R/k2_eps1e-1.run $R/cp1_linear.run $R/cp1_eps1e-6.run $R/cp1_eps2e-3.run $R/cp1_eps1e-2.run $R/cp1_eps3e-2.run $R/cp1_eps1e-1.run $R/cm1_linear.run $R/cm1_eps1e-6.run $R/cm1_eps2e-3.run $R/cm1_eps1e-2.run $R/cm1_eps3e-2.run $R/cm1_eps1e-1.run $R/r15_linear.run $R/r15_eps1e-6.run $R/r15_eps2e-3.run $R/r15_eps1e-2.run $R/r15_eps3e-2.run $R/r15_eps1e-1.run $R/r05_linear.run $R/r05_eps1e-6.run $R/r05_eps2e-3.run $R/r05_eps1e-2.run $R/r05_eps3e-2.run $R/r05_eps1e-1.run $R/sa_linear.run $R/sa_eps1e-6.run $R/sa_eps2e-3.run $R/sa_eps1e-2.run $R/sa_eps3e-2.run $R/sa_eps1e-1.run $R/sn_linear.run $R/sn_eps1e-6.run $R/sn_eps2e-3.run $R/sn_eps1e-2.run $R/sn_eps3e-2.run $R/sn_eps1e-1.run $R/r05_eps1e-3.run $R/r05_eps5e-3.run $R/k6r05_linear.run $R/k6r05_eps1e-6.run $R/k6r05_eps2e-3.run $R/k6r05_eps3e-2.run $R/r05k_eps1e-6.run $R/r05k_eps1e-3.run $R/r05k_eps2e-3.run $R/r05c_linear.run $R/r05c_eps1e-6.run $R/r05c_eps1e-3.run $R/r05c_eps2e-3.run $R/r05f_linear.run $R/r05f_eps1e-6.run $R/r05f_eps2e-3.run $R/f05_linear.run $R/f05_eps1e-6.run $R/f05_eps1e-3.run $R/f05_eps2e-3.run $R/f05_eps1e-2.run $R/f05_eps3e-2.run $R/f75_linear.run $R/f75_eps1e-6.run $R/f75_eps1e-3.run $R/f75_eps2e-3.run $R/f75_eps1e-2.run $R/f75_eps3e-2.run $R/r05x_linear.run $R/r05x_eps1e-6.run $R/r05x_eps1e-3.run $R/r05x_eps2e-3.run $R/k6r05_eps5e-2.run $R/r2g_linear.run $R/r2g_eps1e-6.run $R/r2g_eps2e-3.run $R/r2g_eps1e-2.run $R/r2g_eps3e-2.run $R/r2g_eps1e-1.run $R/r05f_eps1e-2.run $R/r05f_eps1e-1.run"
./target-gpu/release/examples/phase_d --check $FILES > /dev/null || { echo "queue_cycles.sh: run-file check failed"; exit 1; }
exec env RAYON_NUM_THREADS=16 ./target-gpu/release/examples/phase_d $FILES
