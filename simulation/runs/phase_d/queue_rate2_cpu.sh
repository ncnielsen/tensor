#!/bin/bash
# Phase D pump rate 2 (dt = 0.375, K = 3, h = 0.075) on the CPU with classical
# RK4, alongside the GPU queue (added 9 Dec). The GPU runs the same points with
# the low-storage RK (r2g_*), so points done by both cross-check the integrator.
# About 20 h per point; resumable (same command).
cd ~/git/tensor
R=simulation/runs/phase_d
exec env RAYON_NUM_THREADS=24 nice -n 10 ./target-gpu/release/examples/phase_d $R/r2c_linear.run $R/r2c_eps1e-6.run $R/r2c_eps3e-2.run $R/r2c_eps1e-2.run $R/r2c_eps2e-3.run $R/r2c_eps1e-1.run
