# GPU port acceptance (7 December 2026, iconia, RTX 4090)

- `phase_c_gpucheck 0.2 3` (coarse Phase C grid, n = 111, 28 fields): after 3 RK4 steps
  the GPU state equals the CPU state in all 38,293,668 values. Per step: CPU 3.7 s
  (8 threads), GPU 0.097 s; copying the state back 0.20 s; `weyl_fields` on the CPU 0.45 s.
- `base_a0.042426_coarse_te4_gpu` (this CSV, log): the Phase C driver evolving on the
  GPU. Against the CPU run `../base_a0.042426_coarse.csv` up to t = 4: all power, energy,
  mass and Θ columns identical; 14 cells differ in the last digits (jz_r1, adm_jz and
  the cap torque, which cancels to 1e-14), already at t = 0 before any GPU step. Those
  come from the CPU diagnostics' parallel sums (8 threads here), not from the evolution.
- Module 5 (Weyl fields and sphere samples on the GPU, state copied back only every
  `sample_every` steps): `base_a0.042426_coarse_te4_gpu_module5.csv`, `run_gpu_accept2.log`.
  Run time to t = 4 (CTT initial data included) 107 s → 41 s. Against the CPU run, cells
  differ only in jz_r1, adm_jz and the cap torques (Tcap_R8/R9, which cancel to 1e-14),
  the same columns that differ between two GPU runs: parallel sums on the CPU.
  Test GP7: Weyl fields and sphere interpolation bitwise equal to the CPU.
