# The GPU machine and the CUDA port

Written 6 December 2026. This covers the compute machines, why the RTX 4090 is worth a
port, how to give the development session access, and the port plan. For building and
running the current CPU code on that machine, see
[running_on_another_machine.md](running_on_another_machine.md).

## 1. Machines

| Machine | OS | CPU | RAM | GPU | Role |
|---|---|---|---|---|---|
| Development laptop | Debian 13 (testing) | Intel i7-1185G7, 4 cores / 8 threads | 31 GB | none used | development; runs with `RAYON_NUM_THREADS=7` (that is 4 physical cores) |
| Gaming PC | **Ubuntu 26.04 LTS** (native, since 7 Dec 2026) | AMD Ryzen 9 7950X3D, 16 cores / 32 threads | 128 GB DDR5 | **RTX 4090**, 24 GB | production runs: CPU now, GPU after the port |
| ASUS Zenbook A16 (considered, not chosen) | Windows 11 | Snapdragon X2 Elite Extreme, 18 cores (ARM64) | 24/48 GB | Adreno (no use) | would need WSL2 on ARM64 and an Enzyme-free build |

What the timings on the laptop are (Phase C, NewRad boundary, t_end = 24, 7 threads):
coarse grid (h = 0.2, n = 111) about 1.7 h per nonlinear run; fine grid (h = 0.15,
n = 149) about 28 s per RK4 step, 3.4 h for t_end = 16. Phase D needs dozens of such
runs at three resolutions and two box sizes.

## 2. Why the RTX 4090

- **Bandwidth, not FP64 peak.** The 4090 computes FP64 at only 1/64 of its FP32 rate,
  about 1.3 TFLOPS — similar on paper to an 18-core CPU. Its advantage is memory
  bandwidth (about 1 TB/s, against about 0.07 TB/s on the laptop) and enough threads
  to approach its peak. Our CPU code is scalar and reaches a small fraction of peak.
- **The evolution must stay FP64.** Gauge and constraint terms of order 10⁻⁶ must be
  resolved; FP32 is not an option for the evolved fields.
- **Estimate (extrapolation, not measured).** The Z4c algebra is about 10⁴ FP64
  operations per point. A fine-grid RK4 step (3.3 M points) should take a fraction of a
  second, against 28 s now: plausibly 10–50× the laptop. A 5-hour run would take
  minutes; Phase D becomes days instead of weeks.
- **VRAM.** A fine-grid run (n = 149, 28 fields, RK4 stages) needs about 4–5 GB, so
  several fit in 24 GB. Phase D's largest boxes (n ≈ 300, about 30 GB) do not: those
  need a smaller domain or mesh refinement.
- **The Ryzen CPU helps already.** 16 cores, 128 GB: about 4× the laptop for CPU runs
  with no code changes (see the other document). Use it for CPU runs while the port is
  under way.

## 3. Access from the development session

Preferred: SSH from the development laptop, so that one session keeps the full context
and can compare CPU and GPU results directly. (A local Claude Code session on the GPU
machine also works, but starts without context.)

On the GPU machine (needs sudo, done by the user):

```bash
sudo apt install openssh-server
nvidia-smi                                   # must show the RTX 4090 and the driver
sudo apt install nvidia-cuda-toolkit build-essential pkg-config git rsync curl
```

On Ubuntu 26.04 LTS either Ubuntu's `nvidia-cuda-toolkit` package or NVIDIA's own CUDA
repository works. (The machine ran 25.10 until 7 December 2026, which was already out
of support.) If the hand-built Enzyme toolchain is copied over, the machine's glibc
must be at least the development laptop's (2.43): check with `ldd --version`.

On the development laptop:

```bash
ssh-copy-id <user>@<host>                    # uses ~/.ssh/id_ed25519
```

and a `Host gpu` entry in `~/.ssh/config` (host name or IP and user name to be filled
in). Done on 7 December 2026: `Host iconia gpu`, `<lan-address>`, user `<user>`; the
CPU build gives results bitwise identical to the laptop's and runs about 12× faster
(see the other document, §5a). CUDA toolkit 12.4 installed on 7 December 2026.

Without sudo, the session then installs, in the user account:

- Rust via `rustup`. Either copy the Enzyme nightly toolchain as described in
  [running_on_another_machine.md](running_on_another_machine.md) §2, or build without
  Enzyme: only `solver::residual`, `solver::newton` and derivatives in `tensor-core`
  use it, and they are not used by Phase C/D, so they can be put behind a cargo feature.
- The code: pushed over SSH from the laptop to a repository on the GPU machine (no
  GitHub credentials needed there), or cloned from GitHub with an SSH key.

First check: the CPU build gives the same Phase C results as on the laptop (to
round-off; different CPUs and maths libraries are not bit-for-bit identical).

## 4. Port plan

One module at a time; each is checked against the CPU code to round-off, then
committed, and the research plan (PDF) and website are updated.

1. **GPU infrastructure.** Rust with `cudarc` (CUDA driver API, kernels compiled by
   NVRTC at run time) plus CUDA C kernels. Tested on RK4 and Kreiss–Oliger dissipation
   for a scalar wave against the CPU stepper.
   **Done 7 December 2026** (crate `gpu`, `cudarc` 0.19, CUDA 12.4, `sm_89`): with
   `fmad = false` the GPU result is bitwise identical to the CPU reference (test GP1);
   21 ms per RK4 step on 256³ points (GP2). Run the GPU tests on iconia with
   `cargo test --release -p gpu -- --nocapture --test-threads=1`.
2. **Z4c right-hand side as a kernel**, matching `z4c::z4c_rhs` and the grid's
   stencils point by point.
   **Done 7 December 2026** (`gpu/src/z4c.cu`, `GpuZ4c`): bitwise identical to
   `Z4cGrid::rhs` at every interior point for three gauges (test GP3); 40 ms per
   right-hand side on n = 149 (GP4), untuned.
3. **Maxwell coupling and the boundary band** (Sommerfeld and NewRad).
   **Done 7 December 2026**: `z4c_rhs_band` kernel; NewRad weights precomputed on the
   CPU (`GpuZ4c::set_radpower`). Test GP5: bitwise identical to `Z4cGrid::rhs` at all
   points and fields, plain and NewRad.
4. **Phase C driver on the GPU.** Diagnostics (Ψ₄ on spheres, ADM integrals, EM
   energy, fixed-frequency integration) stay on the CPU, on fields copied back every
   `sample_every` steps. Acceptance: the coarse Gate C run reproduces the CPU results.
   **Done 7 December 2026**: `GpuZ4c::step_rk4` (GP6 bitwise); Phase C run names take
   `_gpu`. `phase_c_gpucheck` on the coarse grid: all 38 M values bitwise equal after 3
   steps; GPU 0.097 s per step against CPU 3.7 s (8 threads). See
   `studies/spacetime-pumping/results/phase_c/gpu_accept/`. Build the GPU driver on iconia into its
   own target directory while CPU runs use `target/`:
   `CARGO_TARGET_DIR=target-gpu cargo build --release -p simulation --example phase_c`.
5. **Diagnostics on the GPU** (next): Weyl fields and the Ψ₄ sphere samples on the
   GPU, so that only small arrays are copied back. The copy (0.2 s) and `weyl_fields`
   (0.45 s) now cost seven times the GPU step.
   **Done 7 December 2026**: `GpuZ4c::weyl`, `register_sphere`, `sample_sphere`
   (GP7 bitwise); the state comes back only on sample steps. Coarse run to t = 4:
   107 s → 41 s.
   **Production size**: the fine run (n = 149, t_end = 24) takes 388 s on the GPU against
   2538 s on 30 CPU threads; Ψ₄ and FFI results identical, ADM sums equal to 4e-11.
   Use `_gpu` for all nonlinear Phase C/D runs from now on.

6. **The linear code on the GPU** (Phase C/D linear partner, 8 December 2026):
   `gpu::GpuLinear` (`gpu/src/linear.cu`). Test GP8: right-hand side and RK4 bitwise equal
   to `solver::linear`; the Z4c image of the linear metric equal to one unit in the last
   place (`pow` differs between CUDA and glibc), Weyl fields to 1e-12. Production
   (n = 203, t = 24): 693 s against 7297 s on 22 CPU threads. Use `gpu = true` in the
   linear run file; the linear runner then needs no CPU threads beyond the diagnostics.

7. **Low-storage time integration** (9 December 2026), for grids too large for RK4 in
   24 GB (pump rate 2: n = 335, 3.8e7 points). The 5-stage 4th-order 2N-storage RK of
   Carpenter & Kennedy (1994): state plus one work array; each stage is one fused kernel
   (`z4c_lsrk_stage`, `lin_lsrk_stage`); the work array doubles as the Weyl scratch, and
   the linear image computes Γ̃ without a stored inverse. `gpu::Storage::{Rk4, LowStorage,
   StateOnly}`, `GpuZ4c::step_lsrk`, `GpuLinear::with_storage(.., true)` and `step_lsrk`.
   Memory per point 1.05 → 0.46 kB (nonlinear), 1.4 → 0.60 kB (linear); 25% more
   right-hand sides. Tests GP9, GP10: bitwise equal to a CPU reference of the same
   scheme; 4th order against RK4 (ratios 13–15 per halving); Weyl and spheres from the
   work array bitwise equal to RK4 mode. Production check (ε = 10⁻² ladder point and
   partner): Gate C Δ changes by ≤ 2e-4, storage σ by ≤ 0.4% of its peak
   (`studies/spacetime-pumping/tools/compare_integrators.py`). Run files: `integrator = lsrk` (GPU only;
   RK4 is the default).

Then Phase D on the GPU: the scans are independent runs, so the Ryzen CPU and the
laptop can take part of the queue at the same time.

## 5. Things to remember

- `RUSTFLAGS` in the environment replaces the flags in `.cargo/config.toml`; keep
  `-Zautodiff=Enable` when Enzyme is used.
- Do not copy `target/` between machines.
- Results from different machines agree to round-off, not bit for bit.
