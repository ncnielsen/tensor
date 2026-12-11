# Running the simulations on another machine

Written for the gaming PC (AMD Ryzen 9 7950X3D, 16 cores / 32 threads, 128 GB DDR5,
RTX 4090), which runs **Ubuntu 26.04 LTS** natively since 7 December 2026 (so §1's
WSL2 notes do not apply to it). The code runs on the CPU only for now; the GPU port is planned in
[gpu_machine_and_port.md](gpu_machine_and_port.md). Expect Phase B runs to
take roughly a third to a half of the time they take on the development machine.

## 1. Operating system

Linux is required (the toolchain below is a Linux build). On a Windows machine use
**WSL2** with Ubuntu 24.04 or Debian 13. WSL2 gives Linux all cores, but by default
only half the RAM: create `C:\Users\<you>\.wslconfig` with

```ini
[wsl2]
memory=110GB
processors=32
```

and run `wsl --shutdown` once so it takes effect. Keep the repository inside the
Linux file system (`~/git/tensor`), not under `/mnt/c`, which is much slower.

Install the basics:

```bash
sudo apt update && sudo apt install -y build-essential git pkg-config curl rsync
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none
source ~/.cargo/env
```

## 2. The Rust toolchain with Enzyme

The project needs the **nightly toolchain with Enzyme** (automatic differentiation,
`#![feature(autodiff)]`). Enzyme is not a rustup component: on the development machine
`libEnzyme-22.so` was added by hand to the nightly toolchain, and it must match that
toolchain's LLVM exactly (LLVM 22, rustc 1.96.0-nightly, commit `02c7f9bec`,
2026-04-10). The reliable way is to **copy that exact toolchain**:

On the development machine:

```bash
tar -C ~/.rustup/toolchains -czf /tmp/nightly-enzyme.tar.gz nightly-x86_64-unknown-linux-gnu
# copy /tmp/nightly-enzyme.tar.gz to the other machine (USB stick, scp, ...)
```

On the other machine:

```bash
mkdir -p ~/toolchains && tar -C ~/toolchains -xzf nightly-enzyme.tar.gz
rustup toolchain link nightly-enzyme ~/toolchains/nightly-x86_64-unknown-linux-gnu
rustup run nightly-enzyme rustc -vV     # must show 1.96.0-nightly, commit 02c7f9bec, LLVM 22
```

(The archive is about 1–2 GB. The other machine's glibc must be at least as new as
the development machine's, which holds for current Ubuntu/Debian.)

## 3. The code

The repository is private for now, so the other machine needs access: either
`gh auth login` (GitHub CLI) or an SSH key added to your GitHub account.

```bash
mkdir -p ~/git && cd ~/git
git clone git@github.com:ncnielsen/tensor.git
cd tensor
rustup override set nightly-enzyme       # this directory uses the copied toolchain
```

The directory override takes precedence over `rust-toolchain.toml`, which only says
`nightly` and would otherwise install a newer nightly without Enzyme.

## 4. Build

`.cargo/config.toml` sets `rustflags = ["-Zautodiff=Enable"]`. **Setting `RUSTFLAGS`
in the environment replaces those flags instead of adding to them**, so when you add
CPU-specific optimisation you must repeat the Enzyme flag:

```bash
export RUSTFLAGS="-Zautodiff=Enable -C target-cpu=native"
cargo build --release --workspace --all-targets
```

`target-cpu=native` lets the compiler use AVX-512 on the 7950X3D. Do not copy the
`target/` directory between machines; build on each machine.

Check that everything works (takes several minutes):

```bash
cargo test --release --workspace
```

All tests must pass (172 at the time of writing: 66 tensor-core, 94 solver,
12 simulation).

## 5. Current work: Phase C (start here)

Phase B is finished (Gate B passed on 6 December 2026); do not rerun it. The current
work is Phase C (Gate C: the full Einstein–Maxwell code against the linear code).
Always start from the latest code:

```bash
cd ~/git/tensor && git pull
cargo build --release -p simulation --examples
```

### 5a. Speed check (about a minute)

```bash
RAYON_NUM_THREADS=30 ./target/release/examples/phase_c_timing 0.2
```

It prints the constraint-solve time, two RK4 steps, the pointwise right-hand side and
the diagnostics. Measured on 7 December 2026 at h = 0.2 (n = 111):

| Machine | threads | RK4 step | constraint solve | checksum |
|---|---|---|---|---|
| gaming PC (iconia, 7950X3D) | 30 | 1.3 s | 20 s | 6.83724997722296603e6 |
| development laptop (i7-1185G7) | 7 | about 17 s | about 60 s | — |
| development laptop | 1 | 66 s | 222 s | 6.83724997722296603e6 |

The checksums agree to all digits: with the copied toolchain both x86-64 machines give
bitwise identical results, so runs from either can be mixed.

### 5b. Access from the development session

The development laptop logs in with its SSH key (`ssh gpu` or `ssh iconia`, user
`<user>`, `<lan-address>`; entry in the laptop's `~/.ssh/config`). Start long runs so
that the SSH command returns at once and the run survives the session:

```bash
ssh gpu 'cd ~/git/tensor && RAYON_NUM_THREADS=30 setsid -f nice -n 10 \
    ./target/release/examples/phase_c <names> > studies/spacetime-pumping/results/phase_c/<log> 2>&1 < /dev/null'
```

`setsid -f` always forks into a new session, so the SSH command returns at once
(tested: 0.6 s). Plain `nohup … &` or `setsid` without `-f` keeps the SSH command
waiting until the job ends; the job survives if that client is killed, but use `-f`.

### 5c. Phase C runs

Run names: `base_a<A>` (baseline protocol at field amplitude A) with optional suffixes
`_coarse` (h = 0.2 instead of 0.15), `_h<h>`, `_half<w>` (box half-width), `_te<t>`
(end time, default 24), `_plainbc` (no NewRad correction), and the prefix `lin_` for
the same run in the linear code. The Gate C set uses A = 0.03, 0.042426, 0.06.

The fine-grid runs at the outer strengths (the development laptop does A = 0.042426):

```bash
cd ~/git/tensor
RAYON_NUM_THREADS=30 nohup nice -n 10 ./target/release/examples/phase_c base_a0.03 base_a0.06 \
    > studies/spacetime-pumping/results/phase_c/run_gpu_pc.log 2>&1 &
tail -f studies/spacetime-pumping/results/phase_c/run_gpu_pc.log    # a progress line every 50 steps
```

Each run writes `studies/spacetime-pumping/results/phase_c/<name>.csv` (time series) and appends to
`summary.csv` (time-domain fluxes) and `ffi_summary.csv` (fixed-frequency fluxes).
The development laptop appends to the same two files, so **do not commit them from
this machine**: copy the run CSVs and the log back (rsync, scp or USB), and merge the
lines of `summary.csv` and `ffi_summary.csv` into the laptop's copies there. Evaluate
on the laptop with `python3 -I studies/spacetime-pumping/tools/phase_c_gatec.py ""` (fine grid) or
without argument (coarse grid).

Memory: a fine-grid nonlinear run (n = 149) uses about 4–5 GB.

**GPU and resuming (since 7 December 2026).** Add `_gpu` to a nonlinear name to evolve on
the RTX 4090 (build with `CARGO_TARGET_DIR=target-gpu cargo build --release -p simulation
--example phase_c` and run `./target-gpu/release/examples/phase_c`). Other options:
`_frozen`, `_frozenshift` (gauge tests). Every run saves its state every 15 minutes to
`studies/spacetime-pumping/results/phase_c/checkpoints/<name>.ckpt` (interval:
`PHASE_C_CHECKPOINT_MINUTES`). A run can therefore be stopped at any time (`kill`) and
started again with the **same command and name**: it continues from the last save, losing
at most 15 minutes, and deletes the file when it completes. Checkpoints are large (a
nonlinear n = 261 grid is about 4 GB) and are not committed.

Stop all runs (for example before someone else needs the machine):

```bash
ps -eo pid,args | grep "[e]xamples/phase_c"        # list
for p in $(ps -eo pid,args | grep "[e]xamples/phase_c" | awk '{print $1}'); do kill $p; done
```

**Machine-time protocol (7–11 December 2026):** iconia is shared. No simulations from
15:00 to 20:00: stop everything before 15:00 and shut the machine down so Windows can be
used; the user logs back into Linux at 20:00. From Saturday 12 December, 24/7 for 14
days. Shut down over SSH with `ssh gpu sudo -n systemctl poweroff` (allowed without a
password by a sudoers rule in `/etc/sudoers.d/` that permits only that command).

## 6. Running Phase B (finished; for reference)

Runs write to `studies/spacetime-pumping/results/phase_b/` (one CSV time series per run, a
`_rad.csv` with the wave-zone radiation, and a line in `summary.csv`). Run names are
listed at the top of `studies/spacetime-pumping/examples/phase_b.rs` (`baseline`, `k2`, `k3`,
`slow_k1`, `slow_k2`, `b0`, `b2`, `circular`, …; any name with the suffix `_radii`
adds six extraction spheres).

```bash
cd ~/git/tensor
RAYON_NUM_THREADS=30 nice -n 10 ./target/release/examples/phase_b baseline k2 k3 \
    > studies/spacetime-pumping/results/phase_b/run.log 2>&1 &
tail -f studies/spacetime-pumping/results/phase_b/run.log      # progress every 100 steps
```

- **Threads:** `RAYON_NUM_THREADS=30` leaves two threads for the desktop. On the
  X3D it can pay to restrict the run to the cache-rich cores and compare:
  `taskset -c 0-7,16-23 ./target/release/examples/phase_b ...` with
  `RAYON_NUM_THREADS=16`.
- **Sharing with games:** `nice -n 10` (or 19) lets games take priority. A run can be
  stopped with `kill <pid>` or Ctrl+C, but there is no checkpointing yet: a stopped
  run restarts from the beginning, already finished runs are kept.
- **Memory:** a standard Phase B run uses about 3 GB; the RK4 step keeps four copies
  of the grid (44 fields per point). 128 GB allows grids up to about 450³.

## 7. Bringing Phase B results back

Either commit and push from the other machine:

```bash
git add studies/spacetime-pumping/results/phase_b/*.csv studies/spacetime-pumping/results/phase_b/*.log
git commit -m "Phase B runs: <names> (gaming PC)" && git push
```

or copy the files with `rsync`/USB into `studies/spacetime-pumping/results/phase_b/` on the
development machine. Then analyse there:

```bash
python3 -I studies/spacetime-pumping/tools/phase_b_report.py     # all runs
python3 -I studies/spacetime-pumping/tools/phase_b_gateb.py      # Gate B evaluation
```

## 8. Hardware checks

- **Memory speed:** with four DDR5 sticks, AM5 boards often drop from 5600 to
  3600–4800 MT/s. Stencil codes are limited by memory bandwidth, so check what the
  board actually runs:
  `sudo dmidecode -t memory | grep -i "configured memory speed"`
  (not available inside WSL2; check in the BIOS or with a Windows tool instead).
- **Timing reference:** on the development machine a baseline Phase B run takes
  about 45 minutes on 7 threads.

## 9. The GPU

Not used yet. The CUDA port of the Z4c evolution, the access set-up and the
estimates are in [gpu_machine_and_port.md](gpu_machine_and_port.md).

### Phase D ε ladder (started 7 Dec 2026, 23:10)

Two processes on iconia, both resumable (checkpoints in `studies/spacetime-pumping/results/phase_d/checkpoints/`,
each keeping a `.prev`). To restart after a stop, run the same commands from `~/git/tensor`.
Finished points (output CSV present, no checkpoint left) are skipped, so the same command
always continues where the scan stopped.

```bash
R=studies/spacetime-pumping/runs/phase_d
nohup env RAYON_NUM_THREADS=8 ./target-gpu/release/examples/phase_d $R/eps2e-3.run $R/eps1e-2.run $R/eps3e-2.run $R/eps1e-1.run $R/eps1e-3.run $R/eps1e-4.run $R/eps1e-6.run > studies/spacetime-pumping/results/phase_d/run_ladder_gpu.log 2>&1 &
nohup env RAYON_NUM_THREADS=22 ./target-gpu/release/examples/phase_d $R/linear.run > studies/spacetime-pumping/results/phase_d/run_ladder_lin.log 2>&1 &
```

### Phase D confirmation ladders (started 8 Dec 2026, 05:45)

Coarse (h = 0.2, ±15), box test X2 (h = 0.2, ±22.5) and fine (h = 0.12, ±15), each with its
linear partner on the GPU. One process, resumable with the same command:

```bash
R=studies/spacetime-pumping/runs/phase_d
nohup env RAYON_NUM_THREADS=16 ./target-gpu/release/examples/phase_d $R/c_linear.run $R/c_eps1e-6.run $R/c_eps1e-3.run $R/c_eps1e-2.run $R/c_eps3e-2.run $R/c_eps1e-1.run $R/x_linear.run $R/x_eps1e-6.run $R/x_eps1e-3.run $R/x_eps1e-2.run $R/x_eps3e-2.run $R/x_eps1e-1.run $R/f_linear.run $R/f_eps1e-6.run $R/f_eps1e-3.run $R/f_eps1e-2.run $R/f_eps3e-2.run $R/f_eps1e-1.run > studies/spacetime-pumping/results/phase_d/run_confirm.log 2>&1 &
```

Evaluate each set with `python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ <c|x|f>_eps <c|x|f>_linear`.

### Phase D queue 2: cycles and polarisation (queued 8 Dec 2026)

K = 3 (±18 box, t_end 30) and K = 2 (t_end 27) with linear polarisation, then K = 1 with
circular+ and circular− polarisation; each with ε ≈ 1e-6 … 0.1 per packet (the total ε
grows with K) and its linear partner on the GPU. The script waits for the confirmation
ladders, and is resumable:

```bash
nohup studies/spacetime-pumping/runs/phase_d/queue_cycles.sh >> studies/spacetime-pumping/results/phase_d/run_cycles.log 2>&1 &
```

A failing point (e.g. the strongest K = 3 run) is logged as FAILED and the queue goes on.
Evaluate with `phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ k3_eps k3_linear` (and k2, cp1, cm1);
for K > 1 it also prints the storage peak per turn (growth over cycles).

Added 8 Dec 2026 (end of the same queue): pump-rate ladders `r15_*` (Δt = 1.5, one turn = 2R,
K = 2, h = 0.149, ±19) and `r05_*` (Δt = 0.5, K = 3, h = 0.11, ±14; the radiated wavelength
N·Δt/2 = 1 needs the finer grid). Faster rates (Δt ≤ 0.375) need h ≤ 0.075, 37.6 M points:
with classical RK4 the linear partner does not fit the 24 GB GPU (48 GiB).

### Pump rate 2 (queued 9 Dec 2026): low-storage RK on the GPU, RK4 on the CPU

Rate 2 (Δt = 0.375, K = 3, h = 0.075, ±12.5, t_end 24.5, n = 335) runs twice:

* GPU, `r2g_*`, with `integrator = lsrk` (the 5-stage, 4th-order 2N-storage RK of Carpenter &
  Kennedy: state + one work array; 16 GiB nonlinear, 21 GiB linear partner; about 4.5 h a
  point). Appended to the end of `queue_cycles.sh`.
* CPU, `r2c_*`, classical RK4, 24 threads at nice 10 next to the GPU queue (about 45 GB of
  RAM, about 20 h a point):

```bash
nohup studies/spacetime-pumping/runs/phase_d/queue_rate2_cpu.sh >> studies/spacetime-pumping/results/phase_d/run_rate2_cpu.log 2>&1 &
```

Points finished by both cross-check the time integrator. Only one GPU process at a time: the
r2g linear partner needs 21 of the 24 GiB.

**Daily stop (iconia protocol, until 11 Dec).** Stop the follow-on waiter first, then both
queues (they checkpoint):

```bash
# anchored patterns: an unanchored one also matches the `ssh gpu '...'` shell that runs
# these commands and kills it first (9 Dec)
pkill -f "^/bin/bash /tmp/after_cycles.sh"
pkill -f "^./target-gpu/release/examples/phase_d"      # GPU queue and CPU queue
ps -eo pid,args | grep "[e]xamples/phase_d"           # must print nothing
```

**Resume (20:00).** Both scripts skip finished points and resume from checkpoints:

```bash
cd ~/git/tensor
nohup studies/spacetime-pumping/runs/phase_d/queue_cycles.sh >> studies/spacetime-pumping/results/phase_d/run_cycles.log 2>&1 &
nohup studies/spacetime-pumping/runs/phase_d/queue_rate2_cpu.sh >> studies/spacetime-pumping/results/phase_d/run_rate2_cpu.log 2>&1 &
```
