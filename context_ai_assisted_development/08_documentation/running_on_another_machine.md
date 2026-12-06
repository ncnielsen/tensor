# Running the simulations on another machine

Written for the gaming PC (AMD Ryzen 9 7950X3D, 16 cores / 32 threads, 128 GB DDR5,
RTX 4090), which runs **Ubuntu 25.10** natively (so §1's WSL2 notes do not apply to
it). The code runs on the CPU only for now; the GPU port is planned in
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

All tests must pass (161 at the time of writing).

## 5. Running Phase B

Runs write to `simulation/results/phase_b/` (one CSV time series per run, a
`_rad.csv` with the wave-zone radiation, and a line in `summary.csv`). Run names are
listed at the top of `simulation/examples/phase_b.rs` (`baseline`, `k2`, `k3`,
`slow_k1`, `slow_k2`, `b0`, `b2`, `circular`, …; any name with the suffix `_radii`
adds six extraction spheres).

```bash
cd ~/git/tensor
RAYON_NUM_THREADS=30 nice -n 10 ./target/release/examples/phase_b baseline k2 k3 \
    > simulation/results/phase_b/run.log 2>&1 &
tail -f simulation/results/phase_b/run.log      # progress every 100 steps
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

## 6. Bringing results back

Either commit and push from the other machine:

```bash
git add simulation/results/phase_b/*.csv simulation/results/phase_b/*.log
git commit -m "Phase B runs: <names> (gaming PC)" && git push
```

or copy the files with `rsync`/USB into `simulation/results/phase_b/` on the
development machine. Then analyse there:

```bash
python3 -I simulation/tools/phase_b_report.py     # all runs
python3 -I simulation/tools/phase_b_gateb.py      # Gate B evaluation
```

## 7. Hardware checks

- **Memory speed:** with four DDR5 sticks, AM5 boards often drop from 5600 to
  3600–4800 MT/s. Stencil codes are limited by memory bandwidth, so check what the
  board actually runs:
  `sudo dmidecode -t memory | grep -i "configured memory speed"`
  (not available inside WSL2; check in the BIOS or with a Windows tool instead).
- **Timing reference:** on the development machine a baseline Phase B run takes
  about 45 minutes on 7 threads.

## 8. The GPU

Not used yet. The CUDA port of the Z4c evolution, the access set-up and the
estimates are in [gpu_machine_and_port.md](gpu_machine_and_port.md).
