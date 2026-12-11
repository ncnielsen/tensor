# Installation

## The program

```sh
cargo install nr-run
```

You need [Rust](https://rustup.rs) (stable, 1.88 or newer). `nr-run` runs on the CPU
anywhere. For the GPU see below.

## The libraries

```toml
[dependencies]
numerical-relativity = "0.1"
numerical-relativity-gpu = "0.1"     # optional: CUDA backend
```

## GPU requirements

- An NVIDIA GPU with double precision, the NVIDIA driver, and the **NVRTC** library (part
  of the CUDA toolkit, or the `cuda-nvrtc` package).
- No CUDA is needed to *build*. The kernels are compiled at run time for the GPU found, and
  the CUDA driver is loaded at run time.
- **Memory:**
  - in-core, about 1 kB per grid point with classical RK4, half that with the low-storage
    integrator;
  - out-of-core, about 770 bytes per point of *host* memory (pinned), with the GPU holding
    only slabs.

## Nightly parts (optional)

Everything builds on stable Rust. Two things need nightly Rust with
[Enzyme](https://enzyme.mit.edu) (automatic differentiation):

- the `autodiff` feature of `numerical-relativity-tensor` (exact metric derivatives
  instead of 4th-order finite differences);
- the unpublished `legacy` crate in the repository (the earlier ADM evolution).

```sh
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p numerical-relativity-tensor --features autodiff
```

## From source

```sh
git clone https://github.com/ncnielsen/tensor
cd tensor
cargo test --release            # GPU tests are skipped without a CUDA device
cargo build --release -p nr-run # the program: target/release/nr-run
```
