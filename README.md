# numerical-relativity

Open-source numerical relativity in Rust with GPU support. This repository holds the package's
crates, its benchmarks, and the studies done with it.

Everything about the package is documented once, on the website, and this file links to it:

| What | Where |
|---|---|
| Features, status, comparison with other codes, the crates, how to cite, releases | [Package](https://numericalsolution.com/software.html) |
| Installation, first run, run files, outputs, the library, your own matter, GPU, design | [Docs](https://numericalsolution.com/docs/index.html) (source: `docs/guide/`) |
| Tests, CPU = GPU bit for bit, standard benchmarks, known failures | [Verification](https://numericalsolution.com/verification.html) |
| Studies done with the package | [Studies](https://numericalsolution.com/studies.html) |
| What comes next | [Roadmap](https://numericalsolution.com/roadmap.html) |
| Every change | [`CHANGELOG.md`](https://github.com/ncnielsen/tensor/blob/main/CHANGELOG.md) |

API documentation: [docs.rs/numerical-relativity](https://docs.rs/numerical-relativity).
Licence: MIT OR Apache-2.0 (your choice of either).

## Repository layout

| Folder | Contents |
|---|---|
| `solver/` | crate `numerical-relativity` (the core) |
| `gpu/` | crate `numerical-relativity-gpu` |
| `tensor-core/` | crate `numerical-relativity-tensor` |
| `nr-run/` | crate `nr-run` (the program) |
| `legacy/` | the earlier ADM evolution (nightly, not published) |
| `studies/` | studies, one folder each ([`studies/README.md`](https://github.com/ncnielsen/tensor/blob/main/studies/README.md)) |
| `benchmarks/` | standard benchmarks and black-hole runs ([`benchmarks/README.md`](https://github.com/ncnielsen/tensor/blob/main/benchmarks/README.md)) |
| `docs/guide/` | the user guide (mdBook source, published on the website) |

## Building and testing

```sh
cargo test --release        # stable Rust; GPU tests are skipped without a CUDA device
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p numerical-relativity-tensor --features autodiff -p legacy
```

## Citing

See [`CITATION.cff`](https://github.com/ncnielsen/tensor/blob/main/CITATION.cff).

## Contributing

Issues and pull requests are welcome. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work, as defined in the Apache-2.0 licence, is
dual licensed as above, without additional terms or conditions.
