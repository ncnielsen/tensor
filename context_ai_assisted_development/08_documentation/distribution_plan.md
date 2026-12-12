# Distribution plan: packaging, documentation and versioning of the Rust code

**Status:** planning only, nothing implemented yet. Living document: update the decisions
log (section 1) whenever the user supplies a decision. Created 10 Dec 2026; last updated
10 Dec 2026 (D3 leaning, related crates).

**Goal:** other people can install the code and run their own simulations: the pump
experiments, or their own source configurations. That needs a documented, versioned and
citable release in the Rust ecosystem, with the user guide on numericalsolution.com.

---

## 1. Decisions log

Fill these in as the user decides; each one unblocks the steps that name it.

| # | Decision | Status | Value | Date |
|---|---|---|---|---|
| D1 | Licence (dual MIT/Apache-2.0, the Rust default, or GPL for copyleft) | **decided** | `MIT OR Apache-2.0` for the code (LICENSE, LICENSE-MIT, LICENSE-APACHE; `license` in every Cargo.toml) and for the website source (relicensed from GPL-3.0; footer and terms updated) | 10 Dec 2026 |
| D2 | Make the code repo public again (needed for crates.io and docs.rs) | **decided** (user, 10 Dec): make the code and website repos public. Before that, private details (a third person's name and schedule, home Wi-Fi name, LAN addresses, sudo rule) were removed from current files; their removal from git history awaits the user's choice | | 10 Dec 2026 |
| D3 | Crate name family | **decided** | `numerical-relativity` (core, was `solver`), `numerical-relativity-gpu` (was `gpu`), `numerical-relativity-pump` (was `simulation`), `numerical-relativity-tensor` (was `tensor-core`); `legacy` stays unpublished | 10 Dec 2026 |
| D4 | Name of the installable program | **decided** | `nr-run`, in its own crate `nr-run` (free on crates.io) | 10 Dec 2026 |
| D5 | Publish on crates.io, or GitHub releases only | **done** | Published 11 Dec 2026, 00:34 UTC: `numerical-relativity`, `numerical-relativity-gpu`, `numerical-relativity-pump`, `numerical-relativity-tensor`, `nr-run`, all 0.1.0, from commit eaa690b (tag v0.1.0, branch api-0.1) | 11 Dec 2026 |
| D6 | API docs on docs.rs, or self-hosted under `/docs/api/` | **docs.rs** (built automatically on publication) | | 11 Dec 2026 |
| D7 | Citation: Zenodo DOI per release | open | | |
| D8 | Keep the autodiff (Enzyme) path, isolate it, or drop it | **decided** | Publish `numerical-relativity-tensor` in the first release: finite-difference or analytic derivatives by default (stable), Enzyme as an optional `autodiff` feature (nightly) | 10 Dec 2026 |
| D9 | Retire the legacy ADM evolution and Newton code, or keep them behind a feature | done (isolated) | Moved to an unpublished workspace crate `legacy` (publish = false), with the Z4c-vs-ADM cross-check and the benchmark. `solver` no longer depends on `tensor-core` | 10 Dec 2026 |

---

## 2. Facts that shape the plan (checked 10 Dec 2026)

- **Workspace:** four crates, all `0.1.0`, edition 2024: `tensor-core`, `solver`, `simulation`, `gpu`.
  - The names are generic and most likely taken on crates.io (D3).
- **Missing files:** no `LICENSE` and no root `README` in the code repo.
- **Toolchain:** `rust-toolchain.toml` says `nightly` with no date (review H4). `.cargo/config.toml` sets `-Zautodiff=Enable` for the whole workspace.
- **Autodiff (Enzyme) is not needed for production.** It is used only in `tensor-core` (christoffel, curvature, covariant, deriv) and in the legacy `solver` ADM/Newton path (`residual.rs`, `newton.rs`).
  - Production uses plain finite differences: Z4c, Maxwell, the linear code, initial data, the pump, the GPU and out-of-core code.
  - So the default build can very likely run on stable Rust. To verify: build with autodiff gated off.
- **GPU:**
  - `cudarc` with `dynamic-loading` and runtime NVRTC compilation. Building needs no CUDA; running on a GPU needs the NVIDIA driver and the NVRTC library.
  - Without a GPU, `gpu = false` uses the CPU path.
- **Out-of-core:** pinned host RAM, about 770 bytes per grid point. Document the host-memory limit.
- **Legacy code:** ADM evolution (`grid.rs`, `adm.rs`), Newton and residual code, used only by a benchmark and one cross-check test (review B9).
- **Entry point:** runs are driven by `studies/spacetime-pumping/examples/phase_d.rs` with run files. There is no installable binary yet.
- **Outputs:**
  - Results go to the fixed path `studies/spacetime-pumping/results/phase_d/`.
  - CSV columns are documented in the plan's notation table and the results README.
  - There is no format version in run files or CSVs, and no commit hash in outputs (review C6).

---

## 3. Packaging

1. **Crates.** Rename (D3) and publish separately:
   - tensor algebra;
   - solver (Z4c, Maxwell, linear code, initial data, measurements);
   - GPU backend;
   - simulation (pump, runner, analysis glue).

   Use `version.workspace = true` so all crates share one version.
2. **Installable program:** turn `examples/phase_d.rs` into a `[[bin]]` (D4).
   - Usage: `cargo install <name>`, then `<name> run.run`, with `--check`, `--out <dir>`.
   - Replace the fixed results path with an option.
3. **Feature flags:**
   - `autodiff`: off by default. Needs the dated nightly plus Enzyme (D8).
   - `cuda`: on by default. dynamic-loading, so no CUDA is needed to build.
   - `legacy-adm`: off, or removed (D9).
4. **Toolchains:**
   - Declare `rust-version` (MSRV) for the stable default build.
   - Pin a dated nightly only for `autodiff`. Document the hand-added Enzyme library: where it comes from and how to install it.
   - Move `-Zautodiff=Enable` out of the global `.cargo/config.toml`, so stable builds work.
5. **Cargo metadata:** description, repository, homepage (numericalsolution.com), documentation URL, keywords, categories, `readme`, `license` (D1), and `[package.metadata.docs.rs]` naming the features that docs.rs should build.

---

## 4. Versioning and reproducibility

1. **SemVer 0.x** until the API settles. Breaking changes bump the minor version while below 1.0.
2. **CHANGELOG.md** ("Keep a Changelog" format); git tags `vX.Y.Z`; release automation with `release-plz` or `cargo-release`.
3. **Version the file formats, not only the code:**
   - run files get a `format = 1` key, with the parser refusing unknown future formats;
   - result CSVs get a schema version in the header;
   - checkpoints store the run-file text or a hash and refuse a mismatch (review C3).
4. **Provenance in every output** (review C6): crate version, git commit and the full run-file text, written next to each CSV.
5. **Determinism** (review B7): deterministic parallel sums, so the same run file gives the same CSV on any thread count. Plus atomic writes (C1, C2).
6. **Citation:** `CITATION.cff` in the repo and a Zenodo DOI per release (D7). The website and plan cite the exact version behind each published result.

---

## 5. Documentation: three layers, one source

1. **API reference (rustdoc).**
   - Crate-level overviews, examples as doctests, and `#![warn(missing_docs)]` on public items.
   - Built automatically on docs.rs for published crates (D6). This requires the default features to build on stable.
2. **User guide (mdBook)**, in the repo under `docs/`:
   - Installation (CPU; GPU requirements; host memory for out-of-core).
   - First run: a commented run file, step by step.
   - Run-file reference: every key, ideally generated from the parser so it cannot drift.
   - Output reference: every CSV column, with units (from the plan's notation table).
   - Analysis tools: `phase_d_ladder.py` and friends.
   - GPU and out-of-core: when to use them, memory, speed.
   - Reproducing the plan's results: run files for each published figure or table.
   - Validation: the test suite and what each test guarantees (bit-for-bit GPU tests, convergence tests, physics checks).
   - Extending: your own source configuration, new measurements.
3. **Background:** the research plan PDF and a short physics primer, linked rather than duplicated.

Example run files ship in the repo, including the exact files behind every published result.

---

## 6. Website integration

- **User guide:** built from `docs/` to static HTML and deployed to `numericalsolution.com/docs/` with the same S3 upload and CloudFront invalidation as the site (`HowToDeploy.txt`), styled with the site's CSS.
  - Versioned paths: `/docs/v0.1/` and so on, with `/docs/latest/` pointing to the newest release.
- **API reference:** on docs.rs, linked from the guide (D6). Otherwise self-hosted rustdoc under `/docs/api/`.
- **Done 10 Dec 2026:** the site was repositioned around the package. The home page has capabilities, an honest comparison with the Einstein Toolkit, SpECTRE and GRChombo, and the roadmap. The Package page has Get started. The pump is the flagship study. The repos are public, and the website source is MIT OR Apache-2.0.
- **`software.html`** becomes the landing page: what the code does, "Get started", links to the guide, the API, the crates and the citation.
- **Source of truth:** always the repo. The website only receives built output.

---

## 7. Quality gates before the first release

- **CI** (GitHub Actions): `cargo fmt --check`, `clippy -D warnings`, and tests on stable with default features.
  - The GPU tests (GP1–GP12 and the out-of-core runner test) need CUDA. Either run them on iconia as a self-hosted runner, or document them as a mandatory release-time check.
- **Fixes from the 10 Dec project review** that matter to outside users:
  - B7: deterministic sums.
  - C1–C3, C5, C6: provenance, atomic writes, checkpoint configuration, parse-before-run, commit hash.
  - D3, D5: correct analysis-tool output.
  - E5: tests that cannot fail.
  - H3: stale context docs.
  - H5: remove LAN addresses, the user name and the sudoers detail from tracked docs.
- A root `README.md` (what it is, install, first run, links), plus `LICENSE` and `CITATION.cff`.

---

## 8. Order of work and rough effort

| Step | Content | Needs | Effort |
|---|---|---|---|
| 1 | Decisions D1–D9 | user | — |
| 2 | Stable default build: gate autodiff, `cuda` feature, retire or isolate the legacy code | D8, D9 | 1–2 sessions |
| 3 | Installable binary, output-directory option, file-format versions, provenance, determinism, atomic writes | — | 1–2 sessions |
| 4 | README, mdBook user guide, rustdoc coverage, CI | D1 | the largest part, mostly writing |
| 5 | Release 0.1.0: crates.io, docs.rs, guide deployed to the website, Zenodo DOI | D2–D7 | a few hours |

---

## 9. Related crates (prior art)

- **`autograv` 0.1.2** (crates.io, Aug 2026; about 55 downloads): "a tensor calculus engine for numerical relativity", built on `diffable`'s forward-mode autodiff (Taylor jets), a port of a Python library.
  - It evaluates Christoffel symbols, torsion, Riemann, Ricci, the Ricci scalar, Kretschmann, Einstein and the stress-energy tensor of an analytic metric at a point. Generic dimension, `f64`.
  - It has no time evolution, no 3+1, no Maxwell coupling and no GPU.
  - It overlaps only with our `tensor-core`, which does the same with Enzyme. It does not overlap with our solver, GPU or simulation crates.
  - Consequence for D8: `tensor-core` is the least distinctive crate, and the only one that needs nightly plus Enzyme. Publishing it is optional; the evolution code is what is new.
- **`waveformrs` 0.2.0**: gravitational-wave waveform models (LALSimulation). Different field: no evolution.
- **"spacetime" search** (143 crates, 10 Dec 2026). Most belong to SpacetimeDB (a database: `spacetime`, `spacetimedb`, `spacetimedsl`, …) or to an unrelated "Spacetime" runtime framework (`spacetime-core`, `-crypto`, `-io`, … 2.0.0). The bare name `spacetime` is reserved by SpacetimeDB, so "spacetime-*" names would be confused with them. The physics crates:
  - `tensor-calc` 0.1.3 ("World's first Rust-based Einstein field equation solver"): **symbolic**. It finds exact solutions such as Schwarzschild and Reissner–Nordström from an ansatz. No numerical evolution.
  - `diffable` 0.5.1: differential-geometry framework with forward-mode autodiff (the base of `autograv`).
  - `nalgebra-spacetime` 0.5.0: special relativity only (boosts, four-momenta, light cones).
  - `nullgeo`/`nullgeo-cli` 0.2.0: null-geodesic ray tracing in given (analytic) spacetimes.
  - `sagittariusas` 0.0.3: Sgr A* engine on the Kerr metric (accretion, jets, lensing, shadow).
  - `hisab-mimamsa` 1.0.0: formulas (Schwarzschild radius, Hawking temperature, Lorentz factor, cosmology).
  - `gravitational` 0.2.6: gravitational-wave strain conventions and detector noise curves.
  - `amari-relativistic`: geometric-algebra charged-particle relativity.
  - `minkowski-space`: 2+1 special relativity.
  - `causal-triangulations`, `simplicial`: quantum-gravity and Regge discretisations.
  - `finite_light_bevy`: special-relativistic rendering.
- **Conclusion:** no crate on crates.io evolves Einstein's equations numerically: no 3+1, no BSSN/Z4c, no Einstein–Maxwell, no GPU. Searched 10 Dec 2026 for "numerical-relativity", "spacetime", "general relativity", "einstein equations" and "relativity". The bare name `relativity` is a placeholder crate (0.0.0).

## 10. Change log of this document

- 10 Dec 2026: created from the outline agreed in conversation. No decisions taken yet.
- 10 Dec 2026: D3: the user leans towards a `numerical-relativity` name family; names checked free on crates.io. Added section 9 (related crates: autograv, waveformrs).
- 11 Dec 2026: **0.1.0 published on crates.io** (five crates, tag v0.1.0). The branch is not yet merged into main (production on iconia still runs the old code).
- 10 Dec 2026: API review answered: TOML, HDF5 in 0.2, user physics on the GPU in 0.1, Rust names with an Einstein Toolkit table, `nr-run` crate.
- 11 Dec 2026: 0.2 scope: CCZ4 (and Z4cc) as options go into 0.2; the HIP/AMD backend stays out of 0.2 until tested on hardware; fluids in 0.3. Code of features not in a release sits behind non-default features.
- 12 Dec 2026: 0.3 scope: fluids on the CPU on uniform grids (TOV equilibrium and F-mode frequency validated, run files, guide); HIP if tested on the RX 9070 XT by then; the fluid GPU port in 0.4; fluids with mesh refinement later.
- 10 Dec 2026: D3, D4, D8 decided. **An API design pass comes before 0.1** (user decision): see `api_design.md`.
- 10 Dec 2026: publishing prep, step 2 done. Stable default build (94 tests on stable 1.92). `legacy` crate split off (nightly: tensor-core + legacy, 102 tests). Workspace metadata and path-dependency versions added; results excluded from the simulation package. `cargo publish --dry-run`: solver and gpu package and verify; simulation fails because `gpu` is an existing, unrelated crate on crates.io. **Blocked on D3 (names).**
- 10 Dec 2026: website repositioned; both repos made public (code history rewritten to remove private details first).
- 10 Dec 2026: D1 decided (MIT OR Apache-2.0, code and website); D2 decided (repos public), with a privacy scrub first.
- 10 Dec 2026: section 9 extended with the "spacetime" search (SpacetimeDB dominates; physics crates are symbolic, analytic-metric or special-relativity only).
