# Documentation — Index

Formal LaTeX documents, each with its compiled PDF next to it.

- [spacetime_tornado_plan.tex](spacetime_tornado_plan.tex) / [.pdf](spacetime_tornado_plan.pdf) — goal, science, evaluation of the Option B plan, new science plan (phases A–E with gates), software plan with milestones M1–M10 and test cases, progress (2026-12-04)

Build: `latexmk -pdf spacetime_tornado_plan.tex && latexmk -c spacetime_tornado_plan.tex`
- [running_on_another_machine.md](running_on_another_machine.md) — how to run the simulations on another (Linux/WSL2) machine: copying the Enzyme toolchain, build flags (keep `-Zautodiff=Enable` when setting RUSTFLAGS), threads, sharing with games, bringing results back
- [gpu_machine_and_port.md](gpu_machine_and_port.md) — the compute machines (laptop, gaming PC with RTX 4090 on Ubuntu 26.04 LTS), why the 4090 is worth a CUDA port (bandwidth, FP64 limits, VRAM), SSH access set-up, and the module-by-module port plan
- [distribution_plan.md](distribution_plan.md) — living plan for releasing the code: packaging (crates, features, stable build), versioning (SemVer, file formats, provenance, citation), documentation (rustdoc, mdBook guide on numericalsolution.com/docs), decisions log to fill in
- [api_design.md](api_design.md) — draft public API for release 0.1 (traits System/Matter/InitialData/Observer, Simulation builder with CPU/GPU/out-of-core backends, crate renames, TOML run files, tensor crate on stable); for review
