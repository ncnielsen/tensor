# Documentation — Index

Formal LaTeX documents, each with its compiled PDF next to it.

- [spacetime_tornado_plan.tex](spacetime_tornado_plan.tex) / [.pdf](spacetime_tornado_plan.pdf) — goal, science, evaluation of the Option B plan, new science plan (phases A–E with gates), software plan with milestones M1–M10 and test cases, progress (2026-12-04)

Build: `latexmk -pdf spacetime_tornado_plan.tex && latexmk -c spacetime_tornado_plan.tex`
- [running_on_another_machine.md](running_on_another_machine.md) — how to run the simulations on another (Linux/WSL2) machine: copying the Enzyme toolchain, build flags (keep `-Zautodiff=Enable` when setting RUSTFLAGS), threads, sharing with games, bringing results back
