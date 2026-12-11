# Study 1: spacetime pumping

Can a ring of light sources, fired in a rotating sequence, pump rotation into spacetime and make
it accumulate, as a laser builds up light between its mirrors? Presented on the website under
[Studies](https://numericalsolution.com/studies.html) (goal, science, plan, results, progress).

| Where | What |
|---|---|
| `src/`, `examples/` | The crate `numerical-relativity-pump` (published): light pulses and pump trains, the nonlinear and linear runners, run files |
| `runs/phase_d/` | Run files and queue scripts of the Phase D series |
| `results/phase_b/`, `phase_c/`, `phase_d/` | Data and write-ups; `results/phase_d/README.md` records every finding with its runs |
| `tools/` | Analysis (Python, standard library): `phase_d_ladder.py` and the earlier phase tools |
| `docs/` | The research plan (`spacetime_tornado_plan.tex`/`.pdf`) and its figures |

Reproducing a run: see the user guide, chapter "Reproducing the study"
(`docs/guide/src/reproducing.md` at the repository root). The running series on the GPU machine
uses the frozen code of tag `phase-d-production` (old layout, `simulation/`).
