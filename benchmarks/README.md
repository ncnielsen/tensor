# Benchmarks

Package-level tests that are too long for the unit-test suite: the community "Apples with
Apples" testbeds (`nr-run testbed`, script `runs/testbeds/run_all.sh`, summary
`tools/testbeds.py`) and black-hole evolutions (`examples/schwarzschild_refined` in the core
crate). Results go to `results/`. Progress and comparisons with published results are recorded in
`context_ai_assisted_development/08_documentation/roadmap_progress.md`.

Note (11 Dec 2026): the first testbed matrix and black-hole run were started before this folder
existed and write to `simulation/results/`; their results move here when they finish.
