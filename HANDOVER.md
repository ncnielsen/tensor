# Handover

State of 12 December 2026, evening, written by Claude Opus 5.5 for whichever session or account continues.
Where this file and the code disagree, the code wins; say so to the user. The previous handover (the
spacetime-pumping study, 10 Dec) is `context_ai_assisted_development/08_documentation/handover_2026-12-10.md`.

## Start here

1. Read the memory index (`~/.claude/projects/-home-ncn-git-tensor/memory/MEMORY.md`, loaded automatically in
   this project directory): machines, the user's decisions, strategy, saved study ideas. Private machine details
   live only there, never in this public repository.
2. Read `context_ai_assisted_development/08_documentation/roadmap_progress.md`: the rules at the top, every item,
   and the dated log at the bottom (newest first). The "roadmap loop" prompt continues from the first open item.
3. Check `context_ai_assisted_development/09_literature/`: if a digest is newer than the last entry of
   `triage.md`, triage it (adopt / watch / skip) and present the adopt proposals to the user.

## Working rules (the user's)

- After each step: tick it, log line, commit and push **both** repositories (this one and the website,
  `/home/ncn/git/NumericalSolutionWWW`, deployed only with `./deploy.sh`; never edit inside `<!-- gen:… -->`).
- Ask before publishing to crates.io; ask before renting cloud GPUs (state card and price); ask before posting
  publicly under the user's name.
- Bit-for-bit: GPU results must equal the processor's (fmad off, same operation order, device functions
  inlined: AMD overflows its stack otherwise). New GPU code comes with a test comparing every value.
- Public texts never name other codes as targets ("parity" is pursued through individual roadmap items).
- Keep status messages short; the user often reads on a phone.

## Where things stand

**Releases on crates.io:** 0.4.0 (five crates: numerical-relativity, -tensor, -gpu, -pump, nr-run). 0.2.1/0.2.2
were small fixes from release branches.

**0.5 ("black holes on the GPU"), on main, not released** — roadmap item 6d:
- done: mesh refinement on the GPU (`gpu/src/refine.{rs,cu}`, tests GR1–GR3, 40–50× the processor), boxes that
  follow punctures in run files (`[grid] follow`), `device = "gpu"` for every run kind, the common-horizon search
  (`horizon::find_common_horizon`: ellipsoid starts, warm start, stall detection, rejection above max |Θ| = 1.0),
  `nr-farm` made publishable (README, guide chapter, general VPN scripts).
- left: changelog entry for 0.5, full test suite, then ask the user to publish (publish with nr-farm now: no
  `--exclude nr-farm`).

**Study 2, collapse and migration of an unstable neutron star** (`studies/unstable-star-collapse/`, README with
plan): phase 1 (TOV sequence) done; phase 2 (migration) ran to t = 1000 on the GPU machine, output in
`~/runs/migration/migration_h025.h5` there, **not yet analysed** (expect ρ_c oscillating about the stable
partner's 1.347e-3, cf. Font et al. 2002). Phase 3 (collapse) needs a pressure perturbation in run files and a
horizon observer for star runs. Fixes found by this study: momentum cap and cold recovery for surface cells.

**Head-on collision on the GPU** (`benchmarks/runs/black_holes/head_on_gpu.toml`): third run with the horizon
fixes finds the common horizon at t = 6.0 (M_irr 0.9557), as the earlier processor run; output on the GPU machine
`~/runs/head_on_gpu3/`, check its end and copy it to `benchmarks/results/black_holes/`.

**GPU survey:** 32 models tested, all bit for bit (`benchmarks/results/gpu_devices/`, website device table from
`gpu/devices.json`). Untested: RTX A6000, RTX PRO 5000 Blackwell, GeForce 3080 Ti / 3090 Ti / 4070 Ti / 4080, B300.
RunPod (`runpod` plugin) has no pods running; about $7 left.

**Community:** GitHub Discussions on the repository (categories, 5 opening posts), giscus comments on the website,
Community page. Outreach to the wider community only after several studies across categories (memory).

**Roadmap:** extended today with every gap to the established codes and to recent papers (2i–2o, 5c–5l, 7a–7j);
the weekly literature watch runs from the user's crontab (Mondays 07:13).

**Production (spacetime-pumping study, phase D)** runs on the GPU machine from the frozen tag
`phase-d-production`; never sync main into it (main goes to `git/tensor-main` there).
