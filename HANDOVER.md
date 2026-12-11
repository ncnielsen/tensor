# Handover: spacetime tornado project (tensor repo)

Written 10 December 2026, about 17:00 CET, by Claude Opus 5.5 for Claude Fable 5.2, which takes over.
Everything here can be checked against the repo, the plan PDF and the memory directory.
Where this document and the code disagree, the code wins. Tell the user if you find a disagreement.

---

## 1. Who and what

**The user** is Niels Christian Nielsen, the sole author of the research. Refer to them as "the user" or by name, with they/them.
- They often steer from an Android phone through Remote Control. Keep status replies short, key numbers first (step, %, ETA).
- They are not a numerical-relativity specialist but follow the physics closely. Explain notation when asked, with units.
- They want honest results: refutations get reported as plainly as confirmations.

**The goal.** Can spacetime be "pumped" like a laser? A ring of electromagnetic sources, fired in a rotating sequence, might pump angular momentum into spacetime itself and make it accumulate.
- Simulated from first principles: Einstein (Z4c formulation, 3+1) coupled to Maxwell, in Rust.
- The research plan names hypotheses H1–H3 and phases A–E with gates. Phase D (the pump experiments) is in progress.
- H3 (rotation persists after pumping) is provisionally refuted. The open question is a transient that grows turn by turn while pumping (section 4).

**Your role.** Run, analyse and document the experiments. Implement code modules when the plan needs them. Keep the PDF and the website in sync.

---

## 2. Where things are

| What | Path |
|---|---|
| Code (Rust workspace, nightly, Enzyme autodiff) | `/home/ncn/git/tensor`: package crates `tensor-core`, `solver`, `gpu`, `nr-run`; studies in `studies/` (study 1: `studies/spacetime-pumping/`, crate `numerical-relativity-pump`); package benchmarks in `benchmarks/` |
| Z4c grid, constraints, Komar and S_V measures | `solver/src/z4c_grid.rs` |
| Pump, Phase C and D runners, run-file parser | `studies/spacetime-pumping/src/{pump,phase_c,phase_d}.rs`, driver `studies/spacetime-pumping/examples/phase_d.rs` |
| Run files and queue scripts | `studies/spacetime-pumping/runs/phase_d/` (`*.run`, `queue_cycles.sh` GPU, `queue_rate2_cpu.sh` CPU) |
| Results and the running analysis log | `studies/spacetime-pumping/results/phase_d/` (`README.md` = findings so far, `summary.csv`, `ffi_summary.csv`, per-run CSVs) |
| Analysis tools | `studies/spacetime-pumping/tools/phase_d_ladder.py` (main), `compare_integrators.py`, `machine_figures.py` |
| Research plan (LaTeX, now v2.81) | `studies/spacetime-pumping/docs/spacetime_tornado_plan.tex` (+ `.pdf`, figures in `docs/figures/`) |
| Plan for releasing the code (living; update its decisions log when the user decides names, licence etc.) | `context_ai_assisted_development/08_documentation/distribution_plan.md` |
| Running on iconia: build, queues, stop/resume | `context_ai_assisted_development/08_documentation/running_on_another_machine.md` |
| GPU machine and port notes | `context_ai_assisted_development/08_documentation/gpu_machine_and_port.md` |
| Website source (plain HTML, no build) | `/home/ncn/git/NumericalSolutionWWW` (`HowToDeploy.txt`, logo generator `logo/src/make_logo.py`) |
| Persistent memory (loaded automatically in this project dir) | `/home/ncn/.claude/projects/-home-ncn-git-tensor/memory/` (index `MEMORY.md`) |
| Paper draft | `/home/ncn/git/tornado/template_Article.tex` |

**Tests.** `cargo test --release` from the repo root: 196 tests (two S_V, two focus, GP11, out-of-core runner test added 10 Dec); 13 GPU tests run only on iconia (GP12 benchmark is #[ignore]). Keep the count current on the website (`index.html`) and in the plan.

---

## 3. Standing workflow (the user's rules)

After each step (one module or one analysis, verified before anything else):
1. Check it works: tests or results.
2. Update the plan `.tex`. Build in `studies/spacetime-pumping/docs` with `latexmk -pdf -interaction=nonstopmode -halt-on-error spacetime_tornado_plan.tex`, then `latexmk -c`. Bump the version (next is **v2.82**).
3. Update the website: `progress.html` (dated entry), `goal.html` / `plan.html` if affected, test count in `index.html`. Copy the PDF to `papers/`.
4. Commit and push **both** repos, directly on `main`. End every commit message with:
   ```
   Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
   ```
   Add a `Claude-Session:` line too if your harness supplies one.
5. Deploy each changed file:
   `aws s3 cp --region eu-north-1 --only-show-errors <file> s3://numericalsolution.com/<file>`
   then `aws cloudfront create-invalidation --distribution-id E25TF7XESKX9OZ --paths "/*"`.
6. Continue with the next step. Don't stop to ask between routine steps.

**The website is ONLINE** (it was offline 5–9 Dec and on the afternoon of 10 Dec, at the user's request). Verify deploys with curl.
- The on/off switch is in `HowToDeploy.txt`. Only switch on request.

**All GitHub repos are private** (user's choice). The website's GitHub links 404, and the user accepts that.

**Authorship.** The user is the sole author. Claude's contribution is described in full in the plan ("Authorship and AI assistance") and on `about.html#authorship`. Never shrink it to "assisted with code". If you mention yourself there, do so accurately.

---

## 4. The open scientific question (most important)

**Observation.** At pump rate 1.5 (interval 0.5, K = 3 turns), the transient storage ν, measured at r = 2, grows turn by turn while pumping.

Peak |ν|/ε per turn:

| ε | Turn 1 | Turn 2 | Turn 3 |
|---|---|---|---|
| 0.0028 | 0.238 | 0.485 | 1.136 |
| 0.0055 | 0.230 | 0.519 | 1.064 |

- At the baseline rate (interval 0.75) it levels off: 0.35, 0.54, 0.64.
- Above ε ≈ 0.01 it saturates.
- In every run, ν still vanishes about one ring diameter (2R = 6) after pumping ends. So H3 (persistence) fails regardless.

**Definitions** (also in the plan's notation table, `tab:notation`):
- S(r, t) = J_z(r) − L_z(r): spacetime's angular momentum inside radius r, minus the light's own.
- Σ = S/J0 (nonlinear run) − S/J0 (linear partner run). J0 = adm_jz at t = 0.
- ν = Σ(ε) − Σ(ε_ref ≈ 1e-6). The reference run holds the code difference.
- Units are G = c = 1 with a free length L. For L = 1 m the ring radius R = 3 is 3 m.

**Two explanations:**
1. **Physical build-up (laser-like).** Each turn passes through spacetime already twisted by the earlier ones.
2. **Accumulating numerical error.** The baseline transient was mostly discretisation error: it shrank with resolution.

**Already settled:**
- Weak-ε scaling passes (the two rows above agree within 7%), so it is a genuine second-order effect, not noise.
- But truncation error of the nonlinear terms also scales as ε², so this doesn't decide between the two explanations.
- Geometric crowding of pulses is ruled out: the overlap weight is steady from turn 1.
- Spin direction of the pump doesn't matter (sa/sn runs).

**Decisive runs** (queued on iconia, section 5):

| Runs | Question | Reading |
|---|---|---|
| `k6r05_*` (K = 6) | Does the growth level off, keep growing, or run away? | **Answered (10 Dec): it levels off after 3 turns (one ring crossing)**, see the results README. `eps5e-2` remains. |
| `r05k_*` (Komar measures) | Is the growth in the geometry? | Growth in **S_V** → geometric (physics or truncation; r05f decides). No growth in S_V → constraint violation, i.e. numerical. |
| `r05f_*` (h = 0.085, finer) | Resolution | Physical growth stays the same; numerical error shrinks ≈1.7–2×. **This is the decisive one.** |
| `r2g_*` (GPU, LSRK) / `r2c_*` (CPU, RK4), rate 2 | Faster pumping | Genuine growth should be stronger. The two also cross-check the integrators (`compare_integrators.py`). |

**The Komar measures** (added 10 Dec; run-file key `komar = true`):
- J_K is the Komar angular momentum on a coordinate sphere, with the curved normal and area.
- S_V = (1/16π)∫√γ (K^ij − Kγ^ij)(L_φ γ)_ij d³x is the Killing-defect volume storage.
- Identity from the momentum constraint: J_K = L_z + S_V + (constraint residual).
- S_V is zero by construction for conformally flat maximal data; at t = 0 the code gives 10⁻²⁵. So the t = 0 storage in S and S_K is pure constraint residual.
- S_V still depends on slicing and on the choice of φ. A run in a different gauge would be the next lever.
- Output columns: `jk_r*`, `SK_r*` (= jk − lz) and `SV_r*`.

**Analysis commands** (in `/home/ncn/git/tensor`; the fourth argument picks the storage column, default `S`):
```bash
python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ k6r05_eps k6r05_linear
python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ r05k_eps r05_linear SV   # also SK
python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ r05f_eps r05f_linear      # and SV
```

**If the growth turns out physical,** propose adding a question to the plan: how large does the rotation get while pumping, and does it saturate? A laser also stores nothing after switch-off. Propose this only if r05f confirms the growth.

When the results arrive, report the three tests (ε-scaling, K = 6 levelling, resolution) against the two explanations. Then write them up: results README, plan, `progress.html`, deploy.

---

## 5. Compute: iconia and its time protocol

> **Production code is frozen (since 11 Dec 2026).** The running Phase D series on iconia uses tag
> `phase-d-production`, checked out in the worktree `~/git/tensor-production`: old crate names
> (`-p simulation`, `examples/phase_d`, folder `simulation/`), checkpoint format v2. **Sync iconia only from
> `~/git/tensor-production`, never from `~/git/tensor`.** `main` now holds the 0.1.0 release
> (published on crates.io): new crate names, checkpoint format v3, `nr-run`, TOML. Results still
> come back into `~/git/tensor/studies/spacetime-pumping/results/` for analysis and commits on `main`. Move
> production to the new code only when the current series is complete and the user agrees.


**iconia** is the RTX 4090 box: Ryzen 9 7950X3D, 128 GB RAM, Ubuntu.
- `ssh gpu` (alias also `iconia`, `HostKeyAlias iconia` in the laptop's `~/.ssh/config`). The address changes with DHCP: scan the home subnet for port 22 and match the host key. Machine and network details are in the private memory notes (`compute_machines.md`), not in this public repo.
- If ssh times out, iconia is probably not on the home Wi-Fi. Ask the user. If the IP changed, scan the subnet for port 22, verify the key, and edit only `HostName` in `~/.ssh/config`.
- iconia is **shared with another household member**, who uses it in Windows in the afternoons (schedule in the private memory note `iconia_time_protocol.md`).

**Time protocol** (memory `iconia_time_protocol.md`):
- **Fri 11 Dec:** runs may go until about 14:27. Then stop everything, copy results back, and power off: `ssh gpu sudo -n systemctl poweroff` (passwordless, poweroff only). At 20:00, remind the user to log iconia into Linux, then resume.
- **From Sat 12 Dec, for 14 days (to about 26 Dec):** 24/7, no stops.
- **Never kill runs to meet a schedule without confirming with the user,** except the scheduled daily stop above. Killing a run with no checkpoints once cost 5 hours.

**My reminders were session-only and will not carry over to you.** Recreate them if your harness can schedule; otherwise tell the user to remind you.

| When | Action |
|---|---|
| **Today, Thu 10 Dec, 20:00** | Remind the user to log iconia into Linux, then do the **resume procedure** below (including the rebuild). |
| Fri 11 Dec, 14:27 | Stop procedure. My old reminder text says "Phase C"; that is out of date, use the Phase D recipe below. |
| Fri 11 Dec, 20:00 | Remind the user, then resume. **Rebuild target-gpu first**: the running binary predates out-of-core, and f75_*/r05x_* need `out_of_core`. Sync (from ~/git/tensor-production, old layout) simulation/src, simulation/examples, gpu/src, solver/src, runs; run `phase_d --check` on all queued files. |

**Stop procedure.** Use anchored patterns only: an unanchored pkill matched and killed the ssh shell itself once.
```bash
ssh -n gpu 'pkill -f "^/bin/bash /tmp/after_cycles.sh"; pkill -f "^./target-gpu/release/examples/phase_d"'
ssh -n gpu 'ps -eo pid,args | grep "[e]xamples/phase_" | grep -v "bash -c"'      # must print nothing
rsync -a --exclude checkpoints/ gpu:git/tensor/simulation/results/phase_d/ studies/spacetime-pumping/results/phase_d/   # iconia keeps the old layout
ssh -n gpu 'sudo -n systemctl poweroff'
```
Before stopping, note the last `checkpoint at step` lines in `run_cycles.log` and `run_rate2_cpu.log`. Runs checkpoint about every 15 min and resume automatically.

**Resume procedure for TONIGHT, 10 Dec.** The rebuild is required: iconia's binary predates the `komar` key and would reject the `r05k` and `r05f` run files. Do **not** sync the run files to iconia while an old binary is running: it reads run files lazily.
```bash
cd /home/ncn/git/tensor
cd /home/ncn/git/tensor-production   # the FROZEN production code (tag phase-d-production)
# from ~/git/tensor-production (old layout, as on iconia):
for d in simulation/runs simulation/src simulation/examples simulation/tools solver/src gpu/src; do rsync -a $d/ gpu:git/tensor/$d/; done
ssh -n gpu 'cd ~/git/tensor && CARGO_TARGET_DIR=target-gpu nice -n 5 cargo build --release -p simulation --example phase_d'
ssh -n gpu 'cd ~/git/tensor && ./target-gpu/release/examples/phase_d --check simulation/runs/phase_d/r05k_*.run simulation/runs/phase_d/r05f_*.run'
ssh -n gpu 'cd ~/git/tensor && nohup simulation/runs/phase_d/queue_cycles.sh >> simulation/results/phase_d/run_cycles.log 2>&1 < /dev/null &'
ssh -n gpu 'cd ~/git/tensor && nohup simulation/runs/phase_d/queue_rate2_cpu.sh >> simulation/results/phase_d/run_rate2_cpu.log 2>&1 < /dev/null &'
```
Check the build flags in `running_on_another_machine.md` first. RUSTFLAGS must keep `-Zautodiff=Enable` if you set it.

**Queue state at the 14:27 stop today.** Both queue scripts skip finished points.

| Queue | Order | Status |
|---|---|---|
| GPU `queue_cycles.sh` (16 threads; only one GPU process at a time, since the r2g linear partner needs 21 of 24 GiB) | `k6r05_eps5e-2` → `r05k_*` (3) → `r05c_*` (4, h = 0.149) → `r05f_*` linear, eps1e-6, eps2e-3 → `r2g_*` (6) → `r05f_eps1e-2`, `r05f_eps1e-1` | `k6r05_eps5e-2` restarts from step 0 (no checkpoint yet, about 3.3 h). Roughly: r05k about 3 h in total, r05f about 16–17 h, r2g about 4.5 h a point. |
| CPU `queue_rate2_cpu.sh` (24 threads, nice 10, RK4) | `r2c_*` | `r2c_eps1e-6` resumes from step 567 of 1309. `lin_r2c_linear` is done. About 20 h a point. |

**Uncommitted** in the tensor repo: new result CSVs and logs from today's copy (`k6r05_*`, updated `summary.csv`, logs). Commit them with the next analysis. Leave `studies/spacetime-pumping/results/phase_b/run_diag.log` uncommitted.

**Laptop:** Debian, i7 with 4 cores and 8 threads. Use `RAYON_NUM_THREADS=7` for local runs. Keep the laptop awake: the user's Remote Control session runs on it.

---

## 6. Technical conventions and gotchas

- **Toolchain.** Rust nightly (`rust-toolchain.toml`) with Enzyme autodiff (`-Zautodiff=Enable`, fat LTO).
  - Stay on plain `f64`: no custom Number or tape type.
  - The grid evolution uses finite differences.
- **Time integrators.** RK4 by default. `integrator = lsrk` (5-stage, 4th-order low-storage RK) is validated against RK4 and used for the big GPU runs.
- **Run files.** `key = value` text. Each nonlinear run in a ladder needs a linear partner (`*_linear`). The ladder tool pairs runs by prefix.
  - The writer and parser are in `studies/spacetime-pumping/src/phase_d.rs`; round-trip tests exist.
  - Add new keys there with a test.
- **`inner_jz` layout in samples.** With `komar`, each radius stores `[J_z…, J_K…, S_V…]` concatenated. This kept the checkpoint format unchanged; `write_outputs` splits it.
- **"2R" means the ring diameter** (R = 3), not 2r. The persistence window starts one ring crossing time after t_p. I once wrongly "fixed" this; don't repeat it.
- **Temporary files** go in your session scratchpad, not `/tmp` or the repo.
- **Python on downloaded data:** run with `-I`.
- **Mesh refinement is on hold** (user decision). Don't start it unasked.

---

## 6b. Review by Fable (10 Dec) — read before analysing

`REVIEW_fable.md` (repo root). Accepted. Summary:
- ν is a zero-mean oscillation at the pulse rate. The "leaky store" reading is withdrawn.
- Use the per-turn RMS, not the peak.
- S_V has no first-order part: compare S_V/J0² across ε with no subtraction.
- S_V is now tested against non-zero values.
- r05c is added as a third resolution.
- Gauge comparison is a required step.

The pass criteria for the resolution series were fixed beforehand, in the results README (last section) and plan v2.77.


## 6c. Out-of-core GPU evolution (built 10 Dec evening)

- **What it is:** run-file key `out_of_core = auto | <planes>` (needs `gpu = true`, `integrator = lsrk`). The state lives in pinned host RAM and is streamed through the GPU in x-slabs with halos: 3 planes for stepping, 4 for the linear image pass.
  - Code: `gpu::OutOfCoreZ4c`, `gpu::OutOfCoreLinear`, the slab kernels in `z4c.cu`/`linear.cu`, and the runner in `phase_c.rs`.
- **Verified:**
  - GP10 (Z4c) and GP11 (linear) are bitwise equal to in-core at slab sizes 4, 5, 7 and n.
  - End-to-end runs give identical CSVs, apart from last-digit noise in CPU-summed columns. Two identical in-core runs show the same noise (non-deterministic rayon sums).
- **Speed:**
  - Measured on iconia: GP12, `cargo test -p gpu gpu_out_of_core_throughput -- --ignored`.
  - The PCIe link is **Gen 3 x16**. Pipelined on three streams (double-buffered slabs), out-of-core reaches ~18.5 GB/s, 2.7× the in-core time at n = 201 (card shared with a production run).
  - Projection at n = 475: ~25 s per step, ~7 h per run.
- **Next optimisation (optional):** keep part of the grid resident on the GPU (~1.6×).
- **Test plan:** the full list was given to the user on 10 Dec. In short:
  - A2–A5 (integration, linear, checkpoint, speed).
  - B1–B11 (equal turns K = 3 at baseline rate, K = 4/6 at 1.5×; 2× rate focused; three-resolution series; box test; fourth resolution for Gate C; strongest pumps run to completion; storage outside the ring; σ = 1.6 pulses; N = 8 ring; gyroscope precession).
  - C12–C15 (gauge key, constraint norms, RMS in the tool, provenance).

## 7. Recent history (for context)

**Results and plan, 9–10 Dec:**
- r05 analysed (growth found).
- Spin pump: no storage.
- Weak-ε test passed.
- Komar check designed, implemented, tested and queued (plan v2.75, commit `f8eb8f9`).
- Notation-and-units table added to the plan (v2.74) and to `goal.html#notation`.

**Website, 10 Dec:**
- New logo: NS monogram over a twisted (frame-dragged) grid. Full version in the home page hero; simplified NS mark in the header and favicons.
- All of it is generated by `NumericalSolutionWWW/logo/src/make_logo.py`.
- Then the site was taken offline again at the user's request.

**Last things the user asked:**
- "Disable the website again": done.
- This handover.

Nothing else is pending except the iconia schedule and the analyses above.

## User guide (since 11 Dec 2026)

Source: `docs/guide/src/*.md` (chapter order in `SUMMARY.md`). mdBook (`cargo install mdbook`)
only renders the Markdown; `site_build.py` wraps each chapter in the website's own template
(taken from the site's `software.html` at build time), so the guide looks like the rest of the site:

```sh
cd docs/guide && mdbook build && python3 -I site_build.py book ~/git/NumericalSolutionWWW
cd ~/git/NumericalSolutionWWW && git add -A docs && git commit && git push
aws s3 sync --region eu-north-1 --only-show-errors --delete docs s3://numericalsolution.com/docs
aws cloudfront create-invalidation --distribution-id E25TF7XESKX9OZ --paths "/*"
```

Link to `docs/index.html`, never `docs/`: the CDN serves no folder index (403). Code examples in
the guide were compiled against the 0.1.0 API; recompile them when the API changes.
Zenodo: `.zenodo.json` is in the repo; the DOI needs the user to enable the repository once at
zenodo.org (GitHub login), after which each GitHub *release* gets a DOI.

## Website structure (since 11 Dec 2026)

Navigation: Home · Package (`software.html`) · Docs (`docs/`, built from `docs/guide` by `site_build.py`) ·
Verification (`verification.html`) · Studies (`studies.html`) · Roadmap (`roadmap.html`) · About.
- **Study pages:** in `studies/<name>/` (study 1: `studies/spacetime-pumping/{goal,science,plan,results,progress}.html`);
  the old top-level addresses and `programme.html` are redirects, so never edit those. **Results** holds the
  current main findings, **Progress** the dated log, newest first. When a run changes a finding, update both.
- **Verification:** update when tests or benchmarks change.
- **Roadmap:** update its status column with `roadmap_progress.md`.
- **Before deploying:** run the link check (every href/src resolves; it was 0 problems in 34 pages on 11 Dec).
