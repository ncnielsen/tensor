# Literature watch

The package should be at the forefront of current science, not only match established codes. This folder
keeps that up to date.

**Every Monday** (user crontab, 07:13) `arxiv_watch.py` writes `digest_YYYY-MM-DD.md`: the past week's papers
in gr-qc, astro-ph.HE and physics.comp-ph that touch numerical relativity, ranked by topic keywords, each with
authors, link and the first sentences of its abstract. `seen.txt` keeps a paper from appearing twice.

**Triage** (in the next working session, recorded in `triage.md`): each relevant paper gets one line,

- **adopt** — a method or capability the package should have; proposed as a roadmap item with what it would
  take. The maintainer decides; nothing goes on the roadmap without that decision.
- **watch** — relevant, but not yet actionable (early, or needs capabilities the package does not have).
- **skip** — not about simulation methods (data analysis, population studies, …).

Studies are proposed from the same digests: a paper's open question can become a study.

    python3 arxiv_watch.py 14     # by hand: the last two weeks
