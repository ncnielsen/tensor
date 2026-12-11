# Studies

A study is a scientific question answered with the numerical-relativity package: its own
code (usually a crate that depends on the package), run files, results, analysis tools and
documents, kept apart from the package and from other studies.

| Study | Folder | Question | Status |
|---|---|---|---|
| 1. Spacetime pumping | [`spacetime-pumping/`](spacetime-pumping/) | Can a rotating pattern of light pump rotation into spacetime and make it accumulate? | Phase D under way |

## Layout of a study

```
studies/<name>/
  README.md        the question, where everything is, how to reproduce
  Cargo.toml src/ examples/   the study's crate (depends on the package crates)
  runs/            run files and queue scripts
  results/         data and write-ups (README.md per phase)
  tools/           analysis scripts
  docs/            research plan and other documents
```

## Adding a study

1. Create `studies/<name>/` with the layout above; add the crate to the workspace members in the
   top-level `Cargo.toml` (it depends on `numerical-relativity` by path and version).
2. Put user-facing material on the website under Studies (`studies.html`), with its own tab strip.
3. A study never changes the package's behaviour: package changes go through the package's tests
   and the bit-for-bit regression gate.

Package-level benchmarks (standard testbeds, black-hole tests) are not studies: see
[`../benchmarks/`](../benchmarks/).
