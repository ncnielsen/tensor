# f05_eps1e-2: computed on the Windows side of the GPU machine (11 Dec 2026)

- Code: tag `phase-d-production` (the frozen production code), built on Windows 11 with the MSVC toolchain;
  RTX 4090, driver 610.88, NVRTC 12.4. Run file: `f05_eps1e-2.run` (unchanged from the queue).
- Started 17:04, finished 19:42 (9517 s; the Linux siblings took 8765–9214 s); no checkpoint left.
- Why: the machine was in Windows for the evening; this point had not started on Linux. Its result is
  placed into the Linux production results before the queue resumes, so the queue skips it.
- Provenance caveat: on Windows the processor's maths library (sin, exp, …) is MSVC's, not glibc's, so
  initial data can differ from a Linux run at round-off. The GPU evolution itself equals the CPU bit for
  bit on Windows (all GP tests, verified the same day).
- Files: the result and run file as written; `summary_lines.csv` and `ffi_summary_lines.csv` are this
  point's lines of the run's summary files (line endings converted); `run_windows.log` is the runner's log.
