# nr-farm

A run farm for independent simulation runs. A coordinator on your own machine hands jobs to the
machines that are free, over SSH, and brings the results back. It was built for the parameter scans of
[numerical-relativity](https://crates.io/crates/numerical-relativity), but any batch of runs whose code
lives in a git repository works.

- **Push model:** the coordinator does everything over SSH (keys only); workers hold no keys and never
  connect back. Put the machines in one private network (the scripts in `farm/vpn/` set up a
  self-hosted WireGuard network with Headscale) or use any SSH-reachable machines.
- **Code by commit:** each job names a commit of the repository you run `nr-farm add` in; the coordinator
  sends that tree (`git archive`) and the worker builds it, so every result is tied to its code.
- **Linux and Windows workers**, a CPU list or affinity per worker, low priority and no sleep while a job
  runs (for machines that are also used for other things), several jobs per worker.
- **Dependencies between jobs, priorities, cancel and retry**, and moving a job with its checkpoint to
  another machine.

```sh
cargo install nr-farm
nr-farm add job.toml      # inside the git repository of the code the job runs
nr-farm run 120           # dispatch and collect every 120 s until all jobs are done
nr-farm status
```

The machines (`~/.nr-farm/workers.toml`) and the job format are described at the top of `src/main.rs`
and in the guide chapter "Running on several machines" of
[numerical-relativity](https://numericalsolution.com/docs/). Licence: MIT OR Apache-2.0.
