# Running on several machines

*Since release 0.5.* `nr-farm` sends independent runs, such as the points of a parameter scan or the
resolutions of a convergence test, to the machines that are free, and brings the results back. It runs
on your own machine (the coordinator) and reaches the others over SSH.

```sh
cargo install nr-farm
```

## How it works

- **Push model.** The coordinator does everything over SSH with keys: it copies the code, starts the
  build and the run, checks on it and copies the results back. Workers hold no keys and never connect to
  the coordinator.
- **Code by commit.** A job names a commit of the git repository you add it from. The coordinator sends
  that tree (`git archive`) and the worker builds it, so every result belongs to known code. Builds share
  one cache per worker.
- **One job, one folder.** Everything the job writes into its folder (`$JOB`) comes back.

## The machines

`~/.nr-farm/workers.toml` (or `$NR_FARM_DIR/workers.toml`) lists the workers:

```toml
[[worker]]
name = "gpu-box"
ssh = "gpu"                 # an SSH alias from ~/.ssh/config; omit for the coordinator itself
kinds = ["cuda", "cpu"]     # what it can run: cpu, cuda, hip
dir = "nr-farm"             # working folder, relative to the worker's home
slots = 2                   # jobs at a time
nice = 10                   # optional: lower priority
cpus = "16-31"              # optional: the CPUs the jobs may use
env = ["RAYON_NUM_THREADS=8"]

[[worker]]
name = "windows-pc"
ssh = "winbox"
kinds = ["cuda", "cpu"]
dir = "nr-farm"
windows = true              # PowerShell over SSH
affinity = "0xFF000000"     # CPU mask; with `nice` set the job runs at Idle priority
nice = 10
```

A machine that is also used for other things (a gaming PC, a laptop) can give the farm a few cores at
low priority. On Windows, the machine does not go to sleep while a job runs; nothing in its power settings
changes.

## A job

```toml
name = "tov-z4c-h0.25"
commit = "HEAD"             # resolved when added; "none": the job needs no code
requires = "cpu"            # cpu, cuda or hip
build = "cargo build --release -p nr-run"
command = "./target/release/nr-run run --out $JOB/out runs/tov_h025.toml"
inputs = []                 # files copied into $JOB first
priority = 0                # higher first
after = []                  # jobs that must be done first
```

```sh
nr-farm add job.toml        # in the repository of the code
nr-farm run 120             # dispatch and collect every 120 s until nothing is queued or running
nr-farm status
nr-farm cancel NAME         # stops a running job on its worker
nr-farm retry NAME          # a failed or cancelled job back into the queue
nr-farm migrate NAME        # a running job to another worker, resuming from its checkpoint
```

Results arrive in `~/.nr-farm/jobs/<name>/result/`. Since every `nr-run` run file checkpoints, a job that
was stopped (or moved with `migrate`) continues where it was.

## A private network

The workers only need to be reachable by SSH. For machines in different places, `farm/vpn/` in the
repository sets up a self-hosted WireGuard network (Headscale) with SSH keys only:

- `setup_server.sh` on the machine that coordinates the network: it needs one TCP port reachable from
  outside (3478; at home, one port forward on the router), a DNS name and an e-mail address for the
  certificate (`NR_VPN_NAME`, `NR_VPN_CONTACT`).
- `join.sh` on every other machine, with a one-time key from the server (`NR_VPN_SERVER`).

Test from outside before relying on it, for instance from a phone hotspot:
`curl -m 10 https://<server>:3478/key` must answer "capability version must be set". Some home routers
accept a port range but forward nothing; one port is enough, and the network then relays the traffic
through the server.
