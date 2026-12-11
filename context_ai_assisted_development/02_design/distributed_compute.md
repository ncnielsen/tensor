# Distributed computing on commodity hardware (design note, 11 Dec 2026)

The broader plan on the website: numerical relativity on commodity hardware. This note fixes how
machines in different homes cooperate. Roadmap section 3y.

## Decisions (user, 11 Dec 2026)

- Machines in different locations are connected by a **self-hosted Headscale** coordination server
  with WireGuard tunnels (the open-source client pointed at our server; no third-party account).
- Access between machines is **SSH with keys only** (no password login, no SSH through the VPN
  software itself).
- A design is agreed before implementation; this note is that design.

## The constraint that shapes everything

One run cannot usefully be split across the internet. The evolution exchanges ghost layers between
neighbouring grid pieces at every Runge–Kutta stage: for a production grid (n = 339, 28 fields) about
75 MB per face per stage, against 0.05–0.5 s of computation per stage on one RTX 4090. Over a
100 Mbit/s home connection one exchange takes about 6 s. Splitting one run belongs inside a machine
(several GPUs over PCIe), possibly on a fast LAN, never over the internet.

What fits the internet are **many independent runs**: the studies are ladders of strengths,
protocols and resolutions, dozens of separate runs.

## Tier 1: the run farm (internet, heterogeneous) — first

- **Unit of work:** one run file, with the code version (git commit) and its outputs.
- **Coordinator** (`nr-farm`): the queue with priorities, dependencies (a run's linear partner first)
  and estimated cost.
- **Workers:** listed with their capabilities (CUDA / HIP / CPU), slots and etiquette. **Push model**
  (refined 11 Dec): the coordinator does everything over SSH: ships the code of the pinned commit
  (cached per commit), builds, starts the job under the worker's etiquette, polls, fetches results.
  Workers hold no keys and never connect back. (Capability benchmarks: later.)
- **Checkpoint migration:** a worker that has to stop hands its checkpoint back; another resumes it.
- **Verification by duplicates:** now and then the same segment of a job runs on two different
  workers. On the same operating system the results must be identical bit for bit; across operating
  systems they may differ in the last bits, because the platform's `sin`, `exp`, … round the last bit
  differently (measured 11 Dec: initial-data checksums differ between Linux and Windows), so mixed
  pairs are compared with a tolerance of a few units in the last place, growing as the run's own
  error growth allows. Decision (user, 11 Dec 2026): no portable maths library; round-off
  differences between platforms are accepted. (Tried and reverted the same day: a `libm`-based
  `Portable` trait gave identical checksums on Linux and Windows, at the price of renamed calls.)
- **Etiquette per machine:** priority, cores (e.g. only the CPU half a game does not use), time
  windows, pause when the owner needs the machine.
- **Transport:** WireGuard tunnels from Headscale; jobs and results over SSH (keys only); results
  stored by content hash.

## Tier 2: one run on several devices (one machine or a LAN) — later

Slab domain decomposition with halo exchange (roadmap 4a): several GPUs in one machine first, then a
GPU + CPU mix in one machine with slab sizes from measured throughput, then a fast LAN if the numbers
justify it.

## Steps

1. **Connectivity.** Headscale on the laptop (see "Hosting"); the client on the
   laptop, the RTX 4090 machine (Ubuntu) and the RX 9070 XT test machine; SSH keys only. First use: the
   AMD test run remotely.
2. ~~Portable maths~~ dropped (user decision 11 Dec): cross-platform differences at round-off are
   accepted; duplicates across platforms are compared with a tolerance.
3. **`nr-farm` minimal:** coordinator, pull workers, run files as jobs, results upload; first real
   test: the study's queue.
4. Checkpoint migration, capability matching, etiquette rules.
5. Verification by duplicates; a website section on verified commodity computing.
6. Tier 2 (with roadmap 4a).

## Hosting (user decision 11 Dec 2026)

- **Headscale runs at home on the development laptop** (Linux only, always on, and the natural place for
  the `nr-farm` coordinator too), reached through ONE router port-forward range (the home router
  accepts only one entry per internal address, as a range): ports 3478–3479, TCP and UDP. TCP 3478:
  Headscale and its relay over HTTPS (server URL with port 3478); UDP 3478: the relay's address
  discovery (STUN); UDP 3479: the laptop's own WireGuard port (client option `--port 3479`). The laptop gets
  a fixed address on the home network. No SSH port is opened to the internet; SSH runs inside the
  tunnels, keys only.
- The name under the project's domain follows the home address by a dynamic-DNS updater (the domain's
  DNS is in Route 53; a key that may change only that one record); the TLS certificate comes from
  Let's Encrypt through DNS, so no further port is needed.
- Trade-off accepted: while the laptop is away or off, machines cannot newly join or reconnect.

## Open
- Relay servers (when two machines cannot reach each other directly): Headscale's built-in relay on
  the same host, so no third-party relay is needed.
