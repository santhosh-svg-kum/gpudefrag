# gpudefrag

[![ci](https://github.com/santhosh-svg-kum/gpudefrag/actions/workflows/ci.yml/badge.svg)](https://github.com/santhosh-svg-kum/gpudefrag/actions/workflows/ci.yml)

**Solver-backed GPU scheduling, with reproducible benchmarks against published baselines.**

gpudefrag places GPU pods with a constraint solver (OR-Tools CP-SAT). Three
pieces do the work:

- **Batch placement.** gpudefrag optimizes FGD's own fragmentation measure
  ([Weng et al., USENIX ATC '23](https://www.usenix.org/conference/atc23/presentation/weng))
  jointly over a batch of pending pods, instead of greedily one pod at a time.
- **FGD warm start.** Each solve starts from FGD's answer. gpudefrag validates
  every solver result and keeps whichever of the two is better, so each batch
  decision is **never worse than FGD by the batch objective** (this is a
  per-decision guarantee, not a long-run one; see
  [RESULTS.md](docs/RESULTS.md) section 2).
- **Demand-driven defragmentation.** When a pending pod is blocked only
  because free GPUs are scattered, gpudefrag finds the cheapest set of
  migrations that frees room for it. A migration's cost is the work lost
  since the pod's last checkpoint plus restart time.

It also handles gang (all-or-nothing) jobs with topology domains, and comes
with a discrete-event simulator for comparing schedulers on real traces.

> Status: v1 is a research prototype and simulator. A Kubernetes
> integration (scheduler plugin plus descheduler-style controller on a KWOK
> shadow cluster) is planned for v2.

## Results

Full tables, paired statistics, and caveats are in
[`docs/RESULTS.md`](docs/RESULTS.md). Numbers there are copied from the
generated reports.

- **Faithful baselines.** All six FGD baselines reproduce FGD's published
  curves within ±1.0 pp (FGD itself within 0.10 pp).
- **Beats FGD on FGD's own benchmark.** Batches of 16 reach +0.28 pp GPU
  allocation at 130% load (10 seeds, non-overlapping CIs).
- **Beats FGD under timed overload.** +0.31 ± 0.17 pp allocation at offered
  load 1.1, on held-out seeds.
- **Defrag recovers capacity under overload.** +2.64 ± 2.12 pp allocation
  over Volcano-style binpack in the Helios gang backtest at 1.5× load.
- **Negative results, reported.** gpudefrag loses to FGD with slack capacity
  (load 0.9) and does not beat binpack on gang workloads. Both are diagnosed
  in RESULTS.md, with planned fixes.

## Reproduce

Requirements: Go ≥ 1.25, [uv](https://docs.astral.sh/uv/), about 10 cores.

```bash
make data      # fetch traces (checksum-pinned): Alibaba openb, FGD reference curves, Helios
make test      # Go + Python tests
make calib     # calibration gate: our baselines vs FGD's published curves (±1.0 pp)
make suite1a   # FGD protocol on openb (arrival-only, 130% load), 10 seeds
make suite1b   # timed synthetic workload from openb, with defrag
make suite2    # Helios Venus gang-training backtest with topology domains
```

### Command-line flags

`gpudefrag-sim` has the subcommands `calib`, `suite1a`, `suite1b` and `suite2`.
The `make` targets above use the defaults. Run `gpudefrag-sim <subcommand> -h`
for defaults. Every flag is checked against this file and RESULTS.md by a test.

- Common to all: `-data`, `-out`, `-seed-from` / `-seed-to` (not suite 2).
- `calib`: `-policies`, `-tol` (gate tolerance, 1.0 pp), `-workers`,
  `-normalize-baselines` (experiment, default off), `-trace-placements FILE`
  (CSV of one policy and one seed, for finding the first divergence).
- Variants and runs (suites 1a, 1b, 2): `-variants`, `-parallel`,
  `-solver` (address; default starts one locally), `-solver-dir`,
  `-solver-procs` (local solver processes, round-robined),
  `-solver-budget-ms` (CP-SAT limit per batch, default 500).
- Suite 1a: `-budget-sweep` (one row per budget).
- Suite 1a: `-profile-batches N` (mean time of each solve stage over each run's first N batches).
- Suite 1a: `-build-share` (share of solver wall time spent building the model). `-build-share-threshold F` adds a PASS/FAIL gate column (mean share >= F; 0 = off).
- Suite 1a: `-cross-batch-cache` (keep the pattern cache across batches; default off) and `-cache-max-entries` (reset bound for that cache, default 20000) and `-pipeline` (needs `-cross-batch-cache`; warms the cache for the next batch while the solver runs, decisions unchanged; default off).
- Suites 1a and 1b: `-decompose` (solve groups of pods with disjoint candidate nodes as separate concurrent solver requests; default off).
- Suite 1a: `-record-requests DIR` (write each solver `PlaceRequest` to DIR as a binary proto file; default off).
- `gpudefrag-sim replay -dir DIR` (send recorded requests to the solver, print status and objective per request; also `-solver`, `-solver-dir`).
- `gpudefrag-sim replay-diff A.txt B.txt` (compare two saved `replay` outputs; prints status, objective and placed-weight differences and exits non-zero if any).
- Suite 1b: `-loads`, `-cluster-frac`, `-max-dur`, `-warmup`, `-measure`, `-batch`.
- Suite 2: `-cluster`, `-compress`, `-windows`, `-domain`, `-batch`.
- Objective (suites 1b, 2): `-obj-gpu-weight`, `-idle-weight`, `-warm-best`
  (warm start from the better of FGD and Binpack). Suite 2 only: `-gang-weight`,
  `-gang-free`. All default to the published behavior.
- Defrag (suites 1b, 2): `-restart` (seconds, default 60), `-grace` (eviction
  grace seconds, default 0), `-restart-sweep` and `-grace-sweep` (suite 1b
  crosses them; `make sweep-defrag`), `-max-moves` (refuse plans migrating more
  pods than this, default 0 = unlimited; `-max-moves-sweep 0,2,4` in suite 1b
  runs each `+defrag` variant once per cap, crossed with the other sweeps).
- `-provision-latency` (suites 1b, 2; seconds, default 0 = off): request a copy
  of the first node for each pending pod that fits nowhere; it becomes
  schedulable after the latency. Allocation is still averaged over the
  original capacity. Provisioned nodes are never released by default;
  `-provision-idle-release SECONDS` releases one after it has been completely
  free that long and stops billing it; `-provision-idle-release-sweep 0,60,300`
  (suite 1b) runs every variant once per value, one row each in the
  provisioned-capacity table. `-provision-group-cap` (default off)
  requests one node per group of blocked pods that share candidate nodes
  instead of one per pod.
- `gpudefrag-sim breakeven -in results/sweep-defrag/report.md` reads a sweep
  report and prints, per defrag variant and grace period, the smallest swept
  restart time at which defrag stops beating its no-defrag baseline on mean
  allocation (linear interpolation; `n/a` if it wins at every swept value).

## How it works

```
                 ┌───────────────── Go ──────────────────────────────┐
 trace ──► workload ──► timed DES (event heap, virtual clock)        │
 (openb,   (FGD order,   │  busy-server scheduler: decide on a snapshot,
  Helios)   synthetic)   │  bind at t+latency, revalidate, back off on conflict
                         ▼                                           │
                 Decider ── baselines: Random DotProd GpuClustering  │
                    │                  GpuPacking BestFit FGD Binpack│
                    └─ mip.Placer:  FGD hint ─► candidates ─► patterns
                         │            (exact frag per node subset)   │
                         ▼                                           │
                 gRPC (proto/gpudefrag/v1/solver.proto) ───────────────┘
                         ▼
                 Python solver service (OR-Tools CP-SAT)
                   Place:  pick one pattern per node, each pod at most once,
                           gangs all-or-nothing, domain-local gangs in one domain;
                           maximize placed GPU, then minimize fragmentation
                   Defrag: min-cost migrations (<= K) that let a blocked pod fit
```

The design decisions that matter:

- **Calibration before comparison.** The baselines are ports of FGD's
  Apache-2.0 simulator, including integer score truncation and its
  lexicographic tie-break. `make calib` must reproduce FGD's published curves
  within ±1.0 pp before any comparison is published. The tolerance is never
  loosened to make a run pass.
- **Pattern (column) formulation.** A direct CP-SAT model of FGD
  fragmentation (reified per-GPU thresholds) could not beat its own warm
  start within 2 s. Go instead enumerates, per node, every subset of up to 3
  batch pods with its exact fragmentation. CP-SAT then solves a small set
  packing over those subsets, which is how cutting-stock problems are usually
  solved.
- **Trust nothing the solver says.** Go replays every answer against the
  cluster (device capacity, GPU count, candidates, gang wholeness, domains)
  and falls back to FGD on errors, timeouts, or invalid output. Every
  fallback is counted by reason.
- **Latency is modeled, not hidden.** The simulator charges measured decision
  time as virtual time (the busy-server model). A slow solver therefore shows
  up as queueing delay.
- **Defragmentation is demand-driven.** It runs only when a pod is blocked by
  fragmentation. It is rate limited, capped at K moves, priced by lost work
  since checkpoint, and guarded by hysteresis. Gang pods are never moved.

## Limitations

- These are simulations. Absolute numbers will differ in production; use them
  to rank configurations, not to predict exact behavior.
- Suite 1b is synthetic. openb's timestamps are snapshot-like (peak
  concurrency is about 1% of capacity), so the timed workload resamples
  openb's (pod, duration) pairs under Poisson arrivals.
- Suite 2's topology (4-node domains) is synthetic, because Helios does not
  publish rack layout.
- GPU sharing is modeled as milli-GPU, as in FGD. MIG and MPS are not modeled.
- Two baselines (GpuPacking, GpuClustering) reproduce about 0.6 pp below
  FGD's published curves. That is inside the gate, but not yet explained.

## Layout

| path | what |
|---|---|
| `model/`, `frag/` | resources, FGD fragmentation measure |
| `trace/`, `workload/` | openb and Helios loaders, FGD submission order, synthetic generator |
| `sched/` | baseline policies, gang placement |
| `sim/`, `timed/` | cluster state, event engine, timed simulator, defrag execution |
| `mip/` | solver client: placer, pattern generation, defragmenter, validation |
| `calib/` | FGD-protocol runner and calibration gate |
| `solver/` | Python CP-SAT service (`uv run pytest` for its tests) |
| `cmd/gpudefrag-sim` | `calib`, `suite1a`, `suite1b`, `suite2` |
| `docs/` | `RESULTS.md` (benchmarks), `design/` (spec and per-milestone plans) |

## License and attribution

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The baseline and
fragmentation logic is ported from
[hkust-adsl/kubernetes-scheduler-simulator](https://github.com/hkust-adsl/kubernetes-scheduler-simulator)
(Apache-2.0). The traces are
[Alibaba clusterdata](https://github.com/alibaba/clusterdata) (openb) and
[HeliosData](https://github.com/S-Lab-System-Group/HeliosData) (CC-BY-4.0).
They are downloaded on demand and never redistributed.
