# Weekly plan

## Week 1

- [x] 1. CI hardening: in .github/workflows/ci.yml pin runs-on to ubuntu-24.04 (ubuntu-latest moves to Ubuntu 26 on 2026-10-19), add timeout-minutes (test: 15, calibration: 20), and a concurrency group that cancels superseded runs on the same ref.
- [x] 2. Docs wording (README: 'constraint solver'; FGD warm start guarantee reworded as per-decision). Done except the RESULTS.md evidence cell, split out as 2b.
- [x] 2b. Suite 1a report gains a "Paired by seed vs FGD at 130% load" section (mean diff +/- 95% CI and seeds better), with tests.
- [ ] 2c. In docs/RESULTS.md summary table change the suite 1a evidence cell to the paired-by-seed figure, only with numbers from a `make suite1a` report that reproduces the published table (a 4-core re-run gave b=16 +0.16 pp with 1200 status fallbacks vs the published +0.28 pp: the 500 ms solver budget is hardware-sensitive, so re-run on the original hardware or document the discrepancy first).
- [x] 3. Solve-time breakdown, Go side: Stats records pattern generation, RPC, and solver-reported wall time per solved batch; suite 1a report gains a "Solve-time breakdown" section (p50/p99). Tests.
- [x] 3b. Split solver build vs CP-SAT search time: add an optional `search_wall_s` field to PlaceResponse (regenerate Go and Python code), fill it in solver/src/gpudefrag_solver/place.py from the CP-SAT wall time, record it in mip.Stats, add a `build` (wall_s - search) and `search` column to the breakdown section. Tests on both sides.
- [x] 4. Add BenchmarkGenPatterns (mip/patterns.go genPatterns) and parallelize per-node pattern generation with a bounded goroutine pool. A test must prove the output is identical (same patterns, same order) to the serial version. Put before/after ns/op in the PR body.
- [x] 5. Make defrag restart time configurable: Restart is hard-coded to 60 in cmd/gpudefrag-sim/suite1b.go and suite2.go; add a -restart flag (default 60, unchanged behavior) and a -restart-sweep option (60,300,900) wiring into timed.DefragConfig. Tests.
- [x] 6. Model the eviction grace period in timed defrag (pods evicted terminate over a grace period, default 0 = current behavior; flag -grace, e.g. 30s, delays the blocked pod's bind). Tests.
- [x] 7. Gang warm-start: option for the MIP placer to warm-start from the better (by the batch objective) of Binpack and FGD placements, behind a flag defaulting off. Tests. Then write next week's 7 tasks into docs/WEEKLY_PLAN.md (new week heading).

## Week 2

- [x] 1. Gang-aware objective term: count free whole nodes per topology domain in the batch objective (`mip.evaluate`), behind a `Placer` flag defaulting off. Unit tests on a cluster where two placements tie on fragmentation but differ in free whole nodes.
- [x] 2. Decomposition, part 1: a pure function that splits a batch into groups of pods with disjoint candidate-node sets (union-find over `cands`). Tests: disjoint, chained and gang-linked cases. No behavior change yet.
- [x] 3. Decomposition, part 2: solve the groups from task 2 as separate solver requests concurrently, behind a flag defaulting off; merge answers and validate. Tests with a fake solver proving the merged result equals the single-request result.
- [x] 4. Solver process pool: `StartLocal` can start N solver processes and `Dial` round-robins requests across them (flag `-solver-procs`, default 1). Tests for the round-robin and shutdown.
- [x] 5. Pattern caching: memoize `genPatterns` per (node state, pod-resource multiset) within a batch so repeated pod shapes reuse results. Test identical output to uncached; benchmark ns/op in the PR body.
- [x] 6a. Cross-batch pattern cache: `Placer.CrossBatchCache` (default off, bounded by `CacheMaxEntries`) keeps the pattern cache across batches. Tests for identical output, cross-batch hits and the bound.
- [x] 6b. Pipeline pattern generation with the previous batch's solve: while the solver runs, speculatively generate (into the cross-batch cache) patterns for the next batch against the cluster state after the hint is applied, behind a flag defaulting off. Test that decisions are identical to the non-pipelined run.
- [x] 7. Investigate the ~0.6 pp GpuPacking/GpuClustering gap: `docs/design/notes/2026-11-02-packing-clustering-gap.md` records what is ruled out (score/bind device mismatch, pinned by a test) and what is unchecked. Week 3 tasks written below.

## Week 3

- [x] 1. Score normalization experiment: add an opt-in `-normalize-baselines` flag that min-max normalizes GpuPacking/GpuClustering scores (default off); report calibration deltas in the PR body without changing published numbers. Tests for the normalized ordering.
- [x] 2. GpuClustering truncation audit: unit tests that pin `used` and the four affinity tiers for hand-computed nodes, so any later change to integer arithmetic is deliberate.
- [x] 3. Calibration report: print per-seed max delta per policy in `make calib` output (currently only the worst), with a test on the formatting.
- [x] 4. First-divergence tool: `cmd/gpudefrag-sim calib -trace-placements FILE` writes (pod, node) per placement as CSV for one seed and policy; test that output is deterministic.
- [x] 5. Gang-free option in suite 2: `GangFree` is a bool tie-breaker (no weight exists), so expose it as `-gang-free` (default off) and note it in the suite 2 report header when on. Tests for the header note.
- [x] 5b. Turn the gang-free tie-breaker into a weighted objective term (`GangWeight` milli-GPU per free-whole-node-domain unit) in `mip.evaluate`, default 0 = current behavior, and expose `-gang-weight`. Tests on a cluster where the weight flips a non-tied choice.
- [x] 6. Solver budget sensitivity: record the fraction of batches that hit the time limit in `mip.Stats` and show it in the suite reports. Tests.
- [x] 7. Warm-start comparison: in the suite 1a report, add the share of batches where the solver beat its hint, split by hint source (FGD vs Binpack-or-FGD). Tests.

## Week 4

- [x] 1. Defrag sweep driver (`-grace-sweep` crossed with `-restart-sweep`, `make sweep-defrag`; one row per grid cell in the suite 1b report): a `make sweep-defrag` target (or `-sweep-grid` flag) that runs suite 1b over `-restart-sweep` x `-grace` values and writes one combined table to `results/`. Test the grid expansion and table formatting with a fake runner; do not publish numbers.
- [x] 2. Break-even report: from a sweep table, compute the smallest restart time at which defrag stops beating its no-defrag baseline on mean allocation (linear interpolation, `n/a` if never). Pure function with table-driven tests.
- [x] 3. Hysteresis visibility: count plans refused by the benefit-vs-cost rule in `timed` defrag and show the count in the suite 1b report. Tests with a cluster where the rule refuses and one where it accepts.
- [x] 4. Solver budget plumbing: expose the per-batch CP-SAT time limit as `-solver-budget-ms` in all suites (default unchanged at 500) and print the value in report headers. Tests for flag parsing and header text.
- [x] 5. Fallback accounting: in suite reports, separate "solver status fallback" from "time limit hit" batch counts and show both. Tests on `mip.Stats`.
- [x] 6. (Rewritten: the original premise was wrong, `mip.Defragmenter` sends moves to the solver as a Defrag RPC and never calls `genPatterns`, so there is no pattern cache to share.) Defrag planning cost: record the Defrag RPC wall time and solver status counts in `mip` defrag stats and show p50/p99 in the suite 1b report. Tests.
- [x] 7. Elastic-mode design note: `docs/design/notes/` entry sketching how defrag and node provisioning would be merged into one decision (inputs, objective, what the proto would need), listing open questions. Docs only; no code.

## Week 5

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Solver-budget sensitivity sweep driver: `-budget-sweep` (e.g. 250,500,1000,2000 ms) for suite 1a, one row per budget with mean allocation and the time-limit/fallback fractions from `mip.Stats`. Test grid expansion and table formatting with a fake runner; do not publish numbers.
- [x] 2. Defrag planning cost vs benefit: in the suite 1b report, add the mean Defrag RPC wall time per accepted plan next to the mean GPUs unblocked per plan. Pure formatting function with table-driven tests.
- [x] 3. Provisioning-latency model for the elastic note: add a `timed.Provisioner` interface plus a fixed-latency fake (node appears after N seconds, released on request), unused by any suite yet. Tests for latency, release and capacity accounting.
- [x] 4. Batch-level blocked-pod grouping: a pure function that groups blocked pods by shared candidate nodes (reusing the decomposition union-find), as input for batch-level provisioning decisions from the elastic note's open questions. Tests: shared node, disjoint, gang-linked.
- [x] 5. Solver response validation hardening: `mip` validation rejects a response that places a pod on a node outside its candidates or overcommits a GPU; add table-driven tests for each rejection and make sure the placer falls back to the hint (not a crash).
- [x] 6. Clustering gap (done on the pods-vs-GPUs affinity item, the only unchecked one testable locally; normalization and truncation were covered in week 3):  pick the first entry under "Not checked" in `docs/design/notes/2026-11-02-packing-clustering-gap.md` that can be tested locally and add a unit test or script that checks it; update the note with the finding (ruled out or confirmed).
- [x] 7. Limitations audit: add a test in `cmd/gpudefrag-sim` that every flag registered by the suites is documented in README or docs/RESULTS.md (flag-name grep), and document any missing flags.

## Week 6

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Docs-flag test tightening: make `TestFlagsDocumented` also fail when README documents a `-flag` that no subcommand registers (stale docs). Fix any stale mentions it finds. (Done; no stale mentions were found.)
- [x] 2. Break-even CLI: a `gpudefrag-sim breakeven -in results/sweep-defrag/report.md` subcommand that prints the break-even restart time using the existing pure function. Tests on a fixture table.
- [x] 3. Provisioner in timed sim, part 1: wire `timed.Provisioner` into the timed simulator behind `-provision-latency` (default 0 = off, no behavior change). Test that a blocked pod binds on a provisioned node after the latency.
- [x] 4. Provisioner in timed sim, part 2: report provisioned node-seconds in the suite 1b report when the flag is on. Tests for the accounting and header note.
- [x] 5. Blocked-pod grouping consumer: use the grouping function from week 5 to cap provisioned nodes per group (one node per group of blocked pods that share candidates) in the fake provisioner path. Tests.
- [x] 6. Pattern-generation profile: add a `-profile-batches N` option to suite 1a that prints per-phase mean time for the first N batches, with a test on the formatting. Docs-only numbers are not published.
- [x] 7. Model-build in Go design note: `docs/design/notes/` entry sketching building the CP-SAT model in Go versus Python (what the proto keeps, what moves, benchmarking plan). Docs only.

## Week 7

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Build-share check: a pure function and `gpudefrag-sim` option that, from the suite 1a `mip.Stats`, reports the fraction of solve wall time spent in model build (`wall_s - search_wall_s`), as the first gate in the model-build-in-Go note. Table-driven tests; no numbers published.
- [x] 2. Request recorder: `-record-requests DIR` (default off) writes each `PlaceRequest` as a binary proto file so requests can be replayed against solver variants. Test that a recorded file round-trips.
- [x] 3. Replay tool: `gpudefrag-sim replay -dir DIR` sends recorded requests to the configured solver and prints objective and status per request. Test with a fake solver.
- [x] 4. Equivalence checker: compare two replay outputs and report objective or assignment differences (for deterministic runs). Pure function with tests for equal, objective-differs and assignment-differs cases.
- [x] 5. Solver fallback accounting: show in the suite 1a report the share of batches that fell back to the hint per budget in a single table row (reuse `mip.Stats` counts). Formatting tests.
- [x] 6. KWOK v2 design note: `docs/design/notes/` entry sketching a Kubernetes scheduler plugin evaluated on KWOK (what extension points, how the Go placer is called, what is measured). Docs only.
- [x] 7. Known-simplifications audit: add a test that each "Known simplifications" bullet in docs/RESULTS.md that names a flag mentions a flag that exists, and fix any drift.

## Week 8

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Replay-diff CLI test on recorded fixtures: commit two tiny recorded `PlaceRequest` files and a golden replay-diff output; test that `replay-diff` reports equal, objective-differs and assignment-differs on them.
- [x] 2. Model-build gate decision: add a `-build-share-threshold` check (default off) to the build-share option that prints PASS/FAIL against the threshold from the model-build-in-Go note. Table-driven tests.
- [x] 3. Solver-procs report header: print `-solver-procs` and `-solver-budget-ms` together in every suite report header via one shared helper. Tests for the header text.
- [x] 4. Defrag move-count cap: `-max-moves` flag (default 0 = unlimited, no behavior change) bounding moves per defrag plan in `timed`. Tests with a plan that exceeds the cap.
- [x] 5. Provisioner release policy: release provisioned nodes once idle for N seconds (`-provision-idle-release`, default off). Tests for release timing and capacity accounting.
- [x] 6. KWOK v2 scaffolding: a `deploy/kwok/` README and a Go test-only fake of the scheduler-plugin Score call that maps a node to the placer hint, per the KWOK note. No cluster needed; tests on the mapping.
- [x] 7. Docs link check: a test that every relative link in README.md and docs/*.md points at an existing file; fix any broken links.

## Week 9

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Doc anchor check: extend the doc link test so `file.md#fragment` links must match a heading in the target file (GitHub slug rules). Table-driven tests on the slug function.
- [x] 2. Flag defaults table test: a test that every flag documented with "(default X)" in README.md or docs/RESULTS.md has that default in the registered flag set.
- [x] 3. Replay summary: `gpudefrag-sim replay` prints a final line with counts of OPTIMAL/FEASIBLE/other statuses and the mean objective. Formatting tests.
- [x] 4. Idle-release sweep: `-provision-idle-release-sweep` (comma list) running suite 1b once per value into one table. Tests on parsing and table layout.
- [x] 5. Max-moves sweep: `-max-moves-sweep` (comma list) analogous to `-restart-sweep`. Tests on parsing and table layout.
- [x] 6. KWOK scaffolding: add a fake Reserve mapping test that rejects a hint pointing at a node that no longer fits, per the KWOK note. No cluster needed.
- [x] 7. Pattern-cache stats: expose hit/miss counts from the pattern cache in `mip.Stats` and print them in the suite 1a report when the cache is on. Tests.

## Week 10

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Cache flags in the sim: `-cross-batch-cache` and `-cache-max-entries` (defaults off / 20000, unchanged behavior) wired into the suite 1a placer, so the pattern-cache section can show a cross-batch hit rate. Flag-default and wiring tests.
- [x] 2. Pipeline flag in the sim: `-pipeline` (default off, requires `-cross-batch-cache`) wiring `Placer.Pipeline`/`NextBatch` in suite 1a. Test that a flag combination without the cache is rejected.
- [x] 3. Decomposition flag in the sim: expose the group-decomposition option as `-decompose` (default off) in suites 1a/1b. Flag-default and wiring tests.
- [x] 4. Gang-aware objective flag in the sim: expose the free-whole-nodes term as `-gang-free` (default off) in suite 2. Flag-default and wiring tests.
- [x] 5. Warm-start source report: print the `Stats.ByHint` split (fgd vs binpack, improved share) as a suite 1a report section when `-warm-start-best` is on. Formatting tests. (Already shipped in #25 as `hintSection`; ticked here.)
- [x] 6. Fallback reason table: per-variant breakdown of `Stats.Fallbacks` (rpc / status / invalid) in the suite 1a report. Formatting tests.
- [x] 7. Known-simplifications flag check for new flags: extend the docs flag test so every flag added in weeks 9-10 appears in README or RESULTS with its default. Write week 11 tasks from Future work.

## Week 11

Task 2c from week 1 stays open: it needs a `make suite1a` re-run on hardware that reproduces the published table.

- [x] 1. Model-build in Go, part 1: a pure Go function that builds the pattern-selection model (variables, per-node one-hot, pod-cover constraints) as a plain struct, per docs/design/notes/2026-12-03-model-build-in-go.md. Unit tests on a 2-node, 3-pod batch with hand-checked counts. No solver call yet.
- [x] 2. Model-build in Go, part 2: a Go-side evaluator that scores a candidate assignment against the part 1 model and agrees with `mip.evaluate` on random assignments. Property-style test with a fixed seed.
- [ ] 3. Replay golden for the solver: record one tiny `PlaceRequest`, commit its expected CP-SAT status and objective, and test via `solver/` pytest that a regression changes it.
- [ ] 4. Elastic-mode note follow-up: list in docs/design/notes/2026-11-17-elastic-mode.md the exact `timed` hooks needed to merge defrag and provisioning, and a test pinning the current `DefragConfig` fields so a later change is deliberate.
- [ ] 5. KWOK scaffolding: a fake Filter-call test that rejects nodes lacking the hinted GPU count, per docs/design/notes/2026-12-09-kwok-v2.md. No cluster needed.
- [ ] 6. Pattern-cache hit-rate report: print the cross-batch hit rate per variant in the suite 1a report when `-cross-batch-cache` is on. Formatting tests.
- [ ] 7. Docs consistency: a test that every `make` target named in README.md or docs/RESULTS.md exists in the Makefile. Write week 12 tasks from Future work.
