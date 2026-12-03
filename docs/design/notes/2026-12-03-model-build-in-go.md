# Building the CP-SAT model in Go versus Python

Status: design sketch. No code, no numbers. RESULTS.md ("Future work:
decision latency", item 2) lists "build the CP-SAT model in Go and call the C++
solver directly" as the long-term answer to the Python model-building
bottleneck. This note says what that would change and how to decide whether it
is worth doing.

## Today

`mip.Placer` generates per-node patterns in Go, sends a `PlaceRequest`
(nodes, pods, patterns, hint, budget) to the Python server, and
`solve_patterns` in `solver/src/gpudefrag_solver/place.py` builds the CP-SAT
model (one Boolean per pattern, one AddExactlyOne per node, per-pod and
per-gang cover constraints, domain variables for domain-local gangs, the
weighted objective, hints) and runs the solver. `PlaceResponse` reports
`wall_s` (whole handler) and `search_wall_s` (CP-SAT search), so
`wall_s - search_wall_s` is Python model build plus protobuf decoding.
`mip.Stats` already records pattern generation, RPC, solver wall and search
wall per batch, and suite 1a `-profile-batches N` prints their per-stage means.
That data is the input to the decision below; it is not repeated here.

## Options

1. **Status quo.** Model build stays in Python. The pool of solver processes
   (`-solver-procs`) already removes GIL contention between concurrent runs.
2. **Go builds the model, Python only solves.** Go serializes a CP-SAT
   `CpModelProto` and Python (or any host with OR-Tools) just calls
   `Solve`. Needs the CP-SAT proto (`cp_model.proto`) vendored; the Go side
   writes variables and constraints directly, skipping the per-pattern Python
   loops.
3. **Go calls the C++ solver directly (cgo).** No Python or RPC in the hot
   path. Removes the RPC and process-pool machinery for local runs, but adds a
   C++ build dependency, and CP-SAT does not ship a maintained Go API.

## What the proto keeps

The current `Place`/`Defrag` RPCs remain the pluggable solver contract in all
options: a third-party solver can still implement them. Option 2 would add a
second RPC (for example `SolveModel(CpModelProto, params)`) rather than
change `Place`. The pattern fields (`Pattern.frag`, `opens_idle`,
`Assignment`) and the response timing fields stay as they are, so reports keep
working.

## What moves

- Move to Go: the loops in `solve_patterns` that turn patterns into
  variables and constraints (per-node exactly-one, per-pod at-most-one,
  gang all-or-none and domain-local linking, objective coefficients, hints).
- Stay in Python: solver parameters, status mapping, `Defrag` (it never
  calls `genPatterns`; it has its own model) and `Health`.
- Must stay identical: the lexicographic objective scaling (`big`, the
  `opens_idle`/`idle_weight` handling) and the hint rules. These are the easy
  places for a port to drift silently.

## Benchmarking plan

1. Take per-batch `wall_s - search_wall_s` from a saturated suite 1a run
   (`-profile-batches`) and compare it with pattern generation and search time.
   If build is a small fraction of the budget, stop: the port cannot pay off.
2. Prototype option 2 for the plain-pod path only (no gangs), behind a flag
   defaulting off, and compare build time on identical recorded requests.
3. Equivalence check: replay the same request through both paths with
   `deterministic` set and assert the same objective and assignments
   (extend to gangs and domain-local gangs only after the plain path matches).
4. Only if (1) shows build is a significant share and (3) holds, consider
   option 3, and measure the gain over option 2 separately.

## Open questions

- Does the build share shrink as batches get larger, or grow? (The profile
  should be taken at more than one batch size.)
- Can symmetry and probing settings (`symmetry_level = 0`,
  `cp_model_probing_level = 0` today) be passed through unchanged in the raw
  model path?
- Who owns keeping `cp_model.proto` in sync with the OR-Tools version the
  solver image pins?
