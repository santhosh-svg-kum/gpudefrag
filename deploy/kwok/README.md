# KWOK v2 scaffolding

Status: scaffolding only. There is no cluster code here and no results. The
design is in [docs/design/notes/2026-12-09-kwok-v2.md](../../docs/design/notes/2026-12-09-kwok-v2.md).

## What is here

- `hint_test.go`: a test-only fake of the scheduler plugin's Score and Reserve
  side. `NewHint` takes a batch decision (`mip.Choice` per pod) and answers
  - `Score(pod, node)`: 100 for the node the batch chose, 0 for every other
    node, for undecided pods, and for ambiguous (duplicate) node names;
  - `GPUAnnotation(pod)`: the comma-separated GPU indices the fake device
    plugin would read from a pod annotation;
  - `Reserve(cluster, pod, node)`: re-checks a hint against the live cluster
    and rejects it if the node no longer fits, a chosen GPU no longer has the
    share free, or the node differs from the decision; binds on success.
- `score_test.go`: tests pinning that mapping.

## Not here yet

The scheduler-framework plugin, `Permit` batching, the defrag controller, the
KWOK node and Stage manifests, and the trace driver. Each is listed in the
design note; none is started.
