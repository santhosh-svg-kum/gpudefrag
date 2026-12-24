package kwok

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/sim"
)

// MaxScore is the Score a scheduler-framework plugin returns for the node a
// batch decision chose (framework.MaxNodeScore is 100).
const MaxScore int64 = 100

// Hint is a test-only fake of the Score and Reserve side of the scheduler
// plugin described in docs/design/notes/2026-12-09-kwok-v2.md. It turns a
// batch decision from mip.Placer into the two per-pod answers the framework
// asks for: a score per candidate node, and the GPU-index annotation the fake
// device plugin reads.
type Hint struct {
	node map[string]string // pod name -> chosen node name
	gpus map[string][]int  // pod name -> chosen GPU indices
	ok   map[string]bool   // node names that map to exactly one cluster node
	res  map[string]model.PodRes
}

// NewHint maps choices (parallel to pods, nil = undecided) to node names of c.
func NewHint(c *sim.Cluster, pods []model.Pod, choices []*mip.Choice) *Hint {
	h := &Hint{node: map[string]string{}, gpus: map[string][]int{}, ok: map[string]bool{}, res: map[string]model.PodRes{}}
	seen := map[string]int{}
	for _, n := range c.Nodes {
		seen[n.Name]++
	}
	for name, k := range seen {
		h.ok[name] = k == 1
	}
	for i, ch := range choices {
		if ch == nil || i >= len(pods) || ch.Node < 0 || ch.Node >= len(c.Nodes) {
			continue
		}
		h.node[pods[i].Name] = c.Nodes[ch.Node].Name
		h.gpus[pods[i].Name] = ch.GPUs
		h.res[pods[i].Name] = pods[i].Res
	}
	return h
}

// Score returns MaxScore for the decided node and 0 for every other node,
// for undecided or unknown pods, and for ambiguous node names.
func (h *Hint) Score(pod, node string) int64 {
	if want, ok := h.node[pod]; ok && want == node && h.ok[node] {
		return MaxScore
	}
	return 0
}

// GPUAnnotation returns the comma-separated GPU indices for a decided pod.
func (h *Hint) GPUAnnotation(pod string) (string, bool) {
	g, ok := h.gpus[pod]
	if !ok {
		return "", false
	}
	s := make([]string, len(g))
	for i, v := range g {
		s[i] = strconv.Itoa(v)
	}
	return strings.Join(s, ","), true
}

// Reserve is the fake of the framework's Reserve step. The hint was computed
// against an earlier snapshot, so it re-checks the live cluster c: the pod must
// have a decision, node must be the decided node (and unambiguous), the node
// must still pass sim.Fits, and every chosen GPU must still have the pod's
// per-GPU share free. On success the pod is bound on c; on error c is unchanged
// and the plugin would fail Reserve so the pod is requeued.
func (h *Hint) Reserve(c *sim.Cluster, pod, node string) error {
	want, ok := h.node[pod]
	if !ok {
		return fmt.Errorf("pod %s has no decision", pod)
	}
	if want != node {
		return fmt.Errorf("pod %s was decided for %s, not %s", pod, want, node)
	}
	if !h.ok[node] {
		return fmt.Errorf("node name %s is ambiguous", node)
	}
	idx := -1
	for i, n := range c.Nodes {
		if n.Name == node {
			idx = i
			break
		}
	}
	if idx < 0 {
		return fmt.Errorf("node %s is gone", node)
	}
	res, gpus := h.res[pod], h.gpus[pod]
	n := c.Nodes[idx]
	if !sim.Fits(n, res) {
		return fmt.Errorf("pod %s no longer fits node %s", pod, node)
	}
	if len(gpus) != res.GpuNum {
		return fmt.Errorf("pod %s wants %d GPUs, hint has %d", pod, res.GpuNum, len(gpus))
	}
	seen := map[int]bool{}
	for _, g := range gpus {
		if g < 0 || g >= len(n.GpuLeft) || seen[g] {
			return fmt.Errorf("pod %s: bad GPU index %d on %s", pod, g, node)
		}
		seen[g] = true
		if n.GpuLeft[g] < res.GpuMilli {
			return fmt.Errorf("pod %s: GPU %d on %s has %d milli left, needs %d", pod, g, node, n.GpuLeft[g], res.GpuMilli)
		}
	}
	c.Bind(idx, res, gpus)
	return nil
}
