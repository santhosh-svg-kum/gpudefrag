package kwok

import (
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
}

// NewHint maps choices (parallel to pods, nil = undecided) to node names of c.
func NewHint(c *sim.Cluster, pods []model.Pod, choices []*mip.Choice) *Hint {
	h := &Hint{node: map[string]string{}, gpus: map[string][]int{}, ok: map[string]bool{}}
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
