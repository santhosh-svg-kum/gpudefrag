package mip

import (
	"reflect"
	"testing"

	"github.com/santhosh-svg-kum/gpudefrag/frag"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/sim"
)

// twoNodeThreePod: each node fits any two of the three 1000m CPU pods, so
// each node has 1 empty + 3 singles + 3 pairs = 7 patterns.
func twoNodeThreePod() []pattern {
	nodes := []*model.NodeRes{
		model.NewNode("a", 2000, 1<<20, 0, ""),
		model.NewNode("b", 2000, 1<<20, 0, ""),
	}
	c := sim.NewCluster(nodes)
	pods := make([]model.Pod, 3)
	for i := range pods {
		pods[i] = model.Pod{Name: string(rune('x' + i)), Res: model.PodRes{MilliCPU: 1000, MemMiB: 1}}
	}
	typ := []frag.TargetPod{{Res: model.PodRes{MilliCPU: 1000, GpuNum: 1, GpuMilli: 1000}, Pct: 1}}
	var pats []pattern
	for n := range nodes {
		pats = append(pats, genPatterns(c, n, []int{0, 1, 2}, pods, typ, 3, 100)...)
	}
	return pats
}

func TestBuildModelCounts(t *testing.T) {
	pats := twoNodeThreePod()
	m := buildModel(pats)
	if len(m.Vars) != 14 {
		t.Fatalf("want 14 variables, got %d", len(m.Vars))
	}
	if !reflect.DeepEqual(m.Nodes, []int{0, 1}) {
		t.Fatalf("nodes = %v", m.Nodes)
	}
	for k, n := range m.Nodes {
		if len(m.OneHot[k]) != 7 {
			t.Fatalf("node %d one-hot has %d vars, want 7", n, len(m.OneHot[k]))
		}
		for _, v := range m.OneHot[k] {
			if m.Vars[v].Node != n {
				t.Fatalf("var %d in node %d's one-hot belongs to node %d", v, n, m.Vars[v].Node)
			}
		}
	}
	// each pod is in 3 patterns per node (its single and two pairs)
	for pod := 0; pod < 3; pod++ {
		if got := len(m.Cover[pod]); got != 6 {
			t.Fatalf("pod %d covered by %d vars, want 6", pod, got)
		}
		for _, v := range m.Cover[pod] {
			found := false
			for _, p := range m.Vars[v].Pods {
				found = found || p == pod
			}
			if !found {
				t.Fatalf("var %d listed under pod %d does not contain it", v, pod)
			}
		}
	}
	if len(m.Cover) != 3 {
		t.Fatalf("cover has %d pods, want 3", len(m.Cover))
	}
}

func TestBuildModelEmpty(t *testing.T) {
	m := buildModel(nil)
	if len(m.Vars) != 0 || len(m.Nodes) != 0 || len(m.Cover) != 0 {
		t.Fatalf("empty input should give an empty model: %+v", m)
	}
}
