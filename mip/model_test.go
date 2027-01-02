package mip

import (
	"math"
	"math/rand"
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

// TestModelScoreAgreesWithEvaluate draws random feasible selections (fixed
// seed) and checks the model's score equals mip.evaluate on the same
// assignment, with empty-pattern nodes passed as "other" so evaluate touches
// the same node set.
func TestModelScoreAgreesWithEvaluate(t *testing.T) {
	nodes := []*model.NodeRes{
		model.NewNode("a", 4000, 1<<20, 2, "V100"),
		model.NewNode("b", 4000, 1<<20, 2, "V100"),
		model.NewNode("c", 2000, 1<<20, 0, ""),
	}
	c := sim.NewCluster(nodes)
	pods := []model.Pod{
		{Name: "p0", Res: model.PodRes{MilliCPU: 1000, MemMiB: 1, GpuNum: 1, GpuMilli: 500}},
		{Name: "p1", Res: model.PodRes{MilliCPU: 1000, MemMiB: 1, GpuNum: 1, GpuMilli: 300}},
		{Name: "p2", Res: model.PodRes{MilliCPU: 1000, MemMiB: 1, GpuNum: 1, GpuMilli: 1000}},
		{Name: "p3", Res: model.PodRes{MilliCPU: 1000, MemMiB: 1}},
		{Name: "p4", Res: model.PodRes{MilliCPU: 1000, MemMiB: 1}},
	}
	typ := []frag.TargetPod{
		{Res: model.PodRes{MilliCPU: 1000, GpuNum: 1, GpuMilli: 1000}, Pct: 0.5},
		{Res: model.PodRes{MilliCPU: 1000, GpuNum: 1, GpuMilli: 500}, Pct: 0.5},
	}
	cand := []int{0, 1, 2, 3, 4}
	var pats []pattern
	for n := range nodes {
		pats = append(pats, genPatterns(c, n, cand, pods, typ, 3, 100)...)
	}
	m := buildModel(pats)
	rng := rand.New(rand.NewSource(7))
	for iter := 0; iter < 200; iter++ {
		used := map[int]bool{}
		sel := make([]int, len(m.Nodes))
		a := make([]*choice, len(pods))
		var other []*choice
		for k, n := range m.Nodes {
			group := m.OneHot[k]
			v := group[rng.Intn(len(group))]
			for _, p := range m.Vars[v].Pods {
				if used[p] {
					v = group[0] // empty pattern is always first
					break
				}
			}
			sel[k] = v
			for i, p := range m.Vars[v].Pods {
				used[p] = true
				a[p] = &choice{node: n, gpus: pats[v].gpus[i]}
			}
			if len(m.Vars[v].Pods) == 0 {
				other = append(other, &choice{node: n})
			}
		}
		w, f, ok := m.score(sel, pods)
		if !ok {
			t.Fatalf("iter %d: feasible selection rejected", iter)
		}
		we, fe := evaluate(c, pods, a, other, typ)
		if w != we || math.Abs(f-fe) > 1e-6 {
			t.Fatalf("iter %d: model (%d, %v) != evaluate (%d, %v)", iter, w, f, we, fe)
		}
	}
}

func TestModelScoreRejectsInfeasible(t *testing.T) {
	pats := twoNodeThreePod()
	m := buildModel(pats)
	pods := make([]model.Pod, 3)
	for i := range pods {
		pods[i].Res = model.PodRes{MilliCPU: 1000, MemMiB: 1}
	}
	if _, _, ok := m.score([]int{0}, pods); ok {
		t.Fatal("wrong length accepted")
	}
	if _, _, ok := m.score([]int{m.OneHot[1][0], m.OneHot[0][0]}, pods); ok {
		t.Fatal("variable from another node's one-hot accepted")
	}
	// the same single pod on both nodes covers it twice
	var single [2]int
	for k := range m.Nodes {
		for _, v := range m.OneHot[k] {
			if len(m.Vars[v].Pods) == 1 && m.Vars[v].Pods[0] == 0 {
				single[k] = v
			}
		}
	}
	if _, _, ok := m.score(single[:], pods); ok {
		t.Fatal("pod covered twice accepted")
	}
}
