package kwok

import (
	"testing"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/sim"
)

func testCluster() *sim.Cluster {
	return sim.NewCluster([]*model.NodeRes{
		{Name: "kwok-node-0", GpuType: "A", GpuLeft: []int64{model.Milli, model.Milli}},
		{Name: "kwok-node-1", GpuType: "A", GpuLeft: []int64{model.Milli, model.Milli}},
	})
}

func TestScoreMapsChosenNodeOnly(t *testing.T) {
	c := testCluster()
	pods := []model.Pod{{Name: "p0"}, {Name: "p1"}, {Name: "p2"}}
	choices := []*mip.Choice{{Node: 1, GPUs: []int{0}}, {Node: 0, GPUs: []int{1}}, nil}
	h := NewHint(c, pods, choices)

	cases := []struct {
		pod, node string
		want      int64
	}{
		{"p0", "kwok-node-1", MaxScore},
		{"p0", "kwok-node-0", 0},
		{"p1", "kwok-node-0", MaxScore},
		{"p1", "kwok-node-1", 0},
		{"p2", "kwok-node-0", 0}, // undecided pod: no preference
		{"p2", "kwok-node-1", 0},
		{"unknown", "kwok-node-0", 0},
		{"p0", "no-such-node", 0},
	}
	for _, tc := range cases {
		if got := h.Score(tc.pod, tc.node); got != tc.want {
			t.Errorf("Score(%s,%s)=%d want %d", tc.pod, tc.node, got, tc.want)
		}
	}
}

func TestGPUAnnotation(t *testing.T) {
	c := testCluster()
	pods := []model.Pod{{Name: "p0"}, {Name: "p1"}}
	h := NewHint(c, pods, []*mip.Choice{{Node: 0, GPUs: []int{0, 1}}, nil})
	if got, ok := h.GPUAnnotation("p0"); !ok || got != "0,1" {
		t.Errorf("p0 annotation = %q,%v want \"0,1\",true", got, ok)
	}
	if _, ok := h.GPUAnnotation("p1"); ok {
		t.Error("undecided pod must have no annotation")
	}
}

func TestDuplicateNodeNamesAreAmbiguous(t *testing.T) {
	c := sim.NewCluster([]*model.NodeRes{{Name: "n"}, {Name: "n"}})
	h := NewHint(c, []model.Pod{{Name: "p"}}, []*mip.Choice{{Node: 1}})
	if got := h.Score("p", "n"); got != 0 {
		t.Errorf("ambiguous node name must score 0, got %d", got)
	}
}

func reserveFixture() (*sim.Cluster, *Hint) {
	c := testCluster()
	pods := []model.Pod{
		{Name: "a", Res: model.PodRes{GpuNum: 1, GpuMilli: model.Milli}},
		{Name: "b", Res: model.PodRes{GpuNum: 1, GpuMilli: model.Milli}},
		{Name: "c", Res: model.PodRes{GpuNum: 1, GpuMilli: 500}},
	}
	choices := []*mip.Choice{{Node: 0, GPUs: []int{0}}, {Node: 0, GPUs: []int{0}}, nil}
	return c, NewHint(c, pods, choices)
}

func TestReserveAcceptsFittingHint(t *testing.T) {
	c, h := reserveFixture()
	if err := h.Reserve(c, "a", "kwok-node-0"); err != nil {
		t.Fatalf("Reserve: %v", err)
	}
	if got := c.Nodes[0].GpuLeft[0]; got != 0 {
		t.Errorf("GPU 0 left = %d, want 0 after reserve", got)
	}
}

func TestReserveRejectsStaleHint(t *testing.T) {
	c, h := reserveFixture()
	// "a" and "b" were both hinted onto GPU 0 of node 0. After "a" binds, "b"'s
	// hint is stale and must be rejected without touching the cluster.
	if err := h.Reserve(c, "a", "kwok-node-0"); err != nil {
		t.Fatal(err)
	}
	used := c.UsedGpuMilli()
	if err := h.Reserve(c, "b", "kwok-node-0"); err == nil {
		t.Fatal("stale hint accepted")
	}
	if c.UsedGpuMilli() != used || c.Nodes[0].GpuLeft[1] != model.Milli {
		t.Error("rejected Reserve changed the cluster")
	}
}

func TestReserveRejectsMismatches(t *testing.T) {
	c, h := reserveFixture()
	cases := []struct{ name, pod, node string }{
		{"undecided pod", "c", "kwok-node-0"},
		{"unknown pod", "zzz", "kwok-node-0"},
		{"different node", "a", "kwok-node-1"},
		{"missing node", "a", "gone"},
	}
	for _, tc := range cases {
		if err := h.Reserve(c, tc.pod, tc.node); err == nil {
			t.Errorf("%s: want error", tc.name)
		}
	}
	if c.UsedGpuMilli() != 0 {
		t.Error("rejected Reserve changed the cluster")
	}
}

func TestReserveRejectsNodeThatNoLongerFits(t *testing.T) {
	c := sim.NewCluster([]*model.NodeRes{{Name: "n0", GpuType: "A", CPULeft: 1000, GpuLeft: []int64{model.Milli}}})
	pods := []model.Pod{{Name: "p", Res: model.PodRes{MilliCPU: 2000, GpuNum: 1, GpuMilli: 100}}}
	h := NewHint(c, pods, []*mip.Choice{{Node: 0, GPUs: []int{0}}})
	if err := h.Reserve(c, "p", "n0"); err == nil {
		t.Fatal("pod needing more CPU than left was reserved")
	}
}

func TestReserveRejectsBadGPUIndex(t *testing.T) {
	c := testCluster()
	res := model.PodRes{GpuNum: 1, GpuMilli: 100}
	h := NewHint(c, []model.Pod{{Name: "p", Res: res}, {Name: "q", Res: model.PodRes{GpuNum: 2, GpuMilli: 100}}},
		[]*mip.Choice{{Node: 0, GPUs: []int{7}}, {Node: 0, GPUs: []int{1, 1}}})
	for _, p := range []string{"p", "q"} {
		if err := h.Reserve(c, p, "kwok-node-0"); err == nil {
			t.Errorf("%s: bad GPU hint accepted", p)
		}
	}
}
