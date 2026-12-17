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
