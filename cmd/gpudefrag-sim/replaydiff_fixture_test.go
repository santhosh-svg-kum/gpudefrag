package main

import (
	"bytes"
	"context"
	"flag"
	"os"
	"path/filepath"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"

	pb "github.com/santhosh-svg-kum/gpudefrag/proto/gpudefrag/v1"
)

var updateReplayFixtures = flag.Bool("update-replay-fixtures", false, "rewrite testdata/replay fixtures and goldens")

// variantSolver answers deterministically from the request shape: objective
// is 10 per pod, placed weight is the pod weight sum. objDelta and wDelta
// perturb them to mimic a solver variant.
type variantSolver struct {
	objDelta float64
	wDelta   int64
}

func (v variantSolver) Place(_ context.Context, in *pb.PlaceRequest, _ ...grpc.CallOption) (*pb.PlaceResponse, error) {
	var w int64
	for _, p := range in.Pods {
		w += p.Weight
	}
	return &pb.PlaceResponse{Status: "OPTIMAL", Frag: float64(len(in.Pods))*10 + v.objDelta, PlacedWeight: w + v.wDelta}, nil
}

func fixtureRequests() map[string]*pb.PlaceRequest {
	node := &pb.Node{Id: 0, CpuLeft: 8, MemLeft: 16, GpuLeft: []int64{1000, 1000}}
	pod := func(id int32, milli, weight int64) *pb.Pod {
		return &pb.Pod{Id: id, Cpu: 1, Mem: 1, GpuNum: 1, GpuMilli: milli, Candidates: []int32{0}, Weight: weight}
	}
	return map[string]*pb.PlaceRequest{
		"000001.pb": {Nodes: []*pb.Node{node}, Pods: []*pb.Pod{pod(1, 500, 3), pod(2, 500, 4)}},
		"000002.pb": {Nodes: []*pb.Node{node}, Pods: []*pb.Pod{pod(1, 250, 1), pod(2, 250, 2), pod(3, 1000, 5)}},
	}
}

func replayFixture(t *testing.T, s variantSolver) (string, []replayRow) {
	t.Helper()
	var out bytes.Buffer
	if _, err := replayDir(context.Background(), s, filepath.Join("testdata", "replay", "requests"), &out); err != nil {
		t.Fatal(err)
	}
	rows, err := parseReplay(bytes.NewReader(out.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	return out.String(), rows
}

// TestReplayDiffRecordedFixtures replays two committed recorded requests
// against solver variants and pins replay-diff's report in golden files.
func TestReplayDiffRecordedFixtures(t *testing.T) {
	base, objDiff, asgDiff := variantSolver{}, variantSolver{objDelta: 1.5}, variantSolver{wDelta: -2}
	cases := []struct {
		name   string
		other  variantSolver
		golden string
		differ bool
	}{
		{"equal", base, "diff_equal.golden", false},
		{"objective differs", objDiff, "diff_objective.golden", true},
		{"assignment differs", asgDiff, "diff_assignment.golden", true},
	}
	if *updateReplayFixtures {
		dir := filepath.Join("testdata", "replay", "requests")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, req := range fixtureRequests() {
			b, err := proto.MarshalOptions{Deterministic: true}.Marshal(req)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, a := replayFixture(t, base)
	for _, c := range cases {
		_, b := replayFixture(t, c.other)
		var got bytes.Buffer
		err := reportReplayDiff(&got, a, b)
		if (err != nil) != c.differ {
			t.Errorf("%s: err = %v, want differ=%v", c.name, err, c.differ)
		}
		path := filepath.Join("testdata", "replay", c.golden)
		if *updateReplayFixtures {
			if err := os.WriteFile(path, got.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		want, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Bytes(), want) {
			t.Errorf("%s: got\n%s\nwant\n%s", c.name, got.String(), want)
		}
	}
}
