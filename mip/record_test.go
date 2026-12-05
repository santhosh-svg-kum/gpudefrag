package mip

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/santhosh-svg-kum/gpudefrag/proto/gpudefrag/v1"
)

func TestRecordingSolverRoundTrip(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "rec")
	inner := &fakeSolver{resp: &pb.PlaceResponse{}}
	rec, err := NewRecordingSolver(inner, dir)
	if err != nil {
		t.Fatal(err)
	}
	reqs := []*pb.PlaceRequest{{}, {}}
	for i := range reqs {
		reqs[i].TimeLimitS = float64(i + 1)
		if _, err := rec.Place(context.Background(), reqs[i]); err != nil {
			t.Fatal(err)
		}
	}
	if inner.got == nil {
		t.Fatal("request was not forwarded to the inner solver")
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.pb"))
	if err != nil || len(files) != 2 {
		t.Fatalf("files = %v, err = %v; want 2 files", files, err)
	}
	for i, f := range files { // glob order is lexical; names are zero-padded
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var got pb.PlaceRequest
		if err := proto.Unmarshal(b, &got); err != nil {
			t.Fatal(err)
		}
		if !proto.Equal(&got, reqs[i]) {
			t.Errorf("file %s: got %v, want %v", f, &got, reqs[i])
		}
	}
}
