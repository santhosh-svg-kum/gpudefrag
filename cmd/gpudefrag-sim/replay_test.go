package main

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"google.golang.org/grpc"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	pb "github.com/santhosh-svg-kum/gpudefrag/proto/gpudefrag/v1"
)

type fakeReplaySolver struct {
	seen []*pb.PlaceRequest
	fail int // 1-based call index that errors; 0 = never
}

func (f *fakeReplaySolver) Place(_ context.Context, in *pb.PlaceRequest, _ ...grpc.CallOption) (*pb.PlaceResponse, error) {
	f.seen = append(f.seen, in)
	if f.fail == len(f.seen) {
		return nil, errors.New("boom")
	}
	return &pb.PlaceResponse{Status: "OPTIMAL", Frag: float64(len(f.seen)) * 10, PlacedWeight: 7}, nil
}

func TestReplayDir(t *testing.T) {
	dir := t.TempDir()
	rec, err := mip.NewRecordingSolver(&fakeReplaySolver{}, dir)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		if _, err := rec.Place(context.Background(), &pb.PlaceRequest{}); err != nil {
			t.Fatal(err)
		}
	}
	fake := &fakeReplaySolver{fail: 2}
	var out bytes.Buffer
	n, err := replayDir(context.Background(), fake, dir, &out)
	if err != nil {
		t.Fatal(err)
	}
	if n != 3 || len(fake.seen) != 3 {
		t.Fatalf("replayed %d, solver saw %d; want 3", n, len(fake.seen))
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("want header + 3 rows, got %q", out.String())
	}
	if !strings.HasPrefix(lines[1], "000001.pb | OPTIMAL | 10.00 | 7") ||
		!strings.Contains(lines[2], "000002.pb | error: boom") ||
		!strings.HasPrefix(lines[3], "000003.pb | OPTIMAL | 30.00 | 7") {
		t.Errorf("unexpected rows:\n%s", out.String())
	}
}

func TestReplayDirEmpty(t *testing.T) {
	if _, err := replayDir(context.Background(), &fakeReplaySolver{}, t.TempDir(), &bytes.Buffer{}); err == nil {
		t.Fatal("want error for a directory with no .pb files")
	}
}
