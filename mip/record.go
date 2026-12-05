package mip

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"

	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"

	pb "github.com/santhosh-svg-kum/gpudefrag/proto/gpudefrag/v1"
)

// RecordingSolver writes every PlaceRequest it forwards to dir as a binary
// proto file (000001.pb, 000002.pb, ...), so requests can be replayed against
// other solver variants. A failure to write is returned as an error.
type RecordingSolver struct {
	Solver
	dir string
	n   atomic.Uint64
}

func NewRecordingSolver(s Solver, dir string) (*RecordingSolver, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &RecordingSolver{Solver: s, dir: dir}, nil
}

func (r *RecordingSolver) Place(ctx context.Context, in *pb.PlaceRequest, opts ...grpc.CallOption) (*pb.PlaceResponse, error) {
	b, err := proto.Marshal(in)
	if err != nil {
		return nil, fmt.Errorf("record request: %w", err)
	}
	name := filepath.Join(r.dir, fmt.Sprintf("%06d.pb", r.n.Add(1)))
	if err := os.WriteFile(name, b, 0o644); err != nil {
		return nil, fmt.Errorf("record request: %w", err)
	}
	return r.Solver.Place(ctx, in, opts...)
}

// recordingClient records Place requests and passes Defrag and Health through.
type recordingClient struct {
	pb.SolverClient
	rec *RecordingSolver
}

func (c recordingClient) Place(ctx context.Context, in *pb.PlaceRequest, opts ...grpc.CallOption) (*pb.PlaceResponse, error) {
	return c.rec.Place(ctx, in, opts...)
}

// RecordTo makes the client write every subsequent PlaceRequest to dir.
func (c *Client) RecordTo(dir string) error {
	rec, err := NewRecordingSolver(c.SolverClient, dir)
	if err != nil {
		return err
	}
	c.SolverClient = recordingClient{SolverClient: c.SolverClient, rec: rec}
	return nil
}
