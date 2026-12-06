package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"

	"google.golang.org/protobuf/proto"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	pb "github.com/santhosh-svg-kum/gpudefrag/proto/gpudefrag/v1"
)

// replayDir sends every *.pb PlaceRequest in dir (in name order) to s and
// writes one table row per request: file, status, objective, placed weight.
// A solver error is reported in the row and does not stop the replay.
// It returns the number of requests replayed.
func replayDir(ctx context.Context, s mip.Solver, dir string, w io.Writer) (int, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.pb"))
	if err != nil {
		return 0, err
	}
	if len(files) == 0 {
		return 0, fmt.Errorf("%s: no .pb request files found", dir)
	}
	sort.Strings(files)
	fmt.Fprintln(w, "request | status | objective | placed weight")
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			return 0, err
		}
		req := &pb.PlaceRequest{}
		if err := proto.Unmarshal(b, req); err != nil {
			return 0, fmt.Errorf("%s: %w", f, err)
		}
		name := filepath.Base(f)
		resp, err := s.Place(ctx, req)
		if err != nil {
			fmt.Fprintf(w, "%s | error: %v | - | -\n", name, err)
			continue
		}
		fmt.Fprintf(w, "%s | %s | %.2f | %d\n", name, resp.Status, resp.Frag, resp.PlacedWeight)
	}
	return len(files), nil
}

func runReplay(args []string) error {
	fs := flag.NewFlagSet("replay", flag.ExitOnError)
	dir := fs.String("dir", "", "directory of recorded PlaceRequest .pb files (from suite 1a -record-requests)")
	addr := fs.String("solver", "", "solver address (default: start one locally)")
	solverDir := fs.String("solver-dir", "solver", "python solver project")
	fs.Parse(args)
	if *dir == "" {
		return fmt.Errorf("replay: -dir is required")
	}
	if *addr == "" {
		a, stop, err := mip.StartLocalN(context.Background(), *solverDir, 1)
		if err != nil {
			return err
		}
		defer stop()
		*addr = a
	}
	client, err := mip.Dial(*addr)
	if err != nil {
		return err
	}
	defer client.Close()
	_, err = replayDir(context.Background(), client, *dir, os.Stdout)
	return err
}
