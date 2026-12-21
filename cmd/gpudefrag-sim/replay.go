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
	var statuses []string
	var objs []float64
	errs := 0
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
			errs++
			continue
		}
		statuses = append(statuses, resp.Status)
		objs = append(objs, resp.Frag)
		fmt.Fprintf(w, "%s | %s | %.2f | %d\n", name, resp.Status, resp.Frag, resp.PlacedWeight)
	}
	fmt.Fprintln(w, replaySummary(statuses, objs, errs))
	return len(files), nil
}

// replaySummary formats the final replay line: request count, status counts
// and the mean objective over the requests that got a response.
func replaySummary(statuses []string, objs []float64, errs int) string {
	opt, feas, other := 0, 0, 0
	for _, st := range statuses {
		switch st {
		case "OPTIMAL":
			opt++
		case "FEASIBLE":
			feas++
		default:
			other++
		}
	}
	mean := "-"
	if len(objs) > 0 {
		sum := 0.0
		for _, o := range objs {
			sum += o
		}
		mean = fmt.Sprintf("%.2f", sum/float64(len(objs)))
	}
	return fmt.Sprintf("summary: %d requests, OPTIMAL=%d FEASIBLE=%d other=%d error=%d, mean objective %s",
		len(statuses)+errs, opt, feas, other, errs, mean)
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
