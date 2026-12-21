package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

// replayRow is one parsed line of `gpudefrag-sim replay` output.
type replayRow struct {
	name, status, objective, placed string
}

// parseReplay reads the table printed by replayDir. Fields are kept as
// printed so that comparison is exact on the reported precision.
func parseReplay(r io.Reader) ([]replayRow, error) {
	var rows []replayRow
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "request |") || strings.HasPrefix(line, "summary: ") {
			continue
		}
		f := strings.Split(line, " | ")
		if len(f) != 4 {
			return nil, fmt.Errorf("line %d: want 4 fields, got %d: %q", n, len(f), line)
		}
		rows = append(rows, replayRow{f[0], f[1], f[2], f[3]})
	}
	return rows, sc.Err()
}

// diffReplays lists the differences between two replays of the same request
// set, in first-then-second file order. Placed weight is the assignment
// summary the replay table carries; a difference there means the solver
// placed a different set of pods.
func diffReplays(a, b []replayRow) []string {
	idx := make(map[string]replayRow, len(b))
	for _, r := range b {
		idx[r.name] = r
	}
	seen := make(map[string]bool, len(a))
	var out []string
	for _, x := range a {
		seen[x.name] = true
		y, ok := idx[x.name]
		if !ok {
			out = append(out, x.name+": only in first")
			continue
		}
		if x.status != y.status {
			out = append(out, fmt.Sprintf("%s: status %s -> %s", x.name, x.status, y.status))
		}
		if x.objective != y.objective {
			out = append(out, fmt.Sprintf("%s: objective %s -> %s", x.name, x.objective, y.objective))
		}
		if x.placed != y.placed {
			out = append(out, fmt.Sprintf("%s: placed weight %s -> %s", x.name, x.placed, y.placed))
		}
	}
	for _, y := range b {
		if !seen[y.name] {
			out = append(out, y.name+": only in second")
		}
	}
	return out
}

func runReplayDiff(args []string) error {
	fs := flag.NewFlagSet("replay-diff", flag.ExitOnError)
	fs.Parse(args)
	if fs.NArg() != 2 {
		return fmt.Errorf("replay-diff: usage: replay-diff FIRST.txt SECOND.txt")
	}
	var tables [2][]replayRow
	for i := range tables {
		f, err := os.Open(fs.Arg(i))
		if err != nil {
			return err
		}
		tables[i], err = parseReplay(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", fs.Arg(i), err)
		}
	}
	return reportReplayDiff(os.Stdout, tables[0], tables[1])
}

// reportReplayDiff prints the differences (or the equivalence line) to w and
// returns an error when the replays differ.
func reportReplayDiff(w io.Writer, a, b []replayRow) error {
	d := diffReplays(a, b)
	for _, l := range d {
		fmt.Fprintln(w, l)
	}
	if len(d) > 0 {
		return fmt.Errorf("%d difference(s)", len(d))
	}
	fmt.Fprintln(w, "replays are equivalent")
	return nil
}
