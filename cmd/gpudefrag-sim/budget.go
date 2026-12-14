package main

import (
	"fmt"
	"strconv"
	"strings"
)

// defaultBudgetMs is the per-batch CP-SAT time limit used when
// -solver-budget-ms is not given.
const defaultBudgetMs = 500

// budgetNote is the report-header sentence recording the solver budget, so a
// report says which budget produced its numbers.
func budgetNote(ms int) string {
	return fmt.Sprintf(". Solver budget: %d ms per batch", ms)
}

// solverNote is the report-header sentence shared by every suite: the solver
// budget and the number of solver processes, so a report records how it was
// produced.
func solverNote(procs, budgetMs int) string {
	return fmt.Sprintf("%s; solver processes: %d", budgetNote(budgetMs), procs)
}

// budgetVariants expands every gpudefrag variant without an explicit t= option
// into one variant per sweep value ("gpudefrag:b=16" -> "gpudefrag:b=16:t=250ms").
// Baselines and variants with an explicit t= are kept as is; an empty sweep is
// a no-op.
func budgetVariants(vs []string, sweep string) ([]string, error) {
	if sweep == "" {
		return vs, nil
	}
	var ms []int
	for _, s := range strings.Split(sweep, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("bad -budget-sweep value %q", s)
		}
		ms = append(ms, n)
	}
	var out []string
	for _, v := range vs {
		if !strings.HasPrefix(v, "gpudefrag") || strings.Contains(v, ":t=") {
			out = append(out, v)
			continue
		}
		for _, n := range ms {
			out = append(out, fmt.Sprintf("%s:t=%dms", v, n))
		}
	}
	return out, nil
}

// hintFallbacks sums, over seeds, the batches that fell back to the warm-start
// hint for any reason (rpc, status, invalid) and the total batch count.
func hintFallbacks(rs []runSummary) (fallbacks, batches int) {
	for _, r := range rs {
		for _, n := range r.Fallbacks {
			fallbacks += n
		}
		batches += r.Batches
	}
	return
}

// budgetSweepSection is one row per solver variant: its time limit, mean
// alloc@130%, and the shares of batches that hit the limit or fell back on
// solver status, over all seeds. Empty when no variant ran the solver.
func budgetSweepSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		if v.Limit == 0 {
			continue
		}
		var a []float64
		solved, hit, fall := 0, 0, 0
		for _, r := range results[v.Name] {
			a = append(a, r.Curve[130])
			solved += r.Solved
			hit += r.BudgetHit
			fall += r.NoSolution + r.StatusOther
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Solver budget sweep\n\n")
			fmt.Fprintf(&b, "Per time limit: mean alloc@130%% ± 95%% CI over seeds, batches stopped by the limit (FEASIBLE) of solved, status fallbacks (timeout without solution or other) as a share of all solver batches, and the batches that kept the hint after any fallback (rpc, status or invalid response).\n\n")
			fmt.Fprintf(&b, "| variant | budget ms | alloc@130%% | time limit hit / solved | share | status fallback share | batches that kept the hint (any fallback) | share |\n|---|---|---|---|---|---|---|---|\n")
		}
		m, ci := meanCI(a)
		hitS, fallS := "–", "–"
		if solved > 0 {
			hitS = fmt.Sprintf("%.1f%%", 100*float64(hit)/float64(solved))
		}
		if solved+fall > 0 {
			fallS = fmt.Sprintf("%.1f%%", 100*float64(fall)/float64(solved+fall))
		}
		fbN, fbTot := hintFallbacks(results[v.Name])
		fbS := "–"
		if fbTot > 0 {
			fbS = fmt.Sprintf("%.1f%%", 100*float64(fbN)/float64(fbTot))
		}
		fmt.Fprintf(&b, "| %s | %d | %.2f ± %.2f | %d / %d | %s | %s | %d / %d | %s |\n", v.Name, v.Limit.Milliseconds(), m, ci, hit, solved, hitS, fallS, fbN, fbTot, fbS)
	}
	return b.String()
}
