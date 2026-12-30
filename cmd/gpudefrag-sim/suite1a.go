package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/santhosh-svg-kum/gpudefrag/calib"
	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/trace"
	"github.com/santhosh-svg-kum/gpudefrag/workload"
)

// variant is a baseline name or "gpudefrag:b=<batch>:t=<time limit>[:k=<cands>]".
type variant struct {
	Name  string
	Batch int
	Limit time.Duration
	K     int
	Idle  float64
	Warm  bool // warm-start from the better of FGD and Binpack
}

func parseVariant(s string) (variant, error) {
	return parseVariantBudget(s, defaultBudgetMs)
}

// parseVariantBudget is parseVariant with the CP-SAT budget (ms) used by
// gpudefrag variants that carry no explicit t= option.
func parseVariantBudget(s string, budgetMs int) (variant, error) {
	parts := strings.Split(s, ":")
	v := variant{Name: s, Batch: 1}
	if parts[0] != "gpudefrag" {
		return v, nil
	}
	v.Batch, v.Limit, v.K = 16, time.Duration(budgetMs)*time.Millisecond, 16
	for _, p := range parts[1:] {
		k, val, ok := strings.Cut(p, "=")
		if !ok {
			return v, fmt.Errorf("bad variant option %q", p)
		}
		var err error
		switch k {
		case "b":
			v.Batch, err = strconv.Atoi(val)
		case "t":
			v.Limit, err = time.ParseDuration(val)
		case "k":
			v.K, err = strconv.Atoi(val)
		case "i":
			v.Idle, err = strconv.ParseFloat(val, 64)
		case "w":
			v.Warm = val == "1"
		default:
			err = fmt.Errorf("unknown option %q", k)
		}
		if err != nil {
			return v, err
		}
	}
	return v, nil
}

type runSummary struct {
	Seed         int64     `json:"seed"`
	Curve        []float64 `json:"-"`
	FinalAlloc   float64   `json:"final_alloc_pct"`
	FailedGpuPct float64   `json:"failed_gpu_pct"` // unplaced GPU demand / capacity
	Improved     int       `json:"improved_batches"`
	Batches      int       `json:"batches"`
	Fallbacks    map[string]int
	SolveP50     float64              `json:"solve_p50_ms"`
	SolveP99     float64              `json:"solve_p99_ms"`
	Stages       map[string]stageTime `json:"solve_stages_ms,omitempty"`
	Profile      map[string]float64   `json:"first_batches_mean_ms,omitempty"`
	// BuildShare is the fraction of solver wall time spent building the model
	// (valid when HasBuildShare).
	BuildShare    float64                  `json:"build_share,omitempty"`
	HasBuildShare bool                     `json:"has_build_share,omitempty"`
	Solved        int                      `json:"solved_batches,omitempty"`
	BudgetHit     int                      `json:"budget_hit_batches,omitempty"`
	NoSolution    int                      `json:"timeout_no_solution_batches,omitempty"`
	StatusOther   int                      `json:"other_status_fallback_batches,omitempty"`
	ByHint        map[string]mip.HintStats `json:"by_hint,omitempty"`
	CacheHits     int                      `json:"pattern_cache_hits,omitempty"`
	CacheMisses   int                      `json:"pattern_cache_misses,omitempty"`
	WallS         float64                  `json:"wall_s"`
}

func runSuite1a(args []string) error {
	fs := flag.NewFlagSet("suite1a", flag.ExitOnError)
	data := fs.String("data", "data", "data directory")
	out := fs.String("out", "results/suite1a", "output directory")
	variants := fs.String("variants", "FGD,BestFit,gpudefrag:b=1:t=500ms,gpudefrag:b=16:t=500ms", "comma-separated variants")
	seedLo := fs.Int64("seed-from", 42, "first seed")
	seedHi := fs.Int64("seed-to", 51, "last seed")
	parallel := fs.Int("parallel", 5, "concurrent runs")
	solverDir := fs.String("solver-dir", "solver", "python solver project")
	solverProcs := fs.Int("solver-procs", 1, "solver processes to start locally (requests are round-robined)")
	addr := fs.String("solver", "", "solver address (default: start one locally)")
	budgetMs := fs.Int("solver-budget-ms", defaultBudgetMs, "CP-SAT time limit per batch in ms for gpudefrag variants without an explicit t= option")
	budgetSweep := fs.String("budget-sweep", "", "comma-separated CP-SAT time limits in ms (e.g. 250,500,1000,2000): run each gpudefrag variant without t= once per value and add a budget sweep table")
	profileBatches := fs.Int("profile-batches", 0, "if > 0, add a section with the mean time of each solve stage over each run's first N solved batches")
	buildShareThreshold := fs.Float64("build-share-threshold", 0, "with -build-share: print PASS/FAIL per variant for mean build share >= this fraction (0 = off); the first gate in docs/design/notes/2026-12-03-model-build-in-go.md")
	showBuildShare := fs.Bool("build-share", false, "add a section with the share of solver wall time spent building the CP-SAT model (gate for moving model build to Go)")
	recordDir := fs.String("record-requests", "", "if set, write every PlaceRequest sent to the solver into this directory as binary proto files (for replay against solver variants)")
	cache := registerCacheFlags(fs)
	decompose := registerDecomposeFlag(fs)
	fs.Parse(args)
	if err := cache.validate(); err != nil {
		return err
	}
	if *profileBatches < 0 {
		return fmt.Errorf("-profile-batches must be >= 0, got %d", *profileBatches)
	}
	if *budgetMs <= 0 {
		return fmt.Errorf("-solver-budget-ms must be positive, got %d", *budgetMs)
	}

	nodes, err := trace.LoadOpenbNodes(filepath.Join(*data, "openb", "openb_node_list_gpu_node.csv"))
	if err != nil {
		return err
	}
	pods, err := trace.LoadOpenbPods(filepath.Join(*data, "openb", "openb_pod_list_default.csv"))
	if err != nil {
		return err
	}
	typical := workload.TypicalPods(pods)
	var totalGpus int64
	for _, n := range nodes {
		totalGpus += int64(n.GpuNum())
	}
	var vs []variant
	needSolver := false
	names, err := budgetVariants(strings.Split(*variants, ","), *budgetSweep)
	if err != nil {
		return err
	}
	for _, s := range names {
		v, err := parseVariantBudget(s, *budgetMs)
		if err != nil {
			return err
		}
		vs = append(vs, v)
		needSolver = needSolver || strings.HasPrefix(s, "gpudefrag")
	}
	var client *mip.Client
	if needSolver {
		if *addr == "" {
			a, stop, err := mip.StartLocalN(context.Background(), *solverDir, *solverProcs)
			if err != nil {
				return err
			}
			defer stop()
			*addr = a
		}
		if client, err = mip.Dial(*addr); err != nil {
			return err
		}
		defer client.Close()
		if *recordDir != "" {
			if err := client.RecordTo(*recordDir); err != nil {
				return err
			}
		}
	}
	cpWorkers := max(1, runtime.NumCPU() / *parallel)

	type job struct {
		v    variant
		seed int64
	}
	results := map[string][]runSummary{}
	var mu sync.Mutex
	var errs []error
	jobs := make(chan job)
	var wg sync.WaitGroup
	for w := 0; w < *parallel; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				t0 := time.Now()
				cfg := calib.RunConfig{Nodes: nodes, Pods: pods, Policy: j.v.Name, Seed: j.seed, Ratio: 1.3}
				var pl *mip.Placer
				if strings.HasPrefix(j.v.Name, "gpudefrag") {
					pl = &mip.Placer{Solver: client, Typical: typical, K: j.v.K, TimeLimit: j.v.Limit, Deterministic: true, Workers: cpWorkers, IdleWeight: j.v.Idle, WarmStartBest: j.v.Warm}
					cache.apply(pl)
					decompose.apply(pl)
					cfg.Placer, cfg.Batch = pl, j.v.Batch
				}
				r, err := calib.RunDetailed(cfg)
				mu.Lock()
				if err != nil {
					errs = append(errs, err)
					mu.Unlock()
					continue
				}
				c := calib.Discretize(r.Samples, totalGpus)
				last := r.Samples[len(r.Samples)-1]
				s := runSummary{Seed: j.seed, Curve: c[:], WallS: time.Since(t0).Seconds(),
					FinalAlloc:   100 * float64(last.Used) / float64(totalGpus*model.Milli),
					FailedGpuPct: 100 * float64(r.FailedMilli) / float64(totalGpus*model.Milli)}
				if pl != nil {
					s.Improved, s.Batches, s.Fallbacks = pl.Stats.Improved, pl.Stats.Batches, pl.Stats.Fallbacks
					s.SolveP50, s.SolveP99 = pctl(pl.Stats.SolveWall, 0.5), pctl(pl.Stats.SolveWall, 0.99)
					s.Stages = stageTimes(pl.Stats)
					s.Profile = firstBatchMeans(pl.Stats, *profileBatches)
					s.BuildShare, s.HasBuildShare = buildShare(pl.Stats)
					s.Solved, s.BudgetHit = pl.Stats.Solved, pl.Stats.BudgetHit
					s.NoSolution, s.StatusOther = pl.Stats.NoSolution, pl.Stats.StatusOther
					s.ByHint = pl.Stats.ByHint
					s.CacheHits, s.CacheMisses = pl.Stats.CacheHits, pl.Stats.CacheMisses
				}
				results[j.v.Name] = append(results[j.v.Name], s)
				fmt.Fprintf(os.Stderr, "  %-28s seed %d: final %.2f%% (%.0fs)\n", j.v.Name, j.seed, s.FinalAlloc, s.WallS)
				mu.Unlock()
			}
		}()
	}
	for _, v := range vs {
		for s := *seedLo; s <= *seedHi; s++ {
			jobs <- job{v, s}
		}
	}
	close(jobs)
	wg.Wait()
	if len(errs) > 0 {
		return errors.Join(errs...)
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	for _, rs := range results {
		sort.Slice(rs, func(a, b int) bool { return rs[a].Seed < rs[b].Seed })
	}
	b, _ := json.MarshalIndent(results, "", "  ")
	if err := os.WriteFile(filepath.Join(*out, "runs.json"), b, 0o644); err != nil {
		return err
	}
	report := suite1aReport(vs, results, *seedLo, *seedHi, *budgetMs, *solverProcs)
	if *budgetSweep != "" {
		report += budgetSweepSection(vs, results)
	}
	report += profileSection(vs, results, *profileBatches)
	report += cacheSection(vs, results)
	if *showBuildShare {
		report += buildShareSection(vs, results, *buildShareThreshold)
	}
	fmt.Print(report)
	return os.WriteFile(filepath.Join(*out, "report.md"), []byte(report), 0o644)
}

func suite1aReport(vs []variant, results map[string][]runSummary, lo, hi int64, budgetMs, solverProcs int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Suite 1a — openb default, FGD protocol (arrival-only, 130%% load)\n\n")
	fmt.Fprintf(&b, "Seeds %d–%d, mean ± 95%% CI. Allocation = allocated GPU / cluster GPU at the given arrived load.%s\n\n", lo, hi, solverNote(solverProcs, budgetMs))
	fmt.Fprintf(&b, "| variant | alloc@100%% | alloc@120%% | alloc@130%% | final alloc %% | unplaced GPU demand %% of cap | improved batches | solve p50 / p99 ms | fallbacks |\n")
	fmt.Fprintf(&b, "|---|---|---|---|---|---|---|---|---|\n")
	for _, v := range vs {
		rs := results[v.Name]
		col := func(f func(r runSummary) float64) string {
			x := make([]float64, len(rs))
			for i, r := range rs {
				x[i] = f(r)
			}
			m, ci := meanCI(x)
			return fmt.Sprintf("%.2f ± %.2f", m, ci)
		}
		at := func(k int) func(r runSummary) float64 { return func(r runSummary) float64 { return r.Curve[k] } }
		imp, bat := 0, 0
		var p50, p99 float64
		fb := map[string]int{}
		for _, r := range rs {
			imp += r.Improved
			bat += r.Batches
			p50, p99 = max(p50, r.SolveP50), max(p99, r.SolveP99)
			for k, n := range r.Fallbacks {
				fb[k] += n
			}
		}
		impS, solveS, fbS := "–", "–", "–"
		if bat > 0 {
			impS = fmt.Sprintf("%d / %d", imp, bat)
			solveS = fmt.Sprintf("%.0f / %.0f", p50, p99)
			fbS = fmt.Sprint(fb)
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", v.Name, col(at(100)), col(at(120)), col(at(130)),
			col(func(r runSummary) float64 { return r.FinalAlloc }), col(func(r runSummary) float64 { return r.FailedGpuPct }), impS, solveS, fbS)
	}
	b.WriteString(pairedSection(vs, results))
	b.WriteString(breakdownSection(vs, results))
	b.WriteString(budgetSection(vs, results))
	b.WriteString(hintSection(vs, results))
	b.WriteString(fallbackSection(vs, results))
	return b.String()
}

// budgetSection reports, per solver variant, the share of solved batches
// where the time limit stopped CP-SAT before it proved optimality (status
// FEASIBLE), summed over seeds. A high share means the result depends on
// hardware speed. Empty when no variant solved a batch or fell back on status.
func budgetSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		solved, hit, noSol, other := 0, 0, 0, 0
		for _, r := range results[v.Name] {
			solved += r.Solved
			hit += r.BudgetHit
			noSol += r.NoSolution
			other += r.StatusOther
		}
		if solved+noSol+other == 0 {
			continue
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Solver budget\n\n")
			fmt.Fprintf(&b, "Batches where the time limit stopped the search before optimality was proven (status FEASIBLE), over all seeds. The last two columns split the `status` fallbacks: the time limit expired with no feasible answer (UNKNOWN), or any other non-usable status (INFEASIBLE, MODEL_INVALID, ...).\n\n")
			fmt.Fprintf(&b, "| variant | budget hit / solved | share | timeout, no solution | other status fallback |\n|---|---|---|---|---|\n")
		}
		share := "–"
		if solved > 0 {
			share = fmt.Sprintf("%.1f%%", 100*float64(hit)/float64(solved))
		}
		fmt.Fprintf(&b, "| %s | %d / %d | %s | %d | %d |\n", v.Name, hit, solved, share, noSol, other)
	}
	return b.String()
}

// hintSection reports, per solver variant and hint source, the share of
// batches where the solver beat its warm-start hint, summed over seeds.
// Empty when no variant has hint data.
func hintSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		tot := map[string]mip.HintStats{}
		for _, r := range results[v.Name] {
			for src, h := range r.ByHint {
				t := tot[src]
				t.Batches += h.Batches
				t.Improved += h.Improved
				tot[src] = t
			}
		}
		for _, src := range []string{"fgd", "binpack"} {
			t := tot[src]
			if t.Batches == 0 {
				continue
			}
			if b.Len() == 0 {
				fmt.Fprintf(&b, "\n## Solver vs warm-start hint\n\n")
				fmt.Fprintf(&b, "Batches where the solver's answer beat its hint by the batch objective, split by hint source (binpack = Binpack beat FGD under `w=1`), over all seeds.\n\n")
				fmt.Fprintf(&b, "| variant | hint | beat hint / batches | share |\n|---|---|---|---|\n")
			}
			fmt.Fprintf(&b, "| %s | %s | %d / %d | %.1f%% |\n", v.Name, src, t.Improved, t.Batches, 100*float64(t.Improved)/float64(t.Batches))
		}
	}
	return b.String()
}

// stageTime is one solve stage's p50/p99 over a run's batches, in ms.
type stageTime struct {
	P50 float64 `json:"p50"`
	P99 float64 `json:"p99"`
}

// solveStages lists the breakdown stages in report order.
var solveStages = []string{"pattern gen", "rpc", "solver", "build", "search"}

func stageTimes(s mip.Stats) map[string]stageTime {
	st := func(d []time.Duration) stageTime { return stageTime{pctl(d, 0.5), pctl(d, 0.99)} }
	build := make([]time.Duration, len(s.SolverWall))
	for i, w := range s.SolverWall {
		if i < len(s.SearchWall) {
			build[i] = max(w-s.SearchWall[i], 0)
		}
	}
	return map[string]stageTime{"pattern gen": st(s.PatternWall), "rpc": st(s.RPCWall), "solver": st(s.SolverWall),
		"build": st(build), "search": st(s.SearchWall)}
}

// firstBatchMeans is the mean (ms) of each solve stage over the first n
// recorded batches (all of them if fewer); nil when n <= 0 or nothing was
// recorded. Early batches see the emptiest cluster, so their cost differs
// from the p50/p99 over the whole run.
func firstBatchMeans(s mip.Stats, n int) map[string]float64 {
	if n <= 0 || len(s.SolverWall) == 0 && len(s.RPCWall) == 0 && len(s.PatternWall) == 0 {
		return nil
	}
	mean := func(d []time.Duration) float64 {
		d = d[:min(n, len(d))]
		if len(d) == 0 {
			return 0
		}
		var t time.Duration
		for _, x := range d {
			t += x
		}
		return float64(t) / float64(len(d)) / float64(time.Millisecond)
	}
	solver, search := mean(s.SolverWall), mean(s.SearchWall)
	return map[string]float64{"pattern gen": mean(s.PatternWall), "rpc": mean(s.RPCWall),
		"solver": solver, "build": max(solver-search, 0), "search": search}
}

// buildShare returns the fraction of total solver-reported wall time spent
// building the model (wall minus search, clamped at 0), weighted by batch
// time. ok is false when no batch recorded both times.
func buildShare(s mip.Stats) (share float64, ok bool) {
	var build, total time.Duration
	for i, w := range s.SolverWall {
		if i >= len(s.SearchWall) {
			break
		}
		build += max(w-s.SearchWall[i], 0)
		total += w
	}
	if total <= 0 {
		return 0, false
	}
	return float64(build) / float64(total), true
}

// buildShareSection reports each solver variant's model-build share of solver
// wall time, averaged over seeds. Empty when no variant recorded it.
// With threshold > 0 each row also gets PASS (share >= threshold, so the
// model-build port could pay off) or FAIL (stop, per the design note).
func buildShareGate(share, threshold float64) string {
	if threshold <= 0 {
		return ""
	}
	if share >= threshold {
		return "PASS"
	}
	return "FAIL"
}

func buildShareSection(vs []variant, results map[string][]runSummary, threshold float64) string {
	var b strings.Builder
	for _, v := range vs {
		var sum float64
		n := 0
		for _, r := range results[v.Name] {
			if r.HasBuildShare {
				sum += r.BuildShare
				n++
			}
		}
		if n == 0 {
			continue
		}
		if b.Len() == 0 {
			b.WriteString("\n## Model-build share of solver wall time (mean over seeds)\n\n| variant | build share |")
			if threshold > 0 {
				fmt.Fprintf(&b, " gate (>= %.1f%%) |\n|---|---|---|\n", 100*threshold)
			} else {
				b.WriteString("\n|---|---|\n")
			}
		}
		mean := sum / float64(n)
		if threshold > 0 {
			fmt.Fprintf(&b, "| %s | %.1f%% | %s |\n", v.Name, 100*mean, buildShareGate(mean, threshold))
		} else {
			fmt.Fprintf(&b, "| %s | %.1f%% |\n", v.Name, 100*mean)
		}
	}
	return b.String()
}

// profileSection reports, per variant, each stage's mean (ms) over the first
// n batches, averaged across seeds. Empty when n <= 0 or nothing was recorded.
func profileSection(vs []variant, results map[string][]runSummary, n int) string {
	if n <= 0 {
		return ""
	}
	var b strings.Builder
	for _, v := range vs {
		sum, runs := map[string]float64{}, 0
		for _, r := range results[v.Name] {
			if len(r.Profile) == 0 {
				continue
			}
			runs++
			for k, x := range r.Profile {
				sum[k] += x
			}
		}
		if runs == 0 {
			continue
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Solve-time profile, first %d batches (mean ms, over seeds)\n\n", n)
			fmt.Fprintf(&b, "| variant | %s |\n|---|%s\n", strings.Join(solveStages, " | "), strings.Repeat("---|", len(solveStages)))
		}
		fmt.Fprintf(&b, "| %s |", v.Name)
		for _, k := range solveStages {
			fmt.Fprintf(&b, " %.0f |", sum[k]/float64(runs))
		}
		b.WriteString("\n")
	}
	return b.String()
}

// breakdownSection reports each solve stage's p50 / p99 (ms), the worst
// across seeds like the main table's solve column. Empty when no variant
// recorded stages.
func breakdownSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		agg := map[string]stageTime{}
		for _, r := range results[v.Name] {
			for k, t := range r.Stages {
				a := agg[k]
				agg[k] = stageTime{max(a.P50, t.P50), max(a.P99, t.P99)}
			}
		}
		if len(agg) == 0 {
			continue
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Solve-time breakdown (p50 / p99 ms, worst seed)\n\n")
			fmt.Fprintf(&b, "`solver` is the wall time the solver reports (`build` + `search`); `search` is CP-SAT time only; `rpc` is the Go-side round trip including it.\n\n")
			fmt.Fprintf(&b, "| variant | %s |\n|---|%s\n", strings.Join(solveStages, " | "), strings.Repeat("---|", len(solveStages)))
		}
		fmt.Fprintf(&b, "| %s |", v.Name)
		for _, k := range solveStages {
			fmt.Fprintf(&b, " %.0f / %.0f |", agg[k].P50, agg[k].P99)
		}
		b.WriteString("\n")
	}
	return b.String()
}

// cacheSection reports the pattern-cache hit rate per variant, summed over
// seeds. Empty when no variant did a cache lookup.
func cacheSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		var hits, misses int
		for _, r := range results[v.Name] {
			hits += r.CacheHits
			misses += r.CacheMisses
		}
		if hits+misses == 0 {
			continue
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Pattern cache\n\n")
			fmt.Fprintf(&b, "Per-node pattern lookups summed over seeds; a hit reuses patterns for a node with the same resource state and candidate pod shapes.\n\n")
			fmt.Fprintf(&b, "| variant | hits / lookups | hit rate |\n|---|---|---|\n")
		}
		fmt.Fprintf(&b, "| %s | %d / %d | %.1f%% |\n", v.Name, hits, hits+misses, 100*float64(hits)/float64(hits+misses))
	}
	return b.String()
}

// pairedSection compares each variant with FGD seed by seed at 130% load:
// mean difference in allocation points, its 95% CI, and the number of seeds
// where the variant is strictly better. Empty when FGD was not run.
func pairedSection(vs []variant, results map[string][]runSummary) string {
	base := map[int64]float64{}
	for _, r := range results["FGD"] {
		base[r.Seed] = r.Curve[130]
	}
	if len(base) == 0 {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\n## Paired by seed vs FGD at 130%% load\n\n")
	fmt.Fprintf(&b, "Difference in alloc@130%% (variant − FGD, pp), mean ± 95%% CI over seeds, and seeds where the variant is better.\n\n")
	fmt.Fprintf(&b, "| variant | mean diff (pp) | seeds better |\n|---|---|---|\n")
	for _, v := range vs {
		if v.Name == "FGD" {
			continue
		}
		var d []float64
		wins := 0
		for _, r := range results[v.Name] {
			if f, ok := base[r.Seed]; ok {
				d = append(d, r.Curve[130]-f)
				if r.Curve[130] > f {
					wins++
				}
			}
		}
		m, ci := meanCI(d)
		fmt.Fprintf(&b, "| %s | %+.2f ± %.2f | %d/%d |\n", v.Name, m, ci, wins, len(d))
	}
	return b.String()
}

func meanCI(x []float64) (float64, float64) {
	n := float64(len(x))
	if n == 0 {
		return math.NaN(), math.NaN()
	}
	var m float64
	for _, v := range x {
		m += v
	}
	m /= n
	if n < 2 {
		return m, 0
	}
	var ss float64
	for _, v := range x {
		ss += (v - m) * (v - m)
	}
	t := map[int]float64{2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}[int(n)]
	if t == 0 {
		t = 1.96
	}
	return m, t * math.Sqrt(ss/(n-1)) / math.Sqrt(n)
}

func pctl(d []time.Duration, q float64) float64 {
	if len(d) == 0 {
		return 0
	}
	s := append([]time.Duration(nil), d...)
	sort.Slice(s, func(a, b int) bool { return s[a] < s[b] })
	return float64(s[min(len(s)-1, int(q*float64(len(s))))].Microseconds()) / 1000
}

// fallbackSection reports, per solver variant, why batches fell back to the
// warm-start hint (rpc, status, invalid), summed over seeds. Empty when no
// variant fell back.
func fallbackSection(vs []variant, results map[string][]runSummary) string {
	var b strings.Builder
	for _, v := range vs {
		tot := map[string]int{}
		for _, r := range results[v.Name] {
			for k, n := range r.Fallbacks {
				tot[k] += n
			}
		}
		n := tot["rpc"] + tot["status"] + tot["invalid"]
		if n == 0 {
			continue
		}
		if b.Len() == 0 {
			fmt.Fprintf(&b, "\n## Fallback reasons\n\n")
			fmt.Fprintf(&b, "Batches that kept the warm-start hint, by reason, over all seeds: the solver RPC failed (rpc), the solver returned no usable status (status; see the budget table for the split), or its answer failed validation (invalid).\n\n")
			fmt.Fprintf(&b, "| variant | rpc | status | invalid | total |\n|---|---|---|---|---|\n")
		}
		fmt.Fprintf(&b, "| %s | %d | %d | %d | %d |\n", v.Name, tot["rpc"], tot["status"], tot["invalid"], n)
	}
	return b.String()
}
