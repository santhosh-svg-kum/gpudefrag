package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/sched"
	"github.com/santhosh-svg-kum/gpudefrag/timed"
	"github.com/santhosh-svg-kum/gpudefrag/trace"
	"github.com/santhosh-svg-kum/gpudefrag/workload"
)

type run1b struct {
	ProvisionOn bool    `json:"provision_on,omitempty"`
	Provisioned int     `json:"provisioned,omitempty"`
	ProvNodeSec float64 `json:"provisioned_node_seconds,omitempty"`
	Variant     string  `json:"variant"`
	Load        float64 `json:"load"`
	Seed        int64   `json:"seed"`
	P50, P95    float64 // GPU pending latency, seconds
	P99         float64
	Alloc       float64     `json:"alloc_pct"`
	Unplaced    int         `json:"unplaced"`
	PendingBy   map[int]int `json:"pending_by_gpus"`
	Conflicts   int         `json:"bind_conflicts"`
	Plans       int         `json:"defrag_plans"`
	Migrations  int         `json:"migrations"`
	// Defrag RPC wall time (ms, per run) and solver status counts.
	DefragRPCP50     float64        `json:"defrag_rpc_p50_ms"`
	DefragRPCP99     float64        `json:"defrag_rpc_p99_ms"`
	DefragRPCTotalMs float64        `json:"defrag_rpc_total_ms"`
	UnblockedGpu     float64        `json:"unblocked_gpus"`
	DefragStatus     map[string]int `json:"defrag_status,omitempty"`
	LostGpuH         float64        `json:"lost_gpu_hours"`
	Rejected         map[string]int
	SolveP99         float64        `json:"solve_p99_ms"`
	Batches          int            `json:"batches"`
	Improved         int            `json:"improved_batches"`
	Fallbacks        map[string]int `json:"fallbacks"`
	WallS            float64        `json:"wall_s"`
}

func runSuite1b(args []string) error {
	fs := flag.NewFlagSet("suite1b", flag.ExitOnError)
	data := fs.String("data", "data", "data directory")
	out := fs.String("out", "results/suite1b", "output directory")
	variants := fs.String("variants", "FGD,BestFit,gpudefrag,FGD+defrag,gpudefrag+defrag", "comma-separated variants")
	loads := fs.String("loads", "0.9,1.0,1.1", "offered GPU loads")
	frac := fs.Float64("cluster-frac", 0.125, "stratified fraction of openb nodes to simulate")
	maxDur := fs.Duration("max-dur", 2*time.Hour, "cap on job durations")
	warm := fs.Duration("warmup", 2*time.Hour, "warm-up excluded from metrics")
	measure := fs.Duration("measure", 6*time.Hour, "measurement window")
	seedLo := fs.Int64("seed-from", 42, "first seed")
	seedHi := fs.Int64("seed-to", 46, "last seed")
	batch := fs.Int("batch", 16, "pods per scheduling session")
	budgetMs := fs.Int("solver-budget-ms", defaultBudgetMs, "CP-SAT time limit per batch in ms for gpudefrag variants")
	objW := fs.Float64("obj-gpu-weight", 1, "gpudefrag objective: GPU weight for typical classes (FGD gpuResWeight); 0 = FGD's count weighting")
	idle := fs.Float64("idle-weight", -1, "gpudefrag penalty (milli-GPU) for opening an idle node; <0 lexicographic, 0 off")
	decompose := registerDecomposeFlag(fs)
	warmBest := fs.Bool("warm-best", false, "gpudefrag warm-starts from the better of FGD and Binpack placements (default: FGD only)")
	parallel := fs.Int("parallel", 5, "concurrent runs")
	solverDir := fs.String("solver-dir", "solver", "python solver project")
	solverProcs := fs.Int("solver-procs", 1, "solver processes to start locally (requests are round-robined)")
	addr := fs.String("solver", "", "solver address (default: start one locally)")
	restart := fs.Float64("restart", 60, "seconds a migrated pod spends restarting under +defrag variants")
	grace := fs.Float64("grace", 0, "eviction grace period in seconds: victims hold resources and the blocked pod binds this much later under +defrag variants")
	provLatency := fs.Float64("provision-latency", 0, "seconds to provision a node (a copy of the first node) for each pending pod that fits nowhere; 0 = off (no behavior change)")
	provGroupCap := fs.Bool("provision-group-cap", false, "with -provision-latency, request one node per group of blocked pods that share candidate nodes instead of one per pod; default off (no behavior change)")
	provIdle := fs.Float64("provision-idle-release", 0, "with -provision-latency, release a provisioned node after it has been completely free this many seconds; 0 = never release (no behavior change)")
	restartSweep := fs.String("restart-sweep", "", "comma-separated restart times (e.g. 60,300,900): run each +defrag variant once per value (overrides -restart)")
	idleSweep := fs.String("provision-idle-release-sweep", "", "comma-separated idle-release seconds (e.g. 0,60,300; 0 = never): run every variant once per value, one table row each; requires -provision-latency (overrides -provision-idle-release)")
	maxMoves := fs.Int("max-moves", 0, "refuse defrag plans that migrate more than this many pods (0 = unlimited)")
	movesSweep := fs.String("max-moves-sweep", "", "comma-separated move caps (e.g. 0,2,4; 0 = unlimited): run each +defrag variant once per value, crossed with the restart/grace sweeps (overrides -max-moves)")
	graceSweep := fs.String("grace-sweep", "", "comma-separated grace periods (e.g. 0,30): crossed with -restart-sweep, one run per +defrag variant per cell (overrides -grace)")
	fs.Parse(args)
	if *budgetMs <= 0 {
		return fmt.Errorf("-solver-budget-ms must be positive, got %d", *budgetMs)
	}
	if err := checkIdleSweep(*idleSweep, *provLatency); err != nil {
		return err
	}

	allNodes, err := trace.LoadOpenbNodes(filepath.Join(*data, "openb", "openb_node_list_gpu_node.csv"))
	if err != nil {
		return err
	}
	nodes := workload.SubsetNodes(rand.New(rand.NewSource(7)), allNodes, *frac)
	base, err := trace.LoadOpenbJobs(filepath.Join(*data, "openb", "openb_pod_list_default.csv"))
	if err != nil {
		return err
	}
	var basePods []model.Pod
	for _, j := range base {
		basePods = append(basePods, j.Pod)
	}
	typical := workload.TypicalPods(basePods)
	objTypical := workload.TypicalPodsWeighted(basePods, *objW)
	var capMilli int64
	for _, nd := range nodes {
		capMilli += int64(nd.GpuNum()) * model.Milli
	}

	var client *mip.Client
	if strings.Contains(*variants, "gpudefrag") || strings.Contains(*variants, "defrag") {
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
	}
	cpWorkers := max(1, runtime.NumCPU() / *parallel)

	type job struct {
		variant string
		load    float64
		seed    int64
	}
	var mu sync.Mutex
	var runs []run1b
	jobs := make(chan job)
	var wg sync.WaitGroup
	for w := 0; w < *parallel; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				t0 := time.Now()
				window := (*warm + *measure).Seconds()
				n := int(workload.ArrivalRate(base, capMilli, j.load, maxDur.Seconds()) * window)
				arrivals := workload.Synthesize(rand.New(rand.NewSource(j.seed)), base, capMilli, j.load, n, maxDur.Seconds())
				cfg := timed.Config{Nodes: nodes, Jobs: arrivals, Batch: *batch, MeasureFrom: warm.Seconds(), DrainLimit: 1}
				jv, idleRel := splitIdle(j.variant, *provIdle)
				cfg.Provision = provisionConfig(*provLatency, *provGroupCap, idleRel)
				jv, mvs := splitMoves(jv, *maxMoves)
				vname, rst, grc := splitVariant(jv, *restart, *grace)
				name, defrag := strings.CutSuffix(vname, "+defrag")
				var pl *mip.Placer
				switch name {
				case "gpudefrag":
					pl = &mip.Placer{Solver: client, Typical: typical, K: 16, TimeLimit: time.Duration(*budgetMs) * time.Millisecond, Deterministic: true, Workers: cpWorkers, IdleWeight: *idle, ObjectiveTypical: objTypical, WarmStartBest: *warmBest}
					decompose.apply(pl)
					cfg.Decider = pl
				default:
					pol, err := sched.New(name, typical)
					if err != nil {
						panic(err)
					}
					cfg.Decider = timed.PolicyDecider{Policy: pol}
				}
				var dfr *mip.Defragmenter
				if defrag {
					dfr = &mip.Defragmenter{Solver: client, MaxMoves: 4, TimeLimit: time.Second, Deterministic: true, Workers: cpWorkers}
					cfg.Defrag = &timed.DefragConfig{
						Planner:  dfr,
						Interval: 60, CheckpointInterval: 1800, MaxMoves: mvs, Restart: rst, Grace: grc, BenefitHorizon: 3600, Margin: 0.2, Seed: j.seed,
					}
				}
				r := timed.Run(cfg)
				lat := append([]float64(nil), r.GpuPendingLatency...)
				sort.Float64s(lat)
				q := func(p float64) float64 {
					if len(lat) == 0 {
						return 0
					}
					return lat[min(len(lat)-1, int(p*float64(len(lat))))]
				}
				res := run1b{Variant: j.variant, Load: j.load, Seed: j.seed, P50: q(0.5), P95: q(0.95), P99: q(0.99),
					Alloc: 100 * r.AllocTimeAvg, Unplaced: r.Unplaced, PendingBy: r.PendingByGpus, Conflicts: r.BindConflicts,
					Plans: r.Defrag.Plans, Migrations: r.Defrag.Migrations, LostGpuH: r.Defrag.LostGpuSec / 3600,
					Rejected: r.Defrag.Rejected, SolveP99: pctl(r.SolveWall, 0.99), WallS: time.Since(t0).Seconds()}
				res.ProvisionOn, res.Provisioned, res.ProvNodeSec = cfg.Provision != nil, r.Provisioned, r.ProvisionedNodeSeconds
				if dfr != nil {
					st := dfr.Stats()
					res.DefragRPCP50, res.DefragRPCP99, res.DefragStatus = pctl(st.RPCWall, 0.5), pctl(st.RPCWall, 0.99), st.Status
					for _, w := range st.RPCWall {
						res.DefragRPCTotalMs += float64(w.Microseconds()) / 1000
					}
					res.UnblockedGpu = r.Defrag.UnblockedGpu
				}
				if pl != nil {
					res.Batches, res.Improved, res.Fallbacks = pl.Stats.Batches, pl.Stats.Improved, pl.Stats.Fallbacks
				}
				mu.Lock()
				runs = append(runs, res)
				fmt.Fprintf(os.Stderr, "  %-16s load %.1f seed %d: p95 %.0fs alloc %.2f%% unplaced %d %v moves %d (%.0fs)\n",
					j.variant, j.load, j.seed, res.P95, res.Alloc, res.Unplaced, res.PendingBy, res.Migrations, res.WallS)
				mu.Unlock()
			}
		}()
	}
	vs, err := gridVariants(strings.Split(*variants, ","), *restartSweep, *graceSweep)
	if err != nil {
		return err
	}
	if vs, err = movesVariants(vs, *movesSweep); err != nil {
		return err
	}
	if vs, err = idleVariants(vs, *idleSweep); err != nil {
		return err
	}
	var ls []float64
	for _, l := range strings.Split(*loads, ",") {
		v, err := strconv.ParseFloat(l, 64)
		if err != nil {
			return err
		}
		ls = append(ls, v)
	}
	for _, l := range ls {
		for _, v := range vs {
			for s := *seedLo; s <= *seedHi; s++ {
				jobs <- job{v, l, s}
			}
		}
	}
	close(jobs)
	wg.Wait()

	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(runs, "", "  ")
	if err := os.WriteFile(filepath.Join(*out, "runs.json"), b, 0o644); err != nil {
		return err
	}
	desc := fmt.Sprintf("%d of %d openb GPU nodes (stratified by GPU type and count); Poisson arrivals at the given offered GPU load; (pod, duration) pairs resampled from openb with durations capped at %s; %s warm-up excluded, metrics over the next %s", len(nodes), len(allNodes), *maxDur, *warm, *measure) + solverNote(*solverProcs, *budgetMs) + provisionNote(*provLatency, *provGroupCap, *provIdle)
	report := suite1bReport(vs, ls, runs, *seedLo, *seedHi, desc)
	fmt.Print(report)
	return os.WriteFile(filepath.Join(*out, "report.md"), []byte(report), 0o644)
}

func suite1bReport(vs []string, ls []float64, runs []run1b, lo, hi int64, desc string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Suite 1b — timed replay, SYNTHETIC workload bootstrapped from openb\n\n")
	fmt.Fprintf(&b, "%s. Seeds %d–%d, mean ± 95%% CI. Latency = pending time (s) of GPU pods that arrived in the window and were bound. Alloc = time-averaged allocated GPU. \"Pending at end\" = backlog when the window closes.\n\n", desc, lo, hi)
	for _, l := range ls {
		fmt.Fprintf(&b, "## Offered load %.1f\n\n", l)
		fmt.Fprintf(&b, "| variant | p50 s | p95 s | p99 s | alloc %% | pending at end | migrations | lost GPU-h | solve p99 ms |\n|---|---|---|---|---|---|---|---|---|\n")
		for _, v := range vs {
			var rs []run1b
			for _, r := range runs {
				if r.Variant == v && r.Load == l {
					rs = append(rs, r)
				}
			}
			col := func(f func(r run1b) float64, prec int) string {
				x := make([]float64, len(rs))
				for i, r := range rs {
					x[i] = f(r)
				}
				m, ci := meanCI(x)
				return fmt.Sprintf("%.*f ± %.*f", prec, m, prec, ci)
			}
			fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", v,
				col(func(r run1b) float64 { return r.P50 }, 1), col(func(r run1b) float64 { return r.P95 }, 0),
				col(func(r run1b) float64 { return r.P99 }, 0), col(func(r run1b) float64 { return r.Alloc }, 2),
				col(func(r run1b) float64 { return float64(r.Unplaced) }, 1), col(func(r run1b) float64 { return float64(r.Migrations) }, 1),
				col(func(r run1b) float64 { return r.LostGpuH }, 1), col(func(r run1b) float64 { return r.SolveP99 }, 0))
		}
		b.WriteString("\n")
		fmt.Fprintf(&b, "Defrag plans refused by hysteresis (benefit-vs-cost rule), mean ± 95%% CI per run:\n\n| variant | plans executed | plans refused by hysteresis |\n|---|---|---|\n")
		for _, v := range vs {
			var pl, hy []float64
			for _, r := range runs {
				if r.Variant == v && r.Load == l {
					pl = append(pl, float64(r.Plans))
					hy = append(hy, float64(r.Rejected["hysteresis"]))
				}
			}
			pm, pc := meanCI(pl)
			hm, hc := meanCI(hy)
			fmt.Fprintf(&b, "| %s | %.1f ± %.1f | %.1f ± %.1f |\n", v, pm, pc, hm, hc)
		}
		b.WriteString("\n")
		fmt.Fprintf(&b, "Defrag planning cost: Defrag RPC wall time per run (p50 and p99 over the run's plans, mean ± 95%% CI across seeds) and solver status counts summed over seeds:\n\n| variant | RPC p50 ms | RPC p99 ms | solver status counts |\n|---|---|---|---|\n")
		for _, v := range vs {
			var p50, p99 []float64
			tot := map[string]int{}
			for _, r := range runs {
				if r.Variant == v && r.Load == l {
					p50 = append(p50, r.DefragRPCP50)
					p99 = append(p99, r.DefragRPCP99)
					for k, n := range r.DefragStatus {
						tot[k] += n
					}
				}
			}
			keys := make([]string, 0, len(tot))
			for k := range tot {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			parts := make([]string, len(keys))
			for i, k := range keys {
				parts[i] = fmt.Sprintf("%s %d", k, tot[k])
			}
			sc := "-"
			if len(parts) > 0 {
				sc = strings.Join(parts, ", ")
			}
			m50, c50 := meanCI(p50)
			m99, c99 := meanCI(p99)
			fmt.Fprintf(&b, "| %s | %.1f ± %.1f | %.1f ± %.1f | %s |\n", v, m50, c50, m99, c99, sc)
		}
		b.WriteString("\n")
		fmt.Fprintf(&b, "Planning cost vs benefit, pooled over seeds: total Defrag RPC wall time (all plans tried, including refused ones) divided by executed plans, next to the mean GPUs unblocked per executed plan:\n\n| variant | mean Defrag RPC ms per executed plan | mean GPUs unblocked per plan |\n|---|---|---|\n")
		for _, v := range vs {
			var rpc, gpus float64
			var plans int
			for _, r := range runs {
				if r.Variant == v && r.Load == l {
					rpc += r.DefragRPCTotalMs
					gpus += r.UnblockedGpu
					plans += r.Plans
				}
			}
			if ms, g, ok := defragCostPerPlan(rpc, plans, gpus); ok {
				fmt.Fprintf(&b, "| %s | %.1f | %.2f |\n", v, ms, g)
			} else {
				fmt.Fprintf(&b, "| %s | n/a | n/a |\n", v)
			}
		}
		b.WriteString("\n")
		b.WriteString(provisionTable(vs, l, runs))
	}
	return b.String()
}

// defragCostPerPlan returns mean RPC milliseconds and mean GPUs unblocked per
// executed plan; ok is false when no plan was executed.
func defragCostPerPlan(rpcMs float64, plans int, unblockedGpu float64) (ms, gpus float64, ok bool) {
	if plans <= 0 {
		return 0, 0, false
	}
	return rpcMs / float64(plans), unblockedGpu / float64(plans), true
}
