package main

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

func TestSuite1aReportPaired(t *testing.T) {
	mk := func(vals ...float64) []runSummary {
		var rs []runSummary
		for i, v := range vals {
			c := make([]float64, 131)
			c[130] = v
			rs = append(rs, runSummary{Seed: int64(42 + i), Curve: c, FinalAlloc: v})
		}
		return rs
	}
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:t=500ms"}, {Name: "BestFit"}}
	res := map[string][]runSummary{
		"FGD":                    mk(95.0, 95.0, 95.0),
		"gpudefrag:b=16:t=500ms": mk(95.2, 95.4, 94.9),
		"BestFit":                mk(93, 93, 93),
	}
	rep := suite1aReport(vs, res, 42, 44, 500, 1)
	if !strings.Contains(rep, "Paired by seed vs FGD at 130% load") {
		t.Fatalf("missing paired section:\n%s", rep)
	}
	if !strings.Contains(rep, "| gpudefrag:b=16:t=500ms | +0.17 ± ") || !strings.Contains(rep, "| 2/3 |") {
		t.Fatalf("bad paired row:\n%s", rep)
	}
	if !strings.Contains(rep, "| BestFit | -2.00 ± 0.00 | 0/3 |") {
		t.Fatalf("bad BestFit row:\n%s", rep)
	}
}

func TestSuite1aReportNoPairedWithoutFGD(t *testing.T) {
	vs := []variant{{Name: "BestFit"}}
	res := map[string][]runSummary{"BestFit": {{Seed: 42, Curve: make([]float64, 131)}}}
	if strings.Contains(suite1aReport(vs, res, 42, 42, 500, 1), "Paired") {
		t.Fatal("unexpected paired section")
	}
}

func TestStageTimesAndBreakdownSection(t *testing.T) {
	ms := func(n int) []time.Duration { return []time.Duration{time.Duration(n) * time.Millisecond} }
	st := stageTimes(mip.Stats{PatternWall: ms(7), RPCWall: ms(480), SolverWall: ms(470), SearchWall: ms(450)})
	if st["pattern gen"].P50 != 7 || st["rpc"].P99 != 480 || st["solver"].P50 != 470 || st["build"].P50 != 20 || st["search"].P99 != 450 {
		t.Fatalf("%+v", st)
	}
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:t=500ms"}}
	res := map[string][]runSummary{
		"FGD":                    {{Seed: 42}},
		"gpudefrag:b=16:t=500ms": {{Seed: 42, Stages: st}, {Seed: 43, Stages: map[string]stageTime{"rpc": {600, 900}}}},
	}
	rep := breakdownSection(vs, res)
	if !strings.Contains(rep, "| pattern gen | rpc | solver | build | search |") || !strings.Contains(rep, "| gpudefrag:b=16:t=500ms | 7 / 7 | 600 / 900 | 470 / 470 | 20 / 20 | 450 / 450 |") {
		t.Fatalf("bad breakdown:\n%s", rep)
	}
	if strings.Contains(rep, "| FGD |") {
		t.Fatalf("FGD has no stages:\n%s", rep)
	}
	if breakdownSection(vs[:1], res) != "" {
		t.Fatal("section must be empty without stage data")
	}
}

func TestBudgetSection(t *testing.T) {
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:t=500ms"}}
	res := map[string][]runSummary{
		"FGD":                    {{Seed: 42}},
		"gpudefrag:b=16:t=500ms": {{Seed: 42, Solved: 100, BudgetHit: 25}, {Seed: 43, Solved: 100, BudgetHit: 75}},
	}
	rep := budgetSection(vs, res)
	if !strings.Contains(rep, "| gpudefrag:b=16:t=500ms | 100 / 200 | 50.0% |") {
		t.Fatalf("bad budget section:\n%s", rep)
	}
	if strings.Contains(rep, "| FGD |") {
		t.Fatalf("FGD has no solver:\n%s", rep)
	}
	if budgetSection(vs[:1], res) != "" {
		t.Fatal("section must be empty without solved batches")
	}
}

func TestBudgetSectionSeparatesFallbackKinds(t *testing.T) {
	vs := []variant{{Name: "g"}}
	res := map[string][]runSummary{"g": {
		{Seed: 1, Solved: 90, BudgetHit: 10, NoSolution: 4, StatusOther: 1},
		{Seed: 2, Solved: 90, BudgetHit: 10, NoSolution: 3, StatusOther: 2},
	}}
	rep := budgetSection(vs, res)
	if !strings.Contains(rep, "| g | 20 / 180 | 11.1% | 7 | 3 |") {
		t.Fatalf("bad split:\n%s", rep)
	}
	// Only fallbacks, nothing solved: still reported.
	if r := budgetSection(vs, map[string][]runSummary{"g": {{Seed: 1, NoSolution: 2}}}); !strings.Contains(r, "| g | 0 / 0 | – | 2 | 0 |") {
		t.Fatalf("fallback-only row missing:\n%s", r)
	}
}

func TestHintSection(t *testing.T) {
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:w=1"}}
	res := map[string][]runSummary{
		"FGD": {{Seed: 42}},
		"gpudefrag:b=16:w=1": {
			{Seed: 42, ByHint: map[string]mip.HintStats{"fgd": {Batches: 80, Improved: 8}, "binpack": {Batches: 20, Improved: 1}}},
			{Seed: 43, ByHint: map[string]mip.HintStats{"fgd": {Batches: 20, Improved: 2}}},
		},
	}
	rep := hintSection(vs, res)
	for _, w := range []string{"| gpudefrag:b=16:w=1 | fgd | 10 / 100 | 10.0% |", "| gpudefrag:b=16:w=1 | binpack | 1 / 20 | 5.0% |"} {
		if !strings.Contains(rep, w) {
			t.Fatalf("missing %q:\n%s", w, rep)
		}
	}
	if strings.Contains(rep, "| FGD |") || hintSection(vs[:1], res) != "" {
		t.Fatal("baselines and empty data must produce nothing")
	}
	v, err := parseVariant("gpudefrag:b=16:w=1")
	if err != nil || !v.Warm {
		t.Fatalf("w=1 not parsed: %+v %v", v, err)
	}
}

func TestFirstBatchMeansAndProfileSection(t *testing.T) {
	ms := func(ns ...int) []time.Duration {
		var d []time.Duration
		for _, n := range ns {
			d = append(d, time.Duration(n)*time.Millisecond)
		}
		return d
	}
	s := mip.Stats{PatternWall: ms(10, 30, 900), RPCWall: ms(100, 200, 900), SolverWall: ms(90, 190, 900), SearchWall: ms(70, 150, 900)}
	m := firstBatchMeans(s, 2)
	if m["pattern gen"] != 20 || m["rpc"] != 150 || m["solver"] != 140 || m["build"] != 30 || m["search"] != 110 {
		t.Fatalf("%+v", m)
	}
	if got := firstBatchMeans(s, 10)["pattern gen"]; got != (10+30+900)/3.0 {
		t.Fatalf("n beyond length must use all batches, got %v", got)
	}
	if firstBatchMeans(s, 0) != nil || firstBatchMeans(mip.Stats{}, 5) != nil {
		t.Fatal("expected nil without n or data")
	}
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:t=500ms"}}
	res := map[string][]runSummary{
		"FGD": {{Seed: 42}},
		"gpudefrag:b=16:t=500ms": {
			{Seed: 42, Profile: map[string]float64{"pattern gen": 20, "rpc": 150, "solver": 140, "build": 30, "search": 110}},
			{Seed: 43, Profile: map[string]float64{"pattern gen": 40, "rpc": 250, "solver": 240, "build": 50, "search": 190}},
		},
	}
	rep := profileSection(vs, res, 2)
	if !strings.Contains(rep, "first 2 batches") || !strings.Contains(rep, "| gpudefrag:b=16:t=500ms | 30 | 200 | 190 | 40 | 150 |") {
		t.Fatalf("bad profile:\n%s", rep)
	}
	if strings.Contains(rep, "| FGD |") || profileSection(vs, res, 0) != "" {
		t.Fatalf("unexpected rows or section:\n%s", rep)
	}
}

func TestBuildShareAndSection(t *testing.T) {
	ms := func(ns ...int) []time.Duration {
		var d []time.Duration
		for _, n := range ns {
			d = append(d, time.Duration(n)*time.Millisecond)
		}
		return d
	}
	cases := []struct {
		name   string
		s      mip.Stats
		want   float64
		wantOK bool
	}{
		{"no data", mip.Stats{}, 0, false},
		{"no search recorded", mip.Stats{SolverWall: ms(100)}, 0, false},
		{"weighted by wall time", mip.Stats{SolverWall: ms(100, 300), SearchWall: ms(50, 250)}, 100.0 / 400, true},
		{"search above solver clamps to zero", mip.Stats{SolverWall: ms(100), SearchWall: ms(120)}, 0, true},
		{"all build", mip.Stats{SolverWall: ms(100), SearchWall: ms(0)}, 1, true},
	}
	for _, c := range cases {
		got, ok := buildShare(c.s)
		if ok != c.wantOK || math.Abs(got-c.want) > 1e-9 {
			t.Errorf("%s: got %v,%v want %v,%v", c.name, got, ok, c.want, c.wantOK)
		}
	}
	vs := []variant{{Name: "FGD"}, {Name: "gpudefrag:b=16:t=500ms"}}
	res := map[string][]runSummary{
		"FGD":                    {{Seed: 42}},
		"gpudefrag:b=16:t=500ms": {{Seed: 42, BuildShare: 0.2, HasBuildShare: true}, {Seed: 43, BuildShare: 0.4, HasBuildShare: true}},
	}
	rep := buildShareSection(vs, res, 0)
	if !strings.Contains(rep, "| gpudefrag:b=16:t=500ms | 30.0% |") || strings.Contains(rep, "| FGD |") {
		t.Fatalf("bad section:\n%s", rep)
	}
	if buildShareSection(vs, map[string][]runSummary{"FGD": {{}}}, 0.5) != "" {
		t.Fatal("expected empty section without data")
	}
}

func TestBuildShareGate(t *testing.T) {
	cases := []struct {
		share, thr float64
		want       string
	}{
		{0.5, 0, ""},
		{0.29, 0.3, "FAIL"},
		{0.3, 0.3, "PASS"},
		{0.9, 0.3, "PASS"},
	}
	for _, c := range cases {
		if got := buildShareGate(c.share, c.thr); got != c.want {
			t.Errorf("gate(%v,%v)=%q want %q", c.share, c.thr, got, c.want)
		}
	}
	vs := []variant{{Name: "a"}, {Name: "b"}}
	res := map[string][]runSummary{
		"a": {{BuildShare: 0.1, HasBuildShare: true}},
		"b": {{BuildShare: 0.4, HasBuildShare: true}},
	}
	rep := buildShareSection(vs, res, 0.25)
	for _, w := range []string{"gate (>= 25.0%)", "| a | 10.0% | FAIL |", "| b | 40.0% | PASS |"} {
		if !strings.Contains(rep, w) {
			t.Errorf("missing %q in:\n%s", w, rep)
		}
	}
	if strings.Contains(buildShareSection(vs, res, 0), "gate") {
		t.Error("gate column must be absent when threshold is 0")
	}
}

func TestCacheSection(t *testing.T) {
	vs := []variant{{Name: "FGD"}, {Name: "g"}}
	res := map[string][]runSummary{
		"FGD": {{Seed: 1}},
		"g":   {{Seed: 1, CacheHits: 30, CacheMisses: 10}, {Seed: 2, CacheHits: 20, CacheMisses: 40}},
	}
	rep := cacheSection(vs, res)
	if !strings.Contains(rep, "| g | 50 / 100 | 50.0% |") {
		t.Fatalf("bad cache section:\n%s", rep)
	}
	if strings.Contains(rep, "| FGD |") {
		t.Fatalf("FGD has no cache:\n%s", rep)
	}
	if cacheSection(vs[:1], res) != "" {
		t.Fatal("section must be empty without lookups")
	}
}

func TestFallbackSection(t *testing.T) {
	vs := []variant{{Name: "FGD"}, {Name: "g"}, {Name: "h"}}
	res := map[string][]runSummary{
		"FGD": {{Seed: 1}},
		"g":   {{Seed: 1, Fallbacks: map[string]int{"rpc": 1, "status": 4}}, {Seed: 2, Fallbacks: map[string]int{"status": 2, "invalid": 3}}},
		"h":   {{Seed: 1, Fallbacks: map[string]int{}}},
	}
	rep := fallbackSection(vs, res)
	if !strings.Contains(rep, "| g | 1 | 6 | 3 | 10 |") {
		t.Fatalf("bad row:\n%s", rep)
	}
	if strings.Contains(rep, "| h |") || strings.Contains(rep, "| FGD |") {
		t.Fatalf("variants without fallbacks must be omitted:\n%s", rep)
	}
	if fallbackSection(vs[:1], res) != "" {
		t.Fatal("expected empty section")
	}
}
