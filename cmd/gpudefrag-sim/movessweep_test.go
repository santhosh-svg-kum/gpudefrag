package main

import (
	"reflect"
	"strings"
	"testing"
)

func TestMovesVariants(t *testing.T) {
	vs := []string{"FGD", "FGD+defrag@r60"}
	got, err := movesVariants(vs, "")
	if err != nil || !reflect.DeepEqual(got, vs) {
		t.Fatalf("empty sweep must be a no-op, got %v %v", got, err)
	}
	got, err = movesVariants(vs, "0,2, 4")
	want := []string{"FGD", "FGD+defrag@r60@m0", "FGD+defrag@r60@m2", "FGD+defrag@r60@m4"}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v %v, want %v", got, err, want)
	}
	for _, bad := range []string{"x", "2,-1", ",", "1.5"} {
		if _, err := movesVariants(vs, bad); err == nil {
			t.Fatalf("sweep %q should fail", bad)
		}
	}
}

func TestSplitMoves(t *testing.T) {
	for _, c := range []struct {
		in, base string
		def, v   int
	}{
		{"FGD", "FGD", 7, 7},
		{"FGD+defrag@m3", "FGD+defrag", 7, 3},
		{"FGD+defrag@r300@g30@m0", "FGD+defrag@r300@g30", 7, 0},
	} {
		b, v := splitMoves(c.in, c.def)
		if b != c.base || v != c.v {
			t.Errorf("%s: got %s %v", c.in, b, v)
		}
	}
}

func TestMovesSweepComposesWithGridAndIdle(t *testing.T) {
	g, _ := gridVariants([]string{"FGD+defrag"}, "60", "30")
	m, _ := movesVariants(g, "2,4")
	v, _ := idleVariants(m, "45")
	if len(v) != 2 {
		t.Fatalf("got %v", v)
	}
	base, idle := splitIdle(v[1], -1)
	base, mv := splitMoves(base, 9)
	b, r, gr := splitVariant(base, 1, 2)
	if b != "FGD+defrag" || r != 60 || gr != 30 || idle != 45 || mv != 4 {
		t.Fatalf("got %s %v %v %v %v", b, r, gr, idle, mv)
	}
}

func TestMovesSweepTableRowsPerValue(t *testing.T) {
	vs, _ := movesVariants([]string{"FGD+defrag"}, "2,4")
	runs := []run1b{
		{Variant: vs[0], Load: 1, Seed: 1, Alloc: 80, Migrations: 10},
		{Variant: vs[1], Load: 1, Seed: 1, Alloc: 81, Migrations: 20},
	}
	out := suite1bReport(vs, []float64{1}, runs, 1, 1, "d")
	for _, w := range []string{"| FGD+defrag@m2 |", "| FGD+defrag@m4 |"} {
		if !strings.Contains(out, w) {
			t.Errorf("missing %q in\n%s", w, out)
		}
	}
}
