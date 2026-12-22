package main

import (
	"reflect"
	"strings"
	"testing"
)

func TestIdleVariants(t *testing.T) {
	vs := []string{"FGD", "FGD+defrag@r60"}
	got, err := idleVariants(vs, "")
	if err != nil || !reflect.DeepEqual(got, vs) {
		t.Fatalf("empty sweep must be a no-op, got %v %v", got, err)
	}
	got, err = idleVariants(vs, "0,30, 120")
	want := []string{"FGD@i0", "FGD@i30", "FGD@i120", "FGD+defrag@r60@i0", "FGD+defrag@r60@i30", "FGD+defrag@r60@i120"}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v %v, want %v", got, err, want)
	}
	for _, bad := range []string{"x", "30,-1", ","} {
		if _, err := idleVariants(vs, bad); err == nil {
			t.Fatalf("sweep %q should fail", bad)
		}
	}
}

func TestSplitIdle(t *testing.T) {
	for _, c := range []struct {
		in, base string
		def, v   float64
	}{
		{"FGD", "FGD", 7, 7},
		{"FGD@i30", "FGD", 7, 30},
		{"FGD+defrag@r300@g30@i0", "FGD+defrag@r300@g30", 7, 0},
	} {
		b, v := splitIdle(c.in, c.def)
		if b != c.base || v != c.v {
			t.Errorf("%s: got %s %v", c.in, b, v)
		}
	}
}

func TestIdleSweepComposesWithGrid(t *testing.T) {
	g, _ := gridVariants([]string{"FGD+defrag"}, "60", "30")
	v, _ := idleVariants(g, "0,45")
	base, idle := splitIdle(v[1], -1)
	b, r, gr := splitVariant(base, 1, 2)
	if b != "FGD+defrag" || r != 60 || gr != 30 || idle != 45 {
		t.Fatalf("got %s %v %v %v", b, r, gr, idle)
	}
}

func TestIdleSweepRequiresProvisioning(t *testing.T) {
	if err := checkIdleSweep("0,30", 0); err == nil {
		t.Fatal("sweep without -provision-latency must fail")
	}
	if err := checkIdleSweep("0,30", 120); err != nil {
		t.Fatal(err)
	}
	if err := checkIdleSweep("", 0); err != nil {
		t.Fatal(err)
	}
}

func TestIdleSweepTableLayout(t *testing.T) {
	runs := []run1b{
		{Variant: "FGD@i0", Load: 1, Seed: 1, ProvisionOn: true, Provisioned: 4, ProvNodeSec: 7200},
		{Variant: "FGD@i0", Load: 1, Seed: 2, ProvisionOn: true, Provisioned: 6, ProvNodeSec: 3600},
		{Variant: "FGD@i30", Load: 1, Seed: 1, ProvisionOn: true, Provisioned: 2, ProvNodeSec: 1800},
	}
	out := provisionTable([]string{"FGD@i0", "FGD@i30"}, 1, runs)
	for _, w := range []string{"| FGD@i0 | 5.0 ± ", "| FGD@i30 | 2.0 ± "} {
		if !strings.Contains(out, w) {
			t.Errorf("missing %q in\n%s", w, out)
		}
	}
}
