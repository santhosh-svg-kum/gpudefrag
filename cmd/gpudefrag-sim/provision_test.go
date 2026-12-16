package main

import (
	"strings"
	"testing"
)

func TestProvisionConfigZeroIsOff(t *testing.T) {
	for _, l := range []float64{0, -1} {
		if provisionConfig(l, false, 30) != nil {
			t.Fatalf("latency %v should leave provisioning off", l)
		}
	}
	if c := provisionConfig(120, true, 0); c == nil || c.Latency != 120 || !c.GroupCap {
		t.Fatalf("got %+v", c)
	}
}

func TestProvisionNoteOffIsEmpty(t *testing.T) {
	if provisionNote(0, true, 0) != "" {
		t.Fatal("note with provisioning off")
	}
	if n := provisionNote(120, false, 0); !strings.Contains(n, "provisioning is ON: 120 s latency") {
		t.Fatalf("note %q", n)
	}
}

func TestProvisionNoteGroupCap(t *testing.T) {
	if n := provisionNote(120, true, 0); !strings.Contains(n, "group of pending pods") || !strings.Contains(n, "-provision-group-cap") {
		t.Fatalf("note %q", n)
	}
	if n := provisionNote(120, false, 0); strings.Contains(n, "group") {
		t.Fatalf("note %q", n)
	}
}

func TestProvisionTable(t *testing.T) {
	vs := []string{"a"}
	off := []run1b{{Variant: "a", Load: 1}}
	if provisionTable(vs, 1, off) != "" {
		t.Fatal("table shown with provisioning off")
	}
	runs := []run1b{
		{Variant: "a", Load: 1, ProvisionOn: true, Provisioned: 2, ProvNodeSec: 7200},
		{Variant: "a", Load: 1, ProvisionOn: true, Provisioned: 4, ProvNodeSec: 10800},
		{Variant: "a", Load: 2, ProvisionOn: true, Provisioned: 99, ProvNodeSec: 3600},
	}
	got := provisionTable(vs, 1, runs)
	if !strings.Contains(got, "| a | 3.0 ± ") || !strings.Contains(got, "2.50 ± ") {
		t.Fatalf("table:\n%s", got)
	}
	if !strings.Contains(suite1bReport(vs, []float64{1}, runs, 1, 2, "d"), "provisioned node-hours") {
		t.Fatal("suite 1b report lacks the provisioning table")
	}
}

func TestProvisionIdleReleaseFlagWiring(t *testing.T) {
	if c := provisionConfig(120, false, 45); c == nil || c.IdleRelease != 45 {
		t.Fatalf("config %+v", c)
	}
	if c := provisionConfig(120, false, 0); c.IdleRelease != 0 {
		t.Fatalf("default must not release: %+v", c)
	}
	if n := provisionNote(120, false, 0); !strings.Contains(n, "nodes never released") || strings.Contains(n, "idle") {
		t.Fatalf("default note %q", n)
	}
	if n := provisionNote(120, false, 45); !strings.Contains(n, "released after 45 s idle") || !strings.Contains(n, "-provision-idle-release") || strings.Contains(n, "never") {
		t.Fatalf("note %q", n)
	}
}
