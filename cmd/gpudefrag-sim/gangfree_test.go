package main

import (
	"flag"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"strings"
	"testing"
)

func TestSuite2GangNote(t *testing.T) {
	if got := suite2GangNote(false); got != "" {
		t.Fatalf("default must leave the header unchanged, got %q", got)
	}
	if got := suite2GangNote(true); !strings.Contains(got, "gang-free") {
		t.Fatalf("enabled note must mention gang-free, got %q", got)
	}
}

func TestGangFreeFlagDefaultOffAndWired(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	g := registerGangFreeFlag(fs)
	if err := fs.Parse(nil); err != nil {
		t.Fatal(err)
	}
	pl := &mip.Placer{}
	g.apply(pl)
	if pl.GangFree {
		t.Fatal("-gang-free must default off")
	}
	fs = flag.NewFlagSet("t", flag.ContinueOnError)
	g = registerGangFreeFlag(fs)
	if err := fs.Parse([]string{"-gang-free"}); err != nil {
		t.Fatal(err)
	}
	g.apply(pl)
	if !pl.GangFree {
		t.Fatal("-gang-free not wired into Placer.GangFree")
	}
}
