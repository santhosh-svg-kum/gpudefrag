package main

import (
	"flag"
	"testing"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

func TestDecomposeFlagDefaultOffAndWired(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	d := registerDecomposeFlag(fs)
	if err := fs.Parse(nil); err != nil {
		t.Fatal(err)
	}
	pl := &mip.Placer{}
	d.apply(pl)
	if pl.Decompose {
		t.Fatal("-decompose must default off")
	}
	fs = flag.NewFlagSet("t", flag.ContinueOnError)
	d = registerDecomposeFlag(fs)
	if err := fs.Parse([]string{"-decompose"}); err != nil {
		t.Fatal(err)
	}
	d.apply(pl)
	if !pl.Decompose {
		t.Fatal("-decompose not wired into Placer.Decompose")
	}
}
