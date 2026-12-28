package main

import (
	"flag"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

// decomposeFlag holds the -decompose option of the gpudefrag placer.
type decomposeFlag struct{ on *bool }

func registerDecomposeFlag(fs *flag.FlagSet) *decomposeFlag {
	return &decomposeFlag{on: fs.Bool("decompose", false, "solve groups of pods with disjoint candidate nodes as separate concurrent solver requests (default off)")}
}

func (d *decomposeFlag) apply(pl *mip.Placer) { pl.Decompose = *d.on }
