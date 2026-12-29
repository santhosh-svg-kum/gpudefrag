package main

import (
	"flag"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

// gangFreeFlag holds the -gang-free option of the gpudefrag placer.
type gangFreeFlag struct{ on *bool }

func registerGangFreeFlag(fs *flag.FlagSet) *gangFreeFlag {
	return &gangFreeFlag{on: fs.Bool("gang-free", false, "gpudefrag breaks batch-objective ties toward placements that keep free whole nodes concentrated per topology domain (default off)")}
}

func (g *gangFreeFlag) apply(pl *mip.Placer) { pl.GangFree = *g.on }
