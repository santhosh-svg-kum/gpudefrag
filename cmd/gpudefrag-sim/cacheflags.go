package main

import (
	"flag"
	"fmt"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

// cacheFlags holds the pattern-cache options of the gpudefrag placer.
type cacheFlags struct {
	crossBatch *bool
	maxEntries *int
	pipeline   *bool
}

func registerCacheFlags(fs *flag.FlagSet) *cacheFlags {
	return &cacheFlags{
		crossBatch: fs.Bool("cross-batch-cache", false, "keep the pattern cache across batches (default off)"),
		maxEntries: fs.Int("cache-max-entries", 20000, "with -cross-batch-cache: reset the cache once it holds more than this many entries"),
		pipeline:   fs.Bool("pipeline", false, "with -cross-batch-cache: generate the next batch's patterns while the solver runs (decisions unchanged; default off)"),
	}
}

func (c *cacheFlags) validate() error {
	if *c.maxEntries <= 0 {
		return fmt.Errorf("-cache-max-entries must be positive, got %d", *c.maxEntries)
	}
	if *c.pipeline && !*c.crossBatch {
		return fmt.Errorf("-pipeline requires -cross-batch-cache")
	}
	return nil
}

func (c *cacheFlags) apply(pl *mip.Placer) {
	pl.CrossBatchCache = *c.crossBatch
	pl.CacheMaxEntries = *c.maxEntries
	pl.Pipeline = *c.pipeline
}
