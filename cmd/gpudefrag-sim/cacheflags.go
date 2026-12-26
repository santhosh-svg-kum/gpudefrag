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
}

func registerCacheFlags(fs *flag.FlagSet) *cacheFlags {
	return &cacheFlags{
		crossBatch: fs.Bool("cross-batch-cache", false, "keep the pattern cache across batches (default off)"),
		maxEntries: fs.Int("cache-max-entries", 20000, "with -cross-batch-cache: reset the cache once it holds more than this many entries"),
	}
}

func (c *cacheFlags) validate() error {
	if *c.maxEntries <= 0 {
		return fmt.Errorf("-cache-max-entries must be positive, got %d", *c.maxEntries)
	}
	return nil
}

func (c *cacheFlags) apply(pl *mip.Placer) {
	pl.CrossBatchCache = *c.crossBatch
	pl.CacheMaxEntries = *c.maxEntries
}
