package main

import (
	"flag"
	"testing"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
)

func TestCacheFlagDefaults(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	c := registerCacheFlags(fs)
	if err := fs.Parse(nil); err != nil {
		t.Fatal(err)
	}
	if *c.crossBatch || *c.maxEntries != 20000 {
		t.Fatalf("defaults must keep current behavior, got %v %v", *c.crossBatch, *c.maxEntries)
	}
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
}

func TestCacheFlagsWireIntoPlacer(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	c := registerCacheFlags(fs)
	if err := fs.Parse([]string{"-cross-batch-cache", "-cache-max-entries", "500"}); err != nil {
		t.Fatal(err)
	}
	pl := &mip.Placer{}
	c.apply(pl)
	if !pl.CrossBatchCache || pl.CacheMaxEntries != 500 {
		t.Fatalf("not wired: %+v", pl)
	}
}

func TestCacheFlagsRejectNonPositiveMax(t *testing.T) {
	zero := 0
	c := &cacheFlags{maxEntries: &zero}
	if err := c.validate(); err == nil {
		t.Fatal("want error for -cache-max-entries 0")
	}
}

func TestPipelineFlagDefaultOffAndWired(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	c := registerCacheFlags(fs)
	if err := fs.Parse(nil); err != nil {
		t.Fatal(err)
	}
	if *c.pipeline {
		t.Fatal("-pipeline must default off")
	}
	fs = flag.NewFlagSet("t", flag.ContinueOnError)
	c = registerCacheFlags(fs)
	if err := fs.Parse([]string{"-cross-batch-cache", "-pipeline"}); err != nil {
		t.Fatal(err)
	}
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
	pl := &mip.Placer{}
	c.apply(pl)
	if !pl.Pipeline || !pl.CrossBatchCache {
		t.Fatalf("not wired: %+v", pl)
	}
}

func TestPipelineRequiresCrossBatchCache(t *testing.T) {
	fs := flag.NewFlagSet("t", flag.ContinueOnError)
	c := registerCacheFlags(fs)
	if err := fs.Parse([]string{"-pipeline"}); err != nil {
		t.Fatal(err)
	}
	if err := c.validate(); err == nil {
		t.Fatal("want error for -pipeline without -cross-batch-cache")
	}
}
