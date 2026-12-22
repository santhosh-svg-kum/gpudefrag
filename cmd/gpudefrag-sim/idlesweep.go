package main

import (
	"fmt"
	"strconv"
	"strings"
)

const idleTag = "@i"

// idleVariants expands every variant over the -provision-idle-release values
// in sweep ("FGD@i30"). The tag goes last, after any restart/grace tags. An
// empty sweep returns vs unchanged.
func idleVariants(vs []string, sweep string) ([]string, error) {
	is, err := parseSweep(sweep, "-provision-idle-release-sweep")
	if err != nil || is == nil {
		return vs, err
	}
	var out []string
	for _, v := range vs {
		for _, i := range is {
			out = append(out, v+idleTag+i)
		}
	}
	return out, nil
}

// splitIdle strips the idle-release tag, returning def when there is none.
func splitIdle(v string, def float64) (string, float64) {
	i := strings.LastIndex(v, idleTag)
	if i < 0 {
		return v, def
	}
	x, err := strconv.ParseFloat(v[i+len(idleTag):], 64)
	if err != nil {
		return v, def
	}
	return v[:i], x
}

// checkIdleSweep rejects a sweep that would have no effect because
// provisioning is off.
func checkIdleSweep(sweep string, provLatency float64) error {
	if sweep != "" && provLatency <= 0 {
		return fmt.Errorf("-provision-idle-release-sweep requires -provision-latency > 0")
	}
	return nil
}
