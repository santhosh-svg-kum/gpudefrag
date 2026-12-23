package main

import (
	"fmt"
	"strconv"
	"strings"
)

const movesTag = "@m"

// movesVariants expands each "+defrag" variant over the -max-moves values in
// sweep ("FGD+defrag@m4"). The tag goes after any restart/grace tags and
// before the idle-release tag. Variants without defrag, and an empty sweep,
// are returned unchanged.
func movesVariants(vs []string, sweep string) ([]string, error) {
	if sweep == "" {
		return vs, nil
	}
	var ms []string
	for _, s := range strings.Split(sweep, ",") {
		m, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || m < 0 {
			return nil, fmt.Errorf("bad -max-moves-sweep value %q", s)
		}
		ms = append(ms, strconv.Itoa(m))
	}
	var out []string
	for _, v := range vs {
		if !strings.Contains(v, "+defrag") {
			out = append(out, v)
			continue
		}
		for _, m := range ms {
			out = append(out, v+movesTag+m)
		}
	}
	return out, nil
}

// splitMoves strips the max-moves tag, returning def when there is none.
func splitMoves(v string, def int) (string, int) {
	i := strings.LastIndex(v, movesTag)
	if i < 0 {
		return v, def
	}
	m, err := strconv.Atoi(v[i+len(movesTag):])
	if err != nil {
		return v, def
	}
	return v[:i], m
}
