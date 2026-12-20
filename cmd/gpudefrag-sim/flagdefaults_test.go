package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// docDefault is a default stated in prose for a backticked flag, e.g.
// "`-grace` (eviction grace seconds, default 0)".
type docDefault struct{ flag, value string }

// documentedDefaults returns the "(... default X ...)" claims that directly
// follow a backticked -flag. Only numeric values and on/off words are kept;
// prose such as "default starts one locally" is not a checkable value.
func documentedDefaults(doc string) []docDefault {
	re := regexp.MustCompile("`-{1,2}([a-z][a-z0-9-]*)[^`]*`\\s*\\(([^)]*?)\\bdefault (\\S+?)[,;) ]")
	var out []docDefault
	for _, m := range re.FindAllStringSubmatch(doc, -1) {
		v := strings.TrimRight(m[3], ".,;")
		if _, err := strconv.ParseFloat(v, 64); err == nil || v == "off" || v == "on" {
			out = append(out, docDefault{m[1], v})
		}
	}
	return out
}

func TestDocumentedDefaultsParse(t *testing.T) {
	doc := "`-grace` (eviction grace seconds, default 0), `-restart` (seconds, default 60), " +
		"`-solver` (address; default starts one locally), `-gang-free` (default off), " +
		"`-record-requests DIR` (write files; default off). `-tol` (gate tolerance, 1.0 pp)\n" +
		"`-provision-latency` (suites 1b, 2; seconds, default 0 = off)"
	want := []docDefault{{"grace", "0"}, {"restart", "60"}, {"gang-free", "off"}, {"record-requests", "off"}, {"provision-latency", "0"}}
	got := documentedDefaults(doc)
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got %v, want %v", got[i], want[i])
		}
	}
}

// registeredDefaults maps flag name to the default literals of every
// registration of that name (suites may differ, e.g. -parallel). Defaults
// that are not literals or known constants are recorded as "?".
func registeredDefaults(t *testing.T) map[string][]string {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	consts := map[string]string{}
	cre := regexp.MustCompile(`(?m)^\s*(?:const\s+)?(\w+)\s*=\s*(\d+)\s*(?://.*)?$`)
	re := regexp.MustCompile(`\bfs\.(?:String|Int|Int64|Bool|Float64|Duration|Uint)\(\s*"([^"]+)"\s*,\s*([^,]+),`)
	var srcs []string
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, _ := os.ReadFile(f)
		srcs = append(srcs, string(b))
		for _, m := range cre.FindAllStringSubmatch(string(b), -1) {
			consts[m[1]] = m[2]
		}
	}
	out := map[string][]string{}
	for _, s := range srcs {
		for _, m := range re.FindAllStringSubmatch(s, -1) {
			v := strings.TrimSpace(m[2])
			if c, ok := consts[v]; ok {
				v = c
			}
			out[m[1]] = append(out[m[1]], v)
		}
	}
	return out
}

// defaultMatches reports whether the registered default literal reg equals
// the documented value doc ("off" means false, 0 or an empty string).
func defaultMatches(doc, reg string) bool {
	if reg == "?" {
		return true
	}
	if doc == "off" {
		return reg == "false" || reg == `""` || reg == "0"
	}
	if doc == "on" {
		return reg == "true"
	}
	a, err1 := strconv.ParseFloat(doc, 64)
	b, err2 := strconv.ParseFloat(reg, 64)
	return err1 == nil && err2 == nil && a == b
}

func TestDefaultMatches(t *testing.T) {
	for _, c := range []struct {
		doc, reg string
		want     bool
	}{
		{"60", "60", true}, {"60", "61", false}, {"off", "false", true},
		{"off", "true", false}, {"off", "0", true}, {"on", "true", true},
		{"0", "0.0", true}, {"500", "?", true}, {"off", "-1", false},
	} {
		if got := defaultMatches(c.doc, c.reg); got != c.want {
			t.Errorf("defaultMatches(%q, %q) = %v, want %v", c.doc, c.reg, got, c.want)
		}
	}
}

// TestDocumentedFlagDefaults fails when README.md or docs/RESULTS.md states
// "default X" for a flag and no subcommand registers it with that default.
func TestDocumentedFlagDefaults(t *testing.T) {
	reg := registeredDefaults(t)
	if reg["restart"] == nil || reg["solver-budget-ms"] == nil {
		t.Fatalf("flag scan is stale: %v", reg)
	}
	n := 0
	for _, p := range []string{"../../README.md", "../../docs/RESULTS.md"} {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range documentedDefaults(string(b)) {
			n++
			defs, ok := reg[d.flag]
			if !ok {
				continue // stale flags are reported by TestFlagsDocumented
			}
			match := false
			for _, r := range defs {
				match = match || defaultMatches(d.value, r)
			}
			if !match {
				t.Errorf("%s documents -%s default %s, but it is registered with %v", p, d.flag, d.value, defs)
			}
		}
	}
	if n < 8 {
		t.Fatalf("found only %d documented defaults; regexp is stale", n)
	}
}
