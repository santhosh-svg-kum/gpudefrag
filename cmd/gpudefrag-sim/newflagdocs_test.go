package main

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

// bulletOf returns the README bullet (the list item plus its indented
// continuation lines) that first mentions flag as "-flag", or "" if none.
func bulletOf(doc, flag string) string {
	pat := regexp.MustCompile("(^|[^A-Za-z0-9-])-{1,2}" + regexp.QuoteMeta(flag) + `([^A-Za-z0-9-]|$)`)
	var cur []string
	flush := func() string {
		s := strings.Join(cur, "\n")
		if pat.MatchString(s) {
			return s
		}
		return ""
	}
	for _, ln := range strings.Split(doc, "\n") {
		if strings.HasPrefix(ln, "- ") || strings.TrimSpace(ln) == "" {
			if s := flush(); s != "" {
				return s
			}
			cur = cur[:0]
		}
		cur = append(cur, ln)
	}
	return flush()
}

func TestBulletOf(t *testing.T) {
	doc := "- A: `-one` (default 3)\n- B: `-two`\n  continues here, default off\n\n- C: `-three-x`\n"
	if got := bulletOf(doc, "one"); !strings.Contains(got, "default 3") {
		t.Errorf("one: %q", got)
	}
	if got := bulletOf(doc, "two"); !strings.Contains(got, "default off") || strings.Contains(got, "`-one`") {
		t.Errorf("two: %q", got)
	}
	if got := bulletOf(doc, "three"); got != "" {
		t.Errorf("three must not match -three-x: %q", got)
	}
}

// TestWeek9And10FlagsDocumented requires each flag added in weeks 9-10 to be
// registered with its expected default and to sit in a README bullet that
// states a default.
func TestWeek9And10FlagsDocumented(t *testing.T) {
	b, err := os.ReadFile("../../README.md")
	if err != nil {
		t.Fatal(err)
	}
	reg := registeredDefaults(t)
	for _, c := range []struct{ flag, def string }{
		{"provision-idle-release-sweep", `""`},
		{"max-moves-sweep", `""`},
		{"cross-batch-cache", "false"},
		{"cache-max-entries", "20000"},
		{"pipeline", "false"},
		{"decompose", "false"},
		{"gang-free", "false"},
	} {
		defs, ok := reg[c.flag]
		if !ok {
			t.Errorf("-%s is not registered", c.flag)
			continue
		}
		for _, d := range defs {
			if d != c.def && d != "?" {
				t.Errorf("-%s registered with default %s, want %s", c.flag, d, c.def)
			}
		}
		bl := bulletOf(string(b), c.flag)
		if bl == "" {
			t.Errorf("-%s is not documented in README.md", c.flag)
		} else if !strings.Contains(bl, "default") {
			t.Errorf("README bullet for -%s states no default", c.flag)
		}
	}
}
