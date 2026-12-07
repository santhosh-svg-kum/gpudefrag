package main

import (
	"strings"
	"testing"
)

const replayA = `request | status | objective | placed weight
000001.pb | OPTIMAL | 10.00 | 7
000002.pb | FEASIBLE | 20.50 | 9
000003.pb | error: boom | - | -
`

func TestDiffReplays(t *testing.T) {
	cases := []struct {
		name, b string
		want    []string // substrings, one per expected difference
	}{
		{"equal", replayA, nil},
		{"objective differs", strings.Replace(replayA, "20.50", "21.50", 1), []string{"000002.pb: objective 20.50 -> 21.50"}},
		{"assignment differs", strings.Replace(replayA, "| 7\n", "| 6\n", 1), []string{"000001.pb: placed weight 7 -> 6"}},
		{"status differs", strings.Replace(replayA, "FEASIBLE", "OPTIMAL", 1), []string{"000002.pb: status FEASIBLE -> OPTIMAL"}},
		{"missing request", "request | status | objective | placed weight\n000001.pb | OPTIMAL | 10.00 | 7\n",
			[]string{"000002.pb: only in first", "000003.pb: only in first"}},
	}
	for _, c := range cases {
		a, err := parseReplay(strings.NewReader(replayA))
		if err != nil {
			t.Fatal(err)
		}
		b, err := parseReplay(strings.NewReader(c.b))
		if err != nil {
			t.Fatal(err)
		}
		got := diffReplays(a, b)
		if len(got) != len(c.want) {
			t.Fatalf("%s: got %v, want %d diffs", c.name, got, len(c.want))
		}
		for i, w := range c.want {
			if !strings.Contains(got[i], w) {
				t.Errorf("%s: diff %d = %q, want %q", c.name, i, got[i], w)
			}
		}
	}
}

func TestParseReplayRejectsGarbage(t *testing.T) {
	if _, err := parseReplay(strings.NewReader("hello\nworld | x\n")); err == nil {
		t.Fatal("want error for malformed row")
	}
}
