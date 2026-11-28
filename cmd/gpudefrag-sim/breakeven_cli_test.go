package main

import (
	"reflect"
	"testing"
)

const sweepFixture = `# Suite 1b

## Offered load 1.3

| variant | p50 s | p95 s | p99 s | alloc % | pending at end | migrations | lost GPU-h | solve p99 ms |
|---|---|---|---|---|---|---|---|---|
| FGD | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 70.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| FGD+defrag@r60@g0 | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 80.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| FGD+defrag@r300@g0 | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 60.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| FGD+defrag@r60@g30 | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 90.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| FGD+defrag@r300@g30 | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 85.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| other+defrag@r60 | 1.0 ± 0.1 | 2 ± 1 | 3 ± 1 | 99.00 ± 0.10 | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

Defrag plans refused:

| variant | plans executed | plans refused by hysteresis |
|---|---|---|
| FGD | 1.0 ± 0.0 | 5.0 ± 1.0 |
`

func TestBreakEvenFromReport(t *testing.T) {
	secs := parseSweepReport(sweepFixture)
	if len(secs) != 1 || secs[0].Load != "1.3" || len(secs[0].Rows) != 6 {
		t.Fatalf("bad parse: %+v", secs)
	}
	got := breakEvenLines(secs[0])
	want := []string{
		"FGD+defrag@g0: 180 s (baseline alloc 70.00%)",
		"FGD+defrag@g30: n/a (baseline alloc 70.00%)",
		"other+defrag: n/a (no no-defrag baseline row in the report)",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %q\nwant %q", got, want)
	}
}

func TestParseSweepReportEmpty(t *testing.T) {
	if secs := parseSweepReport("# nothing\n"); len(secs) != 0 {
		t.Errorf("got %+v", secs)
	}
}
