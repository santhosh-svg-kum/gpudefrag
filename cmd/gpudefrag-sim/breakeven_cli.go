package main

import (
	"flag"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// sweepRow is one variant row of a suite 1b report's main table.
type sweepRow struct {
	Variant string
	Alloc   float64 // mean allocation %
}

// sweepSection is the main table of one "## Offered load" section.
type sweepSection struct {
	Load string
	Rows []sweepRow
}

var variantTag = regexp.MustCompile(`^(.*?\+defrag)@r([0-9.]+)(?:@g([0-9.]+))?$`)

// parseSweepReport reads the main per-load table of a suite 1b report.
// The alloc % column is located from the table header.
func parseSweepReport(md string) []sweepSection {
	var secs []sweepSection
	allocCol := -1
	inMain := false
	for _, ln := range strings.Split(md, "\n") {
		switch {
		case strings.HasPrefix(ln, "## Offered load"):
			secs = append(secs, sweepSection{Load: strings.TrimSpace(strings.TrimPrefix(ln, "## Offered load"))})
			allocCol, inMain = -1, false
		case strings.HasPrefix(ln, "|") && len(secs) > 0:
			cells := strings.Split(strings.Trim(ln, "|"), "|")
			for i := range cells {
				cells[i] = strings.TrimSpace(cells[i])
			}
			if len(cells) > 0 && cells[0] == "variant" {
				allocCol = -1
				for i, c := range cells {
					if c == "alloc %" {
						allocCol = i
					}
				}
				inMain = allocCol >= 0
				continue
			}
			if !inMain || strings.HasPrefix(cells[0], "---") || allocCol >= len(cells) {
				continue
			}
			f := strings.Fields(cells[allocCol])
			if len(f) == 0 {
				continue
			}
			if v, err := strconv.ParseFloat(f[0], 64); err == nil {
				s := &secs[len(secs)-1]
				s.Rows = append(s.Rows, sweepRow{cells[0], v})
			}
		default:
			inMain = false
		}
	}
	return secs
}

// breakEvenLines computes the break-even restart time for each defrag family
// (and grace period) in a section against its no-defrag baseline.
func breakEvenLines(sec sweepSection) []string {
	base := map[string]float64{}
	for _, r := range sec.Rows {
		if !strings.Contains(r.Variant, "+defrag") {
			base[r.Variant] = r.Alloc
		}
	}
	type key struct{ fam, grace string }
	groups := map[key][]sweepPoint{}
	for _, r := range sec.Rows {
		m := variantTag.FindStringSubmatch(r.Variant)
		if m == nil {
			continue
		}
		rs, _ := strconv.ParseFloat(m[2], 64)
		k := key{m[1], m[3]}
		groups[k] = append(groups[k], sweepPoint{rs, r.Alloc})
	}
	keys := make([]key, 0, len(groups))
	for k := range groups {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].fam != keys[j].fam {
			return keys[i].fam < keys[j].fam
		}
		return keys[i].grace < keys[j].grace
	})
	var out []string
	for _, k := range keys {
		name := k.fam
		if k.grace != "" {
			name += "@g" + k.grace
		}
		b, ok := base[strings.TrimSuffix(k.fam, "+defrag")]
		if !ok {
			out = append(out, fmt.Sprintf("%s: n/a (no no-defrag baseline row in the report)", name))
			continue
		}
		r, found := breakEven(groups[k], b)
		out = append(out, fmt.Sprintf("%s: %s (baseline alloc %.2f%%)", name, formatBreakEven(r, found), b))
	}
	return out
}

func runBreakEven(args []string) error {
	fs := flag.NewFlagSet("breakeven", flag.ExitOnError)
	in := fs.String("in", "results/sweep-defrag/report.md", "suite 1b sweep report (from make sweep-defrag)")
	fs.Parse(args)
	b, err := os.ReadFile(*in)
	if err != nil {
		return err
	}
	secs := parseSweepReport(string(b))
	if len(secs) == 0 {
		return fmt.Errorf("%s: no \"## Offered load\" sections found", *in)
	}
	fmt.Println("Break-even restart time: smallest swept restart at which defrag stops beating its no-defrag baseline on mean allocation (n/a = defrag wins at every swept restart).")
	for _, s := range secs {
		fmt.Printf("\nOffered load %s\n", s.Load)
		for _, l := range breakEvenLines(s) {
			fmt.Println(l)
		}
	}
	return nil
}
