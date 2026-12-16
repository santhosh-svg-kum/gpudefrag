package main

import (
	"fmt"
	"strings"

	"github.com/santhosh-svg-kum/gpudefrag/timed"
)

// provisionConfig maps -provision-latency to the timed simulator's setting;
// a latency of 0 or less leaves provisioning off.
func provisionConfig(latency float64, groupCap bool, idleRelease float64) *timed.ProvisionConfig {
	if latency <= 0 {
		return nil
	}
	return &timed.ProvisionConfig{Latency: latency, GroupCap: groupCap, IdleRelease: idleRelease}
}

// provisionNote is the report-header sentence for -provision-latency; empty
// when provisioning is off.
func provisionNote(latency float64, groupCap bool, idleRelease float64) string {
	if latency <= 0 {
		return ""
	}
	per := "pending pod that fits nowhere"
	if groupCap {
		per = "group of pending pods that fit nowhere and share candidate nodes (-provision-group-cap)"
	}
	rel := "nodes never released"
	if idleRelease > 0 {
		rel = fmt.Sprintf("nodes released after %.0f s idle (-provision-idle-release)", idleRelease)
	}
	return fmt.Sprintf(". Node provisioning is ON: %.0f s latency, one copy of the first node per %s, %s (extra capacity is excluded from the allocation denominator)", latency, per, rel)
}

// provisionTable reports nodes provisioned and billed node-seconds for the
// runs at one load, mean ± 95% CI across seeds. Empty when no run had
// provisioning on.
func provisionTable(vs []string, load float64, runs []run1b) string {
	on := false
	for _, r := range runs {
		on = on || (r.ProvisionOn && r.Load == load)
	}
	if !on {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Provisioned capacity (billed from request to the last simulated event), mean ± 95%% CI across seeds:\n\n| variant | nodes provisioned | provisioned node-hours |\n|---|---|---|\n")
	for _, v := range vs {
		var n, h []float64
		for _, r := range runs {
			if r.Variant == v && r.Load == load {
				n = append(n, float64(r.Provisioned))
				h = append(h, r.ProvNodeSec/3600)
			}
		}
		nm, nc := meanCI(n)
		hm, hc := meanCI(h)
		fmt.Fprintf(&b, "| %s | %.1f ± %.1f | %.2f ± %.2f |\n", v, nm, nc, hm, hc)
	}
	b.WriteString("\n")
	return b.String()
}
