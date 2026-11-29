package main

import "github.com/santhosh-svg-kum/gpudefrag/timed"

// provisionConfig maps -provision-latency to the timed simulator's setting;
// a latency of 0 or less leaves provisioning off.
func provisionConfig(latency float64) *timed.ProvisionConfig {
	if latency <= 0 {
		return nil
	}
	return &timed.ProvisionConfig{Latency: latency}
}
