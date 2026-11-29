package main

import "testing"

func TestProvisionConfigZeroIsOff(t *testing.T) {
	for _, l := range []float64{0, -1} {
		if provisionConfig(l) != nil {
			t.Fatalf("latency %v should leave provisioning off", l)
		}
	}
	if c := provisionConfig(120); c == nil || c.Latency != 120 {
		t.Fatalf("got %+v", c)
	}
}
