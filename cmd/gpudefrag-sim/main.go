// Command gpudefrag-sim runs gpudefrag experiments.
//
//	gpudefrag-sim calib -data data -out results/calib
package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "calib":
		err = runCalib(os.Args[2:])
	case "suite1a":
		err = runSuite1a(os.Args[2:])
	case "suite1b":
		err = runSuite1b(os.Args[2:])
	case "breakeven":
		err = runBreakEven(os.Args[2:])
	case "replay":
		err = runReplay(os.Args[2:])
	case "replay-diff":
		err = runReplayDiff(os.Args[2:])
	case "suite2":
		err = runSuite2(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: gpudefrag-sim calib|suite1a|suite1b|suite2|breakeven|replay|replay-diff [flags]")
	os.Exit(2)
}
