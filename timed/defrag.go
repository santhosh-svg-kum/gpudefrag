package timed

import (
	"math"
	"math/rand"

	"github.com/santhosh-svg-kum/gpudefrag/mip"
	"github.com/santhosh-svg-kum/gpudefrag/model"
	"github.com/santhosh-svg-kum/gpudefrag/sim"
)

// Planner finds migrations that unblock a pending pod (mip.Defragmenter).
type Planner interface {
	Plan(c *sim.Cluster, blocked model.PodRes, running []mip.Running) (*mip.Plan, string)
}

// DefragConfig enables demand-driven defragmentation.
type DefragConfig struct {
	Planner            Planner
	Interval           float64 // min seconds between defrag ticks
	CheckpointInterval float64 // seconds of work between checkpoints
	Restart            float64 // seconds a migrated pod spends restarting
	// Grace is the eviction grace period: victims keep their resources and the
	// scheduler pauses for Grace seconds before the blocked pod binds (0 = instant).
	Grace float64
	// MaxMoves refuses plans with more migrations than this (0 = unlimited).
	MaxMoves int
	BenefitHorizon float64 // benefit = blocked milli-GPU x this many seconds
	Margin         float64 // execute only if cost <= benefit / (1 + Margin)
	Seed           int64
}

type DefragStats struct {
	Ticks        int
	Plans        int
	Migrations   int
	UnblockedGpu float64 // GPUs requested by blocked pods bound via executed plans
	LostGpuSec   float64 // GPU-seconds of work lost to migration (incl. restart)
	Rejected     map[string]int
}

// phase is job i's checkpoint offset, drawn per job from the seed so that
// checkpoints are not synchronized across pods.
func (d *DefragConfig) phase(i int) float64 {
	return rand.New(rand.NewSource(d.Seed*1_000_003+int64(i))).Float64() * d.CheckpointInterval
}

// lastCheckpoint is the work offset of the latest checkpoint at or before done.
func lastCheckpoint(done, phase, interval float64) float64 {
	if done < phase {
		return 0
	}
	return phase + math.Floor((done-phase)/interval)*interval
}

func (s *state) maybeDefrag() {
	d := s.cfg.Defrag
	now := s.eng.Now()
	if now-s.lastDefrag < d.Interval {
		return
	}
	var blocked *job
	for _, j := range s.pending {
		if len(j.pods) == 1 && j.Pod.Res.GpuNum > 0 && !s.c.AnyFits(j.Pod.Res) {
			blocked = j
			break
		}
	}
	if blocked == nil {
		return
	}
	s.lastDefrag = now
	if s.res.Defrag.Rejected == nil {
		s.res.Defrag.Rejected = map[string]int{}
	}
	s.res.Defrag.Ticks++

	var running []mip.Running
	lost := map[int]float64{}
	for _, j := range s.jobs {
		if !j.running || j.Pod.Res.GpuNum == 0 || len(j.pods) > 1 { // gang pods never move
			continue
		}
		done := j.workDone + math.Max(0, now-j.runStart)
		l := done - lastCheckpoint(done, j.ckptPhase, d.CheckpointInterval)
		lost[j.id] = l
		running = append(running, mip.Running{ID: j.id, Node: j.nodes[0], GPUs: j.gpus[0], Res: j.Pod.Res,
			Cost: float64(j.Pod.Res.TotalMilliGpu()) * (l + d.Restart)})
	}
	plan, why := d.Planner.Plan(s.c, blocked.Pod.Res, running)
	if why != "" {
		s.res.Defrag.Rejected[why]++
		return
	}
	if d.MaxMoves > 0 && len(plan.Moves) > d.MaxMoves {
		s.res.Defrag.Rejected["max-moves"]++
		return
	}
	benefit := float64(blocked.Pod.Res.TotalMilliGpu()) * d.BenefitHorizon
	if plan.Cost > benefit/(1+d.Margin) {
		s.res.Defrag.Rejected["hysteresis"]++
		return
	}

	if d.Grace > 0 {
		s.busy = true // no binds while victims terminate
		s.eng.Push(now+d.Grace, sim.RankDefrag, func() {
			s.busy = false
			for _, m := range plan.Moves {
				if !s.jobs[m.ID].running {
					s.res.Defrag.Rejected["grace-aborted"]++
					s.dirty = true
					s.trigger()
					return
				}
			}
			s.executeDefrag(plan, blocked)
			s.trigger()
		})
		return
	}
	s.executeDefrag(plan, blocked)
}

// executeDefrag migrates the plan's victims and binds the blocked pod, all at
// the current time.
func (s *state) executeDefrag(plan *mip.Plan, blocked *job) {
	d := s.cfg.Defrag
	now := s.eng.Now()
	lost := map[int]float64{}
	for _, m := range plan.Moves {
		j := s.jobs[m.ID]
		done := j.workDone + math.Max(0, now-j.runStart)
		lost[j.id] = done - lastCheckpoint(done, j.ckptPhase, d.CheckpointInterval)
	}
	s.account()
	for _, m := range plan.Moves {
		j := s.jobs[m.ID]
		s.unbindAll(j)
	}
	for _, m := range plan.Moves {
		j := s.jobs[m.ID]
		done := j.workDone + math.Max(0, now-j.runStart)
		j.workDone = done - lost[j.id]
		j.running = false
		s.start(j, []int{m.To}, [][]int{m.GPUs}, now+d.Restart)
		s.res.Defrag.Migrations++
		s.res.Defrag.LostGpuSec += float64(j.Pod.Res.TotalMilliGpu()) / model.Milli * (lost[j.id] + d.Restart)
	}
	s.start(blocked, []int{plan.Target}, [][]int{plan.TargetGPUs}, now)
	rest := s.pending[:0]
	for _, j := range s.pending {
		if j != blocked {
			rest = append(rest, j)
		}
	}
	s.pending = rest
	s.res.Defrag.Plans++
	s.res.Defrag.UnblockedGpu += float64(blocked.Pod.Res.TotalMilliGpu()) / model.Milli
	s.dirty = true
}
