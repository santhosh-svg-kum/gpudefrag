package mip

import "sort"

// patVar is one Boolean variable of the pattern-selection model: choosing it
// fills Node with Pods (batch indices) at exact fragmentation Frag.
type patVar struct {
	Node      int
	Pods      []int
	Frag      float64
	OpensIdle bool
}

// patModel is the pattern-selection model of solve_patterns in
// solver/src/gpudefrag_solver/place.py, as plain data: exactly one variable
// per node (OneHot) and at most one per pod (Cover). Gang, domain and
// objective terms are not part of this struct yet.
type patModel struct {
	Vars   []patVar
	Nodes  []int         // node indices with patterns, ascending
	OneHot [][]int       // OneHot[k]: variable indices of Nodes[k]
	Cover  map[int][]int // pod -> variable indices containing it
}

// buildModel turns patterns into the model. Variable i is pats[i].
func buildModel(pats []pattern) *patModel {
	m := &patModel{Cover: map[int][]int{}}
	byNode := map[int][]int{}
	for i, p := range pats {
		m.Vars = append(m.Vars, patVar{Node: p.node, Pods: p.pods, Frag: p.frag, OpensIdle: p.opensIdle})
		byNode[p.node] = append(byNode[p.node], i)
		for _, pod := range p.pods {
			m.Cover[pod] = append(m.Cover[pod], i)
		}
	}
	for n := range byNode {
		m.Nodes = append(m.Nodes, n)
	}
	sort.Ints(m.Nodes)
	for _, n := range m.Nodes {
		m.OneHot = append(m.OneHot, byNode[n])
	}
	return m
}
