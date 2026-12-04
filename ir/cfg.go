package ir

// cfg holds the control-flow facts of one function: reachability, reverse post-order, immediate
// dominators. Built iteratively (no recursion on input depth).
type cfg struct {
	index map[*Block]int
	preds [][]int
	rpo   []int // reachable blocks in reverse post-order
	order []int // order[b] = position in rpo, -1 if unreachable
	idom  []int // immediate dominator, entry's is itself, -1 unreachable
	tin   []int // dominator-tree interval numbering, for constant-time dominance queries
	tout  []int
}

func buildCFG(f *Func) *cfg {
	n := len(f.Blocks)
	c := &cfg{index: make(map[*Block]int, n), preds: make([][]int, n), order: make([]int, n), idom: make([]int, n)}
	for i, b := range f.Blocks {
		c.index[b] = i
		c.order[i] = -1
		c.idom[i] = -1
	}
	succ := make([][]int, n)
	for i, b := range f.Blocks {
		for _, s := range b.Successors() {
			if j, ok := c.index[s]; ok {
				succ[i] = append(succ[i], j)
				c.preds[j] = append(c.preds[j], i)
			}
		}
	}
	if n == 0 {
		return c
	}
	// iterative DFS post-order
	seen := make([]bool, n)
	type frame struct{ b, next int }
	stack := []frame{{0, 0}}
	seen[0] = true
	var post []int
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.next < len(succ[top.b]) {
			s := succ[top.b][top.next]
			top.next++
			if !seen[s] {
				seen[s] = true
				stack = append(stack, frame{s, 0})
			}
			continue
		}
		post = append(post, top.b)
		stack = stack[:len(stack)-1]
	}
	for i := len(post) - 1; i >= 0; i-- {
		c.order[post[i]] = len(c.rpo)
		c.rpo = append(c.rpo, post[i])
	}
	// Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm".
	c.idom[0] = 0
	for changed := true; changed; {
		changed = false
		for _, b := range c.rpo[1:] {
			nd := -1
			for _, p := range c.preds[b] {
				if c.idom[p] < 0 {
					continue
				}
				if nd < 0 {
					nd = p
				} else {
					nd = c.intersect(nd, p)
				}
			}
			if nd != c.idom[b] {
				c.idom[b] = nd
				changed = true
			}
		}
	}
	c.tin = make([]int, n)
	c.tout = make([]int, n)
	kids := make([][]int, n)
	for _, b := range c.rpo[1:] {
		kids[c.idom[b]] = append(kids[c.idom[b]], b)
	}
	clock := 0
	type fr struct{ b, next int }
	st := []fr{{0, 0}}
	c.tin[0] = clock
	clock++
	for len(st) > 0 {
		top := &st[len(st)-1]
		if top.next < len(kids[top.b]) {
			k := kids[top.b][top.next]
			top.next++
			c.tin[k] = clock
			clock++
			st = append(st, fr{k, 0})
			continue
		}
		c.tout[top.b] = clock
		clock++
		st = st[:len(st)-1]
	}
	return c
}

func (c *cfg) intersect(a, b int) int {
	for a != b {
		for c.order[a] > c.order[b] {
			a = c.idom[a]
		}
		for c.order[b] > c.order[a] {
			b = c.idom[b]
		}
	}
	return a
}

// dominates reports whether block a dominates block b (both reachable).
func (c *cfg) dominates(a, b int) bool { return c.tin[a] <= c.tin[b] && c.tout[b] <= c.tout[a] }
