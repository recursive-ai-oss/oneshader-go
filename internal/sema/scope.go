package sema

import (
	"recursiveai.org/go/oneshader/layout"
)

// TypeSym is a name that denotes a type: a struct, enum, typedef, template parameter binding, or a struct
// template.
type TypeSym struct {
	Name string
	Type layout.Type
	// Struct is set when Type is a struct made from a declaration.
	Struct *Struct
	// Enum is set for an enum, to look enumerators up through "E::A".
	Enum *enumSym
	// Tmpl is set for a struct template; Type is nil then.
	Tmpl *structTemplate
}

type enumSym struct {
	Type    *layout.EnumType
	Members map[string]*Var
	Scoped  bool
}

// Namespace is a namespace's scope.
type Namespace struct {
	Name  string
	scope *scope
}

type scope struct {
	parent *scope
	names  map[string]any
	order  []string
	usings []*scope
	// strct is set for the member scope of a struct: lookups through it also find base-struct members.
	strct *Struct
	// fn is set for function-body scopes.
	fn *Func
}

func newScope(parent *scope) *scope {
	return &scope{parent: parent, names: map[string]any{}}
}

func (s *scope) declare(name string, sym any) {
	if _, ok := s.names[name]; !ok {
		s.order = append(s.order, name)
	}
	s.names[name] = sym
}

func (s *scope) local(name string) any { return s.names[name] }

// lookup finds name in s, its using-directives, then its parents.
func (s *scope) lookup(name string) any {
	for sc := s; sc != nil; sc = sc.parent {
		if v, ok := sc.names[name]; ok {
			return v
		}
		for _, u := range sc.usings {
			if v := u.lookupIn(name, 0); v != nil {
				return v
			}
		}
		if sc.strct != nil {
			for b := sc.strct.Base; b != nil; b = b.Base {
				if v, ok := b.scope.names[name]; ok {
					return v
				}
			}
		}
	}
	return nil
}

// lookupIn looks only in s and what it uses (for qualified names and using-directives).
func (s *scope) lookupIn(name string, depth int) any {
	if v, ok := s.names[name]; ok {
		return v
	}
	if depth > 16 {
		return nil
	}
	for _, u := range s.usings {
		if v := u.lookupIn(name, depth+1); v != nil {
			return v
		}
	}
	return nil
}

// visibleNames lists the names visible from s, innermost first, each once.
func (s *scope) visibleNames() []string {
	var out []string
	seen := map[string]bool{}
	add := func(sc *scope) {
		for _, n := range sc.order {
			if !seen[n] {
				seen[n] = true
				out = append(out, n)
			}
		}
	}
	for sc := s; sc != nil; sc = sc.parent {
		add(sc)
		for _, u := range sc.usings {
			add(u)
		}
		if sc.strct != nil {
			for b := sc.strct.Base; b != nil; b = b.Base {
				add(b.scope)
			}
		}
	}
	return out
}

// suggest returns the visible name closest to name, or "" when nothing is close enough to be a likely
// typing mistake.
func suggest(name string, candidates []string) string {
	limit := len(name) / 3
	if limit < 1 {
		limit = 1
	}
	if limit > 3 {
		limit = 3
	}
	best, bestD := "", limit+1
	for _, c := range candidates {
		if c == name || len(c) == 0 || c[0] == '$' {
			continue
		}
		d := editDistance(name, c, bestD)
		if d < bestD {
			best, bestD = c, d
		}
	}
	return best
}

// editDistance is the optimal string alignment distance (insert, delete, substitute, swap neighbours),
// giving up above max.
func editDistance(a, b string, max int) int {
	la, lb := len(a), len(b)
	if la-lb >= max || lb-la >= max {
		return max
	}
	prev2 := make([]int, lb+1)
	prev := make([]int, lb+1)
	cur := make([]int, lb+1)
	for j := 0; j <= lb; j++ {
		prev[j] = j
	}
	for i := 1; i <= la; i++ {
		cur[0] = i
		rowMin := cur[0]
		for j := 1; j <= lb; j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			v := prev[j-1] + cost
			if x := prev[j] + 1; x < v {
				v = x
			}
			if x := cur[j-1] + 1; x < v {
				v = x
			}
			if i > 1 && j > 1 && a[i-1] == b[j-2] && a[i-2] == b[j-1] {
				if x := prev2[j-2] + 1; x < v {
					v = x
				}
			}
			cur[j] = v
			if v < rowMin {
				rowMin = v
			}
		}
		if rowMin >= max {
			return max
		}
		prev2, prev, cur = prev, cur, prev2
	}
	if prev[lb] > max {
		return max
	}
	return prev[lb]
}
