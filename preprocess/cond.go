package preprocess

import (
	"strconv"
	"strings"

	"recursiveai.org/go/oneshader/diag"
	"recursiveai.org/go/oneshader/syntax"
)

type cval struct {
	v int64
	u bool // unsigned
}

type condEval struct {
	toks []syntax.Token
	i    int
	pp   *pre
	at   diag.Span
	err  bool
}

// evalCondition evaluates the expression of #if or #elif. A malformed expression is one diagnostic and
// counts as false.
func (pp *pre) evalCondition(f *fileCtx, hash syntax.Token, toks []syntax.Token) bool {
	// "defined" is resolved before macro expansion.
	var prepared []syntax.Token
	failed := false
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if t.Kind == syntax.Identifier && t.Text == "defined" {
			j := i + 1
			paren := j < len(toks) && toks[j].Kind == syntax.LParen
			if paren {
				j++
			}
			if j >= len(toks) || toks[j].Kind != syntax.Identifier || paren && (j+1 >= len(toks) || toks[j+1].Kind != syntax.RParen) {
				pp.report(diag.Error, diag.CodeBadDefined, "defined needs a macro name: defined(NAME) or defined NAME", t.Span)
				failed = true
				break
			}
			_, def := pp.macros[toks[j].Text]
			txt := "0"
			if def {
				txt = "1"
			}
			prepared = append(prepared, syntax.Token{Kind: syntax.IntLiteral, Text: txt, Span: t.Span})
			i = j
			if paren {
				i++
			}
			continue
		}
		prepared = append(prepared, t)
	}
	if failed {
		return false
	}
	ex := pp.expandSlice(prepared, 0, nil)
	if pp.stopped {
		return false
	}
	e := &condEval{toks: ex, pp: pp, at: hash.Span}
	if len(ex) == 0 {
		e.fail("#if needs an expression")
		return false
	}
	v := e.ternary(false)
	if !e.err && e.i < len(e.toks) {
		e.fail("unexpected '" + e.toks[e.i].Text + "' in the #if expression")
	}
	if e.err {
		return false
	}
	return v.v != 0
}

func (e *condEval) fail(msg string) {
	if e.err {
		return
	}
	e.err = true
	sp := e.at
	if e.i < len(e.toks) {
		sp = e.toks[e.i].Span
	}
	e.pp.report(diag.Error, diag.CodeBadCondition, msg+"; fix the condition", sp)
}

func (e *condEval) peek() syntax.Kind {
	if e.i < len(e.toks) {
		return e.toks[e.i].Kind
	}
	return syntax.EndOfFile
}

func (e *condEval) ternary(skip bool) cval {
	c := e.binary(1, skip)
	if e.err || e.peek() != syntax.Question {
		return c
	}
	e.i++
	a := e.ternary(skip || c.v == 0)
	if e.peek() != syntax.Colon {
		e.fail("expected ':' in the conditional operator")
		return cval{}
	}
	e.i++
	b := e.ternary(skip || c.v != 0)
	r := b
	if c.v != 0 {
		r = a
	}
	r.u = a.u || b.u
	return r
}

func condPrec(k syntax.Kind) int {
	switch k {
	case syntax.PipePipe:
		return 1
	case syntax.AmpAmp:
		return 2
	case syntax.Pipe:
		return 3
	case syntax.Caret:
		return 4
	case syntax.Amp:
		return 5
	case syntax.EqualEqual, syntax.BangEqual:
		return 6
	case syntax.Less, syntax.Greater, syntax.LessEqual, syntax.GreaterEqual:
		return 7
	case syntax.LessLess, syntax.GreaterGreater:
		return 8
	case syntax.Plus, syntax.Minus:
		return 9
	case syntax.Star, syntax.Slash, syntax.Percent:
		return 10
	}
	return 0
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func (e *condEval) binary(min int, skip bool) cval {
	left := e.unary(skip)
	for !e.err {
		k := e.peek()
		prec := condPrec(k)
		if prec == 0 || prec < min {
			return left
		}
		e.i++
		// && and || do not evaluate the right side when the left decides.
		rskip := skip
		if k == syntax.AmpAmp && left.v == 0 || k == syntax.PipePipe && left.v != 0 {
			rskip = true
		}
		opTok := e.toks[e.i-1]
		right := e.binary(prec+1, rskip)
		if e.err {
			return cval{}
		}
		left = e.apply(k, left, right, skip, opTok)
	}
	return left
}

func (e *condEval) apply(k syntax.Kind, a, b cval, skip bool, op syntax.Token) cval {
	u := a.u || b.u
	switch k {
	case syntax.PipePipe:
		return cval{v: b2i(a.v != 0 || b.v != 0)}
	case syntax.AmpAmp:
		return cval{v: b2i(a.v != 0 && b.v != 0)}
	case syntax.Pipe:
		return cval{a.v | b.v, u}
	case syntax.Caret:
		return cval{a.v ^ b.v, u}
	case syntax.Amp:
		return cval{a.v & b.v, u}
	case syntax.EqualEqual:
		return cval{v: b2i(a.v == b.v)}
	case syntax.BangEqual:
		return cval{v: b2i(a.v != b.v)}
	case syntax.Less, syntax.Greater, syntax.LessEqual, syntax.GreaterEqual:
		var lt, eq bool
		if u {
			lt, eq = uint64(a.v) < uint64(b.v), a.v == b.v
		} else {
			lt, eq = a.v < b.v, a.v == b.v
		}
		switch k {
		case syntax.Less:
			return cval{v: b2i(lt)}
		case syntax.Greater:
			return cval{v: b2i(!lt && !eq)}
		case syntax.LessEqual:
			return cval{v: b2i(lt || eq)}
		}
		return cval{v: b2i(!lt)}
	case syntax.LessLess:
		if b.v < 0 || b.v >= 64 {
			return cval{0, a.u}
		}
		return cval{int64(uint64(a.v) << uint(b.v)), a.u}
	case syntax.GreaterGreater:
		if b.v < 0 || b.v >= 64 {
			if a.u || a.v >= 0 {
				return cval{0, a.u}
			}
			return cval{-1, a.u}
		}
		if a.u {
			return cval{int64(uint64(a.v) >> uint(b.v)), true}
		}
		return cval{a.v >> uint(b.v), false}
	case syntax.Plus:
		return cval{a.v + b.v, u}
	case syntax.Minus:
		return cval{a.v - b.v, u}
	case syntax.Star:
		return cval{a.v * b.v, u}
	case syntax.Slash, syntax.Percent:
		if b.v == 0 {
			if !skip {
				e.pp.report(diag.Error, diag.CodeDivisionByZero, "division by zero in the #if expression; check the divisor", op.Span)
				e.err = true
			}
			return cval{}
		}
		if u {
			if k == syntax.Slash {
				return cval{int64(uint64(a.v) / uint64(b.v)), true}
			}
			return cval{int64(uint64(a.v) % uint64(b.v)), true}
		}
		if b.v == -1 {
			if k == syntax.Slash {
				return cval{-a.v, false}
			}
			return cval{0, false}
		}
		if k == syntax.Slash {
			return cval{a.v / b.v, false}
		}
		return cval{a.v % b.v, false}
	}
	return cval{}
}

func (e *condEval) unary(skip bool) cval {
	switch e.peek() {
	case syntax.Plus:
		e.i++
		return e.unary(skip)
	case syntax.Minus:
		e.i++
		v := e.unary(skip)
		return cval{-v.v, v.u}
	case syntax.Tilde:
		e.i++
		v := e.unary(skip)
		return cval{^v.v, v.u}
	case syntax.Bang:
		e.i++
		v := e.unary(skip)
		return cval{v: b2i(v.v == 0)}
	case syntax.LParen:
		e.i++
		v := e.ternary(skip)
		if e.err {
			return cval{}
		}
		if e.peek() != syntax.RParen {
			e.fail("expected ')' in the #if expression")
			return cval{}
		}
		e.i++
		return v
	case syntax.IntLiteral:
		t := e.toks[e.i]
		e.i++
		s := strings.ToLower(t.Text)
		u := false
		for strings.HasSuffix(s, "u") || strings.HasSuffix(s, "l") {
			if strings.HasSuffix(s, "u") {
				u = true
			}
			s = s[:len(s)-1]
		}
		base := 10
		switch {
		case strings.HasPrefix(s, "0x"):
			base, s = 16, s[2:]
		case len(s) > 1 && s[0] == '0':
			base, s = 8, s[1:]
		}
		v, err := strconv.ParseUint(s, base, 64)
		if err != nil {
			e.i--
			e.fail("the number " + t.Text + " is not valid in an #if expression")
			return cval{}
		}
		if v > 1<<63-1 {
			u = true
		}
		return cval{int64(v), u}
	case syntax.CharLiteral:
		t := e.toks[e.i]
		e.i++
		return cval{v: charValue(t.Text)}
	case syntax.Identifier:
		t := e.toks[e.i]
		e.i++
		if t.Text == "true" {
			return cval{v: 1}
		}
		return cval{} // an identifier that is not a macro is 0
	case syntax.FloatLiteral:
		e.fail("floating-point numbers are not allowed in an #if expression")
		return cval{}
	}
	if e.i < len(e.toks) {
		e.fail("unexpected '" + e.toks[e.i].Text + "' in the #if expression")
	} else {
		e.fail("the #if expression ends too soon")
	}
	return cval{}
}

// charValue is the value of a character literal such as 'a' or '\n'.
func charValue(s string) int64 {
	if len(s) < 3 {
		return 0
	}
	b := s[1 : len(s)-1]
	if b[0] != '\\' {
		r := []rune(b)
		return int64(r[0])
	}
	if len(b) == 1 {
		return '\\'
	}
	switch b[1] {
	case 'n':
		return '\n'
	case 't':
		return '\t'
	case 'r':
		return '\r'
	case 'a':
		return 7
	case 'b':
		return 8
	case 'f':
		return 12
	case 'v':
		return 11
	case 'x':
		v, _ := strconv.ParseInt(b[2:], 16, 32)
		return v
	case '0', '1', '2', '3', '4', '5', '6', '7':
		v, _ := strconv.ParseInt(b[1:], 8, 32)
		return v
	}
	return int64(b[1])
}
