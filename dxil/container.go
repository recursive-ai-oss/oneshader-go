package dxil

import (
	"crypto/md5"
	"encoding/binary"
	"math/bits"
)

// Shader kinds in the DXIL program header.
const (
	kindPixel   = 0
	kindVertex  = 1
	kindCompute = 5
)

// sigElem is one signature element, as the metadata, the ISG1/OSG1 parts and PSV0 describe it.
type sigElem struct {
	name     string
	index    int
	kind     int // semantic kind (DXIL SemanticKind)
	sysVal   int // D3D name used by ISG1/OSG1
	comp     int // DXIL component type (9 = float32)
	interp   int
	rows     int
	cols     int
	startRow int
	startCol int
	mask     int // components allocated
	use      int // components read (inputs)
	id       int
	// stream-out and dynamic indexing are not supported.
}

// psvRes is one resource in PSV0.
type psvRes struct {
	typ, space, lower, upper, kind, flags uint32
}

// shaderInfo is everything the container parts need beyond the bitcode.
type shaderInfo struct {
	kind         int
	major, minor int
	entry        string
	threads      [3]uint32
	inputs       []*sigElem
	outputs      []*sigElem
	res          []psvRes
	flags        uint64 // DXIL shader flags
	usesViewID   bool
	posPresent   bool
	depthOut     int
	sampleFreq   bool
	dep          [][]uint32 // per output scalar, bitset over input scalars
	nIn, nOut    int        // scalar counts of the dependency table
	waveMin      uint32
	waveMax      uint32
}

func put32(b []byte, v uint32) []byte {
	return binary.LittleEndian.AppendUint32(b, v)
}

func pad4(b []byte) []byte {
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	return b
}

// sfiFlags maps DXIL shader flags to the feature bits of the SFI0 part.
func sfiFlags(f uint64) uint64 {
	m := [][2]uint{{2, 0}, {17, 1}, {16, 2}, {15, 3}, {5, 4}, {6, 5}, {7, 6}, {14, 7}, {12, 8}, {11, 9}, {10, 10}, {13, 11}, {18, 12}, {9, 13}, {19, 14}, {20, 15}, {21, 16}, {22, 17}, {23, 18}, {24, 19}, {25, 20}, {26, 21}, {27, 22}, {28, 23}, {29, 24}, {30, 25}, {31, 26}, {32, 27}, {33, 28}, {34, 29}, {35, 30}}
	if f>>23&1 != 0 {
		// With native 16-bit types the module flag for low precision is set, but the feature word reports
		// native low precision only, not minimum-precision data types.
		f &^= 1 << 5
	}
	var o uint64
	for _, p := range m {
		if f>>p[0]&1 != 0 {
			o |= 1 << p[1]
		}
	}
	return o
}

// sigPart writes ISG1 or OSG1: an element count, the table offset, 32-byte elements, then the names.
func sigPart(els []*sigElem, output bool) []byte {
	var b []byte
	n := 0 // the part lists one entry per register row, an array or matrix element being several
	for _, e := range els {
		n += max(e.rows, 1)
	}
	b = put32(b, uint32(n))
	b = put32(b, 8)
	names := []byte{}
	base := 8 + 32*n
	offOf := map[string]int{} // a semantic name is stored once, however many elements use it
	for _, e := range els {
		off, seen := offOf[e.name]
		if !seen {
			off = base + len(names)
			offOf[e.name] = off
			names = append(names, e.name...)
			names = append(names, 0)
		}
		for r := 0; r < max(e.rows, 1); r++ {
			b = put32(b, 0) // stream
			b = put32(b, uint32(off))
			b = put32(b, uint32(e.index+r))
			b = put32(b, uint32(e.sysVal))
			b = put32(b, uint32(psvComp(e.comp)))
			reg := uint32(0xFFFFFFFF)
			if e.startRow >= 0 {
				reg = uint32(e.startRow + r)
			}
			b = put32(b, reg)
			rw := uint32(e.use)
			if output {
				rw = uint32(^e.mask & 0xf)
			}
			b = put32(b, uint32(e.mask)|rw<<8)
			b = put32(b, 0) // minimum precision
		}
	}
	b = append(b, names...)
	return pad4(b)
}

// psvPart writes PSV0 (pipeline state validation info) version 3 as the validator expects it.
func psvPart(si *shaderInfo) []byte {
	var b []byte
	b = put32(b, 52)
	// union: stage specific
	switch si.kind {
	case kindVertex:
		p := uint32(0)
		if si.posPresent {
			p = 1
		}
		b = put32(b, p)
		b = put32(b, 0)
		b = put32(b, 0)
		b = put32(b, 0)
	case kindPixel:
		w := uint32(si.depthOut)
		if si.sampleFreq {
			w |= 1 << 8
		}
		b = put32(b, w)
		b = put32(b, 0)
		b = put32(b, 0)
		b = put32(b, 0)
	default:
		b = put32(b, 0)
		b = put32(b, 0)
		b = put32(b, 0)
		b = put32(b, 0)
	}
	b = put32(b, si.waveMin)
	b = put32(b, si.waveMax)
	view := uint32(0)
	if si.usesViewID {
		view = 1
	}
	b = put32(b, uint32(si.kind)|view<<8)
	vecs := func(els []*sigElem) uint32 {
		n := 0
		for _, e := range els {
			if e.startRow+e.rows > n {
				n = e.startRow + e.rows
			}
		}
		return uint32(n)
	}
	b = put32(b, uint32(len(si.inputs))|uint32(len(si.outputs))<<8|vecs(si.inputs)<<24)
	b = put32(b, vecs(si.outputs))
	b = put32(b, si.threads[0])
	b = put32(b, si.threads[1])
	b = put32(b, si.threads[2])
	// string table: a leading NUL, each arbitrary semantic name, then the entry name.
	st := []byte{0}
	nameOff := func(e *sigElem) uint32 {
		if e.kind != 0 {
			return 0
		}
		o := uint32(len(st))
		st = append(st, e.name...)
		st = append(st, 0)
		return o
	}
	inOff := make([]uint32, len(si.inputs))
	outOff := make([]uint32, len(si.outputs))
	for i, e := range si.inputs {
		inOff[i] = nameOff(e)
	}
	for i, e := range si.outputs {
		outOff[i] = nameOff(e)
	}
	entry := uint32(len(st))
	st = append(st, si.entry...)
	st = append(st, 0)
	b = put32(b, entry)
	b = put32(b, uint32(len(si.res)))
	if len(si.res) > 0 {
		b = put32(b, 24)
		for _, r := range si.res {
			b = put32(b, r.typ)
			b = put32(b, r.space)
			b = put32(b, r.lower)
			b = put32(b, r.upper)
			b = put32(b, r.kind)
			b = put32(b, r.flags)
		}
	}
	st = pad4(st)
	b = put32(b, uint32(len(st)))
	b = append(b, st...)
	// semantic index table: the indices of each element, listed in element order.
	var idx []uint32
	idxOff := func(e *sigElem) uint32 {
		seq := make([]uint32, e.rows)
		for r := range seq {
			seq[r] = uint32(e.index + r)
		}
		for o := 0; o+len(seq) <= len(idx); o++ {
			same := true
			for k, v := range seq {
				same = same && idx[o+k] == v
			}
			if same {
				return uint32(o)
			}
		}
		o := uint32(len(idx))
		idx = append(idx, seq...)
		return o
	}
	var els []byte
	elem := func(e *sigElem, nameOff uint32) {
		els = put32(els, nameOff)
		els = put32(els, idxOff(e))
		cols := uint32(e.cols)
		startRow := 0
		if e.startRow >= 0 {
			cols |= uint32(e.startCol&3)<<4 | 1<<6
			startRow = e.startRow
		}
		els = append(els, byte(e.rows), byte(startRow), byte(cols), byte(e.kind))
		els = append(els, byte(psvComp(e.comp)), byte(e.interp), 0, 0)
	}
	for i, e := range si.inputs {
		elem(e, inOff[i])
	}
	for i, e := range si.outputs {
		elem(e, outOff[i])
	}
	b = put32(b, uint32(len(idx)))
	for _, v := range idx {
		b = put32(b, v)
	}
	if len(si.inputs)+len(si.outputs) > 0 {
		b = put32(b, 16)
		b = append(b, els...)
	}
	outWords := int(vecs(si.outputs)*4+31) / 32
	for r := 0; r < int(vecs(si.inputs))*4; r++ {
		for w := 0; w < outWords; w++ {
			var v uint32
			if r < len(si.dep) && w < len(si.dep[r]) {
				v = si.dep[r][w]
			}
			b = put32(b, v)
		}
	}
	return b
}

// programPart wraps bitcode in the DXIL part's program header.
func programPart(si *shaderInfo, bc []byte) []byte {
	var b []byte
	b = put32(b, uint32(si.kind)<<16|uint32(si.major)<<4|uint32(si.minor))
	size := (24 + len(bc) + 3) / 4
	b = put32(b, uint32(size))
	b = append(b, 'D', 'X', 'I', 'L')
	b = put32(b, 0x100|uint32(si.minor))
	b = put32(b, 16)
	b = put32(b, uint32(len(bc)))
	b = append(b, bc...)
	return pad4(b)
}

type part struct {
	tag  string
	data []byte
}

// assemble builds a signed container: the parts, the shader hash (MD5 of the bitcode) and the container
// digest over everything after the digest field.
func assemble(si *shaderInfo, bc []byte) []byte {
	sfi := binary.LittleEndian.AppendUint64(nil, sfiFlags(si.flags))
	h := md5.Sum(bc)
	hash := append(put32(nil, 0), h[:]...)
	parts := []part{
		{"SFI0", sfi},
		{"ISG1", sigPart(si.inputs, false)},
		{"OSG1", sigPart(si.outputs, true)},
		{"PSV0", psvPart(si)},
		{"HASH", hash},
		{"DXIL", programPart(si, bc)},
	}
	hdr := 32 + 4*len(parts)
	total := hdr
	for _, p := range parts {
		total += 8 + len(p.data)
	}
	out := make([]byte, 0, total)
	out = append(out, 'D', 'X', 'B', 'C')
	out = append(out, make([]byte, 16)...)
	out = binary.LittleEndian.AppendUint16(out, 1)
	out = binary.LittleEndian.AppendUint16(out, 0)
	out = put32(out, uint32(total))
	out = put32(out, uint32(len(parts)))
	off := hdr
	for _, p := range parts {
		out = put32(out, uint32(off))
		off += 8 + len(p.data)
	}
	for _, p := range parts {
		out = append(out, p.tag...)
		out = put32(out, uint32(len(p.data)))
		out = append(out, p.data...)
	}
	d := containerDigest(out[20:])
	copy(out[4:20], d[:])
	return out
}

// containerDigest is the container checksum: MD5's compression function over the data with a length
// block of its own making (the bit count in the first word, a derived value in the last).
func containerDigest(data []byte) [16]byte {
	st := [4]uint32{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476}
	n := len(data)
	nb := uint32(n * 8)
	nb2 := nb>>2 | 1
	full := n / 64
	for i := 0; i < full; i++ {
		md5Block(&st, data[i*64:i*64+64])
	}
	rem := data[full*64:]
	r := len(rem)
	var blk [64]byte
	if r >= 56 {
		copy(blk[:], rem)
		blk[r] = 0x80
		md5Block(&st, blk[:])
		blk = [64]byte{}
		binary.LittleEndian.PutUint32(blk[0:], nb)
		binary.LittleEndian.PutUint32(blk[60:], nb2)
		md5Block(&st, blk[:])
	} else {
		binary.LittleEndian.PutUint32(blk[0:], nb)
		copy(blk[4:], rem)
		blk[4+r] = 0x80
		binary.LittleEndian.PutUint32(blk[60:], nb2)
		md5Block(&st, blk[:])
	}
	var out [16]byte
	for i, v := range st {
		binary.LittleEndian.PutUint32(out[4*i:], v)
	}
	return out
}

var md5K = func() [64]uint32 {
	// floor(abs(sin(i+1)) * 2^32), from the table in the MD5 definition, generated without math.Sin to stay
	// bit-exact on every platform.
	return [64]uint32{
		0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
		0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
		0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
		0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
		0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
		0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
		0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
		0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
	}
}()

var md5S = [64]uint{
	7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
	5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
	4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
	6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
}

func md5Block(st *[4]uint32, blk []byte) {
	var m [16]uint32
	for i := range m {
		m[i] = binary.LittleEndian.Uint32(blk[4*i:])
	}
	a, b, c, d := st[0], st[1], st[2], st[3]
	for i := 0; i < 64; i++ {
		var f uint32
		var g int
		switch {
		case i < 16:
			f, g = b&c|^b&d, i
		case i < 32:
			f, g = d&b|^d&c, (5*i+1)%16
		case i < 48:
			f, g = b^c^d, (3*i+5)%16
		default:
			f, g = c^(b|^d), (7*i)%16
		}
		f += a + md5K[i] + m[g]
		a, d, c = d, c, b
		b += bits.RotateLeft32(f, int(md5S[i]))
	}
	st[0] += a
	st[1] += b
	st[2] += c
	st[3] += d
}

// psvComp maps a DXIL component type to the numbering ISG1, OSG1 and PSV0 use (float32 is 3, not 9).
func psvComp(c int) int {
	switch c {
	case 4:
		return 2
	case 5:
		return 1
	case 2:
		return 5
	case 3:
		return 4
	case 8:
		return 6
	case 9:
		return 3
	case 6:
		return 8
	case 7:
		return 7
	case 10:
		return 9
	}
	return 0
}
