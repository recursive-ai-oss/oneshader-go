package dxil

// bitWriter writes the LLVM bitstream container: little-endian bit fields, variable bit rate integers,
// blocks with a length word that is patched when the block ends, and unabbreviated records. Abbreviations
// are never defined; every record uses the generic form, which every reader accepts.
type bitWriter struct {
	buf   []byte
	cur   uint64
	nbits uint
	// open blocks: abbreviation width to restore and the word index of the length field.
	stack []blockFrame
	width uint // current abbreviation id width
}

type blockFrame struct {
	outer   uint
	lenAt   int // byte offset of the length word
	started int // byte offset just after the length word
}

func newBitWriter() *bitWriter { return &bitWriter{width: 2} }

func (w *bitWriter) emit(v uint64, n uint) {
	for n > 0 {
		take := 32 - w.nbits
		if take > n {
			take = n
		}
		w.cur |= (v & (1<<take - 1)) << w.nbits
		w.nbits += take
		v >>= take
		n -= take
		if w.nbits == 32 {
			w.flushWord()
		}
	}
}

func (w *bitWriter) flushWord() {
	w.buf = append(w.buf, byte(w.cur), byte(w.cur>>8), byte(w.cur>>16), byte(w.cur>>24))
	w.cur, w.nbits = 0, 0
}

func (w *bitWriter) align32() {
	if w.nbits > 0 {
		w.flushWord()
	}
}

// vbr writes v as a variable bit rate integer with chunks of n bits.
func (w *bitWriter) vbr(v uint64, n uint) {
	hi := uint64(1) << (n - 1)
	for v >= hi {
		w.emit(v&(hi-1)|hi, n)
		v >>= n - 1
	}
	w.emit(v, n)
}

// enter starts a sub-block with the block id and the abbreviation width used inside it.
func (w *bitWriter) enter(id uint64, abbrevWidth uint) {
	w.emit(1, w.width) // ENTER_SUBBLOCK
	w.vbr(id, 8)
	w.vbr(uint64(abbrevWidth), 4)
	w.align32()
	w.stack = append(w.stack, blockFrame{outer: w.width, lenAt: len(w.buf), started: len(w.buf) + 4})
	w.emit(0, 32)
	w.width = abbrevWidth
}

func (w *bitWriter) leave() {
	w.emit(0, w.width) // END_BLOCK
	w.align32()
	f := w.stack[len(w.stack)-1]
	w.stack = w.stack[:len(w.stack)-1]
	words := uint32((len(w.buf) - f.started) / 4)
	w.buf[f.lenAt] = byte(words)
	w.buf[f.lenAt+1] = byte(words >> 8)
	w.buf[f.lenAt+2] = byte(words >> 16)
	w.buf[f.lenAt+3] = byte(words >> 24)
	w.width = f.outer
}

// record writes an unabbreviated record.
func (w *bitWriter) record(code uint64, ops ...uint64) {
	w.emit(3, w.width)
	w.vbr(code, 6)
	w.vbr(uint64(len(ops)), 6)
	for _, o := range ops {
		w.vbr(o, 6)
	}
}

// bytes returns the finished stream; every block must be closed.
func (w *bitWriter) bytes() []byte {
	w.align32()
	return w.buf
}

// signed folds a signed value into the sign-in-low-bit form LLVM uses for constants and phi operands.
func signed(v int64) uint64 {
	if v >= 0 {
		return uint64(v) << 1
	}
	return uint64(-v)<<1 | 1
}
