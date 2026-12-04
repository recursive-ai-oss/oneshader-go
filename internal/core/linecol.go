// Package core holds what the compiler packages share and the public packages must not expose: the default
// limits and the UTF-16 position converter.
package core

import "unicode/utf8"

// LineColumn converts a UTF-16 offset into src to a 1-based line and column. A line ends at "\n", "\r\n"
// or a lone "\r". Offsets past the end clamp to the end. A tab is one column.
func LineColumn(src []byte, offset int) (line, column int) {
	line, column = 1, 1
	pos := 0
	for i := 0; i < len(src) && pos < offset; {
		c := src[i]
		switch {
		case c == '\n':
			line++
			column = 1
			i++
			pos++
		case c == '\r':
			if i+1 < len(src) && src[i+1] == '\n' {
				// The pair is one line break; the offset of the '\n' is the column after the '\r'.
				if pos+1 == offset {
					column++
					return line, column
				}
				i += 2
				pos += 2
			} else {
				i++
				pos++
			}
			line++
			column = 1
		case c < utf8.RuneSelf:
			column++
			i++
			pos++
		default:
			r, n := utf8.DecodeRune(src[i:])
			w := 1
			if r >= 0x10000 && n == 4 {
				w = 2
			}
			i += n
			pos += w
			column += w
		}
	}
	return line, column
}
