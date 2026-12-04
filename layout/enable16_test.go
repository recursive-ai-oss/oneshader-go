package layout_test

import (
	"testing"

	"recursiveai.org/go/oneshader"
	"recursiveai.org/go/oneshader/layout"
)

// The layout remembers whether half is 16 bits, at every level, so a reflection of it needs no second flag.
func TestLayoutRecordsEnable16BitTypes(t *testing.T) {
	st := layout.NewStruct("S", []layout.Field{{Name: "h", Type: layout.Vector(layout.Scalar(layout.Half), 3)}})
	arr := layout.Array(st, 2)
	for _, on := range []bool{false, true} {
		l, err := layout.Compute(arr, layout.RulesStorage, layout.Options{Enable16BitTypes: on})
		if err != nil {
			t.Fatal(err)
		}
		if l.Enable16BitTypes != on || l.Element.Enable16BitTypes != on || l.Element.Members[0].Layout.Enable16BitTypes != on {
			t.Errorf("Enable16BitTypes=%v is not recorded at every level", on)
		}
		r := oneshader.ReflectedTypeFromLayout(l)
		wantElem := uint32(12)
		if on {
			wantElem = 6
		}
		if got := r.Element.Members[0].Type.Size; got != wantElem {
			t.Errorf("Enable16BitTypes=%v: half3 reflects as %d bytes, want %d", on, got, wantElem)
		}
	}
}
