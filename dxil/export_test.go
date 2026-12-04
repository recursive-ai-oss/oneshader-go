package dxil

// SetInverseCofactorMax lowers the size above which the inverse is computed by elimination and returns the old value.
func SetInverseCofactorMax(n int) int {
	old := inverseCofactorMax
	inverseCofactorMax = n
	return old
}
