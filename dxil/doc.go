// Package dxil writes DXIL containers for Direct3D 12 from the intermediate representation: one container per
// entry point, shader model 6.0 to 6.8, with the resource bindings of each in its Entry. Constructs the
// shader model cannot express are refused with an Error whose Code is one of the Code constants, never
// emitted as wrong code.
//
// Most programs reach this package through oneshader.Compile with oneshader.TargetDXIL. Emit takes the
// Options of a whole module (EntryPoint empty means every entry point), a ShaderModel of 0 for the lowest
// model that has every feature the shader uses, and DropNames to leave module-level names out.
//
// Emit reads the module and changes nothing in it, so one verified module may be emitted by several
// goroutines at once (also by different back ends), as long as nobody modifies it meanwhile. The output
// depends only on the module and the Options.
package dxil
