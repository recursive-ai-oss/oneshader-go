# oneshader: limits

## Limits

HLSL source is untrusted. `WithLimits` bounds include depth (default 64) and count (4096), macro expansion (5,000,000 steps, nesting 128), output tokens (2,000,000), parser nesting (256), kept errors (100) and lowered IR size (500,000 instructions); each limit has its own diagnostic and no input can recurse or grow without one. `CompileContext` ends a compile early. No library function panics on input. Scope: vertex, pixel and compute stages; geometry, tessellation, mesh and ray-tracing stages, GLSL and Direct3D 9 syntax are not supported.
