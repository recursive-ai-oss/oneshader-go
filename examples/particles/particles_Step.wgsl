struct Particle {
  Position: vec3<f32>,
  Life: f32,
  Velocity: vec3<f32>,
  Flags: u32,
}

@group(0) @binding(0) var<uniform> Frame: array<vec4<u32>, 15>;
@group(0) @binding(2) var<uniform> Params: array<vec4<u32>, 1>;
@group(0) @binding(1) var<storage, read_write> Particles: array<u32>;

fn osh_ld0(o: u32) -> Particle {
  return Particle(vec3<f32>(bitcast<f32>(Particles[o >> 2u]), bitcast<f32>(Particles[(o + 4u) >> 2u]), bitcast<f32>(Particles[(o + 8u) >> 2u])), bitcast<f32>(Particles[(o + 12u) >> 2u]), vec3<f32>(bitcast<f32>(Particles[(o + 16u) >> 2u]), bitcast<f32>(Particles[(o + 20u) >> 2u]), bitcast<f32>(Particles[(o + 24u) >> 2u])), Particles[(o + 28u) >> 2u]);
}

fn osh_st1(o: u32, v: Particle) {
  let v31 = v.Position;
  Particles[o >> 2u] = bitcast<u32>(v31.x);
  Particles[(o + 4u) >> 2u] = bitcast<u32>(v31.y);
  Particles[(o + 8u) >> 2u] = bitcast<u32>(v31.z);
  Particles[(o + 12u) >> 2u] = bitcast<u32>(v.Life);
  let v32 = v.Velocity;
  Particles[(o + 16u) >> 2u] = bitcast<u32>(v32.x);
  Particles[(o + 20u) >> 2u] = bitcast<u32>(v32.y);
  Particles[(o + 24u) >> 2u] = bitcast<u32>(v32.z);
  Particles[(o + 28u) >> 2u] = v.Flags;
}

@compute @workgroup_size(64, 1, 1)
fn Step(@builtin(global_invocation_id) a_Step_id: vec3<u32>) {
  let v1 = a_Step_id;
  loop {
    let v2 = v1[0];
    let v3 = Params[0][1];
    let v4 = (v2 >= v3);
    if v4 {
      break;
    }
    let v5 = osh_ld0((v2 * 32u));
    let v6 = v5.Position;
    let v7 = v5.Life;
    let v8 = v5.Velocity;
    let v9 = v5.Flags;
    let v10 = bitcast<f32>(Params[0][0]);
    let v11 = vec3<f32>(v10);
    let v12 = v8 * v11;
    let v13 = bitcast<vec3<f32>>(Frame[7].xyz);
    let v14 = bitcast<f32>(Frame[12][0]);
    let v15 = vec3<f32>(v14);
    let v16 = v13 * v15;
    let v17 = bitcast<f32>(Frame[7][3]);
    let v18 = vec3<f32>(v17);
    let v19 = v16 * v18;
    let v20 = v12 + v19;
    let v21 = v6 + v20;
    let v22 = bitcast<vec4<f32>>(Frame[9].xyzw);
    let v23 = v22[0];
    let v24 = v10 * v23;
    let v25 = bitcast<f32>(Frame[4][0]);
    let v26 = v24 * v25;
    let v27 = bitcast<f32>(Frame[0][0]);
    let v28 = v26 * v27;
    let v29 = v7 - v28;
    let v30 = Particle(v21, v29, v8, v9);
    osh_st1((v2 * 32u), v30);
    break;
  }
  return;
}
