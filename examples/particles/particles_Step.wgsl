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
  let v30 = v.Position;
  Particles[o >> 2u] = bitcast<u32>(v30.x);
  Particles[(o + 4u) >> 2u] = bitcast<u32>(v30.y);
  Particles[(o + 8u) >> 2u] = bitcast<u32>(v30.z);
  Particles[(o + 12u) >> 2u] = bitcast<u32>(v.Life);
  let v31 = v.Velocity;
  Particles[(o + 16u) >> 2u] = bitcast<u32>(v31.x);
  Particles[(o + 20u) >> 2u] = bitcast<u32>(v31.y);
  Particles[(o + 24u) >> 2u] = bitcast<u32>(v31.z);
  Particles[(o + 28u) >> 2u] = v.Flags;
}

@compute @workgroup_size(64, 1, 1)
fn Step(@builtin(global_invocation_id) a_Step_id: vec3<u32>) {
  let v0 = a_Step_id;
  loop {
    let v1 = v0[0];
    let v2 = Params[0][1];
    let v3 = (v1 >= v2);
    if v3 {
      break;
    }
    let v4 = osh_ld0((v1 * 32u));
    let v5 = v4.Position;
    let v6 = v4.Life;
    let v7 = v4.Velocity;
    let v8 = v4.Flags;
    let v9 = bitcast<f32>(Params[0][0]);
    let v10 = vec3<f32>(v9);
    let v11 = v7 * v10;
    let v12 = bitcast<vec3<f32>>(Frame[7].xyz);
    let v13 = bitcast<f32>(Frame[12][0]);
    let v14 = vec3<f32>(v13);
    let v15 = v12 * v14;
    let v16 = bitcast<f32>(Frame[7][3]);
    let v17 = vec3<f32>(v16);
    let v18 = v15 * v17;
    let v19 = v11 + v18;
    let v20 = v5 + v19;
    let v21 = bitcast<vec4<f32>>(Frame[9].xyzw);
    let v22 = v21[0];
    let v23 = v9 * v22;
    let v24 = bitcast<f32>(Frame[4][0]);
    let v25 = v23 * v24;
    let v26 = bitcast<f32>(Frame[0][0]);
    let v27 = v25 * v26;
    let v28 = v6 - v27;
    let v29 = Particle(v20, v28, v7, v8);
    osh_st1((v1 * 32u), v29);
    break;
  }
  return;
}
