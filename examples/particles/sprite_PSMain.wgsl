diagnostic(off, derivative_uniformity);

@group(0) @binding(1) var Atlas: texture_2d<f32>;
@group(0) @binding(2) var AtlasSampler: sampler;
var<private> out_PSMain_result: vec4<f32>;

struct PSMainOut {
  @location(0) o_PSMain_result_0: vec4<f32>,
}

@fragment
fn PSMain(@builtin(position) a_PSMain_i_Position: vec4<f32>, @location(0) a_PSMain_i_Uv_0: vec2<f32>, @location(1) a_PSMain_i_Color_1: vec4<f32>) -> PSMainOut {
  let v1 = a_PSMain_i_Position;
  let v2 = a_PSMain_i_Uv_0;
  let v3 = a_PSMain_i_Color_1;
  let v4 = textureSample(Atlas, AtlasSampler, v2);
  let v5 = v4 * v3;
  out_PSMain_result = v5;
  return PSMainOut(out_PSMain_result);
}
