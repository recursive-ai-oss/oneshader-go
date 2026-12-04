@group(0) @binding(0) var<uniform> Frame: array<vec4<u32>, 4>;
var<private> out_VSMain_result_Position: vec4<f32>;
var<private> out_VSMain_result_Uv: vec2<f32>;
var<private> out_VSMain_result_Color: vec4<f32>;

struct VSMainOut {
  @builtin(position) o_VSMain_result_Position: vec4<f32>,
  @location(0) o_VSMain_result_Uv_0: vec2<f32>,
  @location(1) o_VSMain_result_Color_1: vec4<f32>,
}

@vertex
fn VSMain(@location(0) a_VSMain_i_Position_0: vec2<f32>, @location(1) a_VSMain_i_Uv_1: vec2<f32>, @location(2) a_VSMain_i_Color_2: vec4<f32>) -> VSMainOut {
  let v0 = a_VSMain_i_Position_0;
  let v1 = a_VSMain_i_Uv_1;
  let v2 = a_VSMain_i_Color_2;
  let v3 = mat4x4<f32>(vec4<f32>(bitcast<f32>(Frame[0][0]), bitcast<f32>(Frame[1][0]), bitcast<f32>(Frame[2][0]), bitcast<f32>(Frame[3][0])), vec4<f32>(bitcast<f32>(Frame[0][1]), bitcast<f32>(Frame[1][1]), bitcast<f32>(Frame[2][1]), bitcast<f32>(Frame[3][1])), vec4<f32>(bitcast<f32>(Frame[0][2]), bitcast<f32>(Frame[1][2]), bitcast<f32>(Frame[2][2]), bitcast<f32>(Frame[3][2])), vec4<f32>(bitcast<f32>(Frame[0][3]), bitcast<f32>(Frame[1][3]), bitcast<f32>(Frame[2][3]), bitcast<f32>(Frame[3][3])));
  let v4 = v0[0];
  let v5 = v0[1];
  let v6 = vec4<f32>(v4, v5, 0.0f, 1.0f);
  let v7 = v6 * v3;
  out_VSMain_result_Position = v7;
  out_VSMain_result_Uv = v1;
  out_VSMain_result_Color = v2;
  return VSMainOut(out_VSMain_result_Position, out_VSMain_result_Uv, out_VSMain_result_Color);
}
