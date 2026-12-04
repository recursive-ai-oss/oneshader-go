// CC0-1.0: a shader written for the oneshader benchmarks. Six flags make 64 variants.

cbuffer Frame : register(b0)
{
    float4x4 ViewProjection;
    float4   Tint;
    float3   Light;
    float    Time;
};

Texture2D<float4> Albedo : register(t1);
#if NORMAL_MAP
Texture2D<float4> Normals : register(t2);
#endif
SamplerState Samp : register(s3);

struct VSIn  { float3 Position : POSITION; float2 Uv : TEXCOORD0; float3 N : NORMAL; };
struct VSOut { float4 Position : SV_Position; float2 Uv : TEXCOORD0; float3 N : TEXCOORD1; };

[shader("vertex")]
VSOut VSMain(VSIn i)
{
    VSOut o;
    float3 p = i.Position;
#if WAVE
    p.y += sin(Time + p.x) * 0.1;
#endif
    o.Position = mul(ViewProjection, float4(p, 1));
    o.Uv = i.Uv;
    o.N = i.N;
    return o;
}

[shader("pixel")]
float4 PSMain(VSOut i) : SV_Target
{
    float4 c = Albedo.Sample(Samp, i.Uv);
#if TINT
    c *= Tint;
#endif
#if NORMAL_MAP
    float3 n = normalize(Normals.Sample(Samp, i.Uv).xyz * 2 - 1);
#else
    float3 n = normalize(i.N);
#endif
#if LIT
    c.rgb *= saturate(dot(n, Light));
#endif
#if FOG
    c.rgb = lerp(c.rgb, float3(0.5, 0.5, 0.5), 0.25);
#endif
#if ALPHA_TEST
    clip(c.a - 0.5);
#endif
    return c;
}
