// CC0-1.0: a shader written for the oneshader examples.

cbuffer Frame : register(b0)
{
    float4x4 ViewProjection;
    float3x3 Normal;
    float3   Eye;
    float    Time;
    float4   Palette[4];
    float    Weights[3];
};

struct Particle
{
    float3 Position;
    float  Life;
    float3 Velocity;
    uint   Flags;
};

struct Push
{
    float Dt;
    uint  Count;
};

[[vk::push_constant]] ConstantBuffer<Push> Params;
RWStructuredBuffer<Particle> Particles : register(u1);

[shader("compute")]
[numthreads(64, 1, 1)]
void Step(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= Params.Count)
        return;
    Particle p = Particles[id.x];
    p.Position += p.Velocity * Params.Dt + Eye * Weights[0] * Time;
    p.Life -= Params.Dt * Palette[1].x * Normal[0][0] * ViewProjection[0][0];
    Particles[id.x] = p;
}
