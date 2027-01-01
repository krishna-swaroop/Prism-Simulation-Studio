struct NearParams {
    target_count: u32,
    dispatch_x: u32,
    out_offset: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: NearParams;
@group(0) @binding(1) var<storage, read> seg_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> pair_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> segs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> pairs: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> own_buf: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<vec4<f32>>;

var<workgroup> sh_f0: array<vec4<f32>, 32>;
var<workgroup> sh_f1: array<vec4<f32>, 32>;
var<workgroup> sh_g0: array<vec4<f32>, 32>;
var<workgroup> sh_g1: array<vec4<f32>, 32>;

@compute @workgroup_size(32)
fn near_q4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let local_i = wid.y * params.dispatch_x + wid.x;
    if local_i >= params.target_count {
        return;
    }
    let lane = lid.x;
    let s0 = seg_ptr[local_i];
    let s1 = seg_ptr[local_i + 1u];
    var p_off = pair_ptr[local_i];
    var f0 = vec4<f32>(0.0);
    var g0 = vec4<f32>(0.0);
    for (var s = s0; s < s1; s = s + 1u) {
        let seg = segs[s];
        let len = seg.y - seg.x;
        for (var k = lane; k < len; k = k + 32u) {
            let mg = pairs[p_off + k];
            let base = (seg.x + k) * 2u;
            let sum0 = own_buf[base];
            let h0 = own_buf[base + 1u];
            f0 = fma(vec4<f32>(mg.x), sum0, fma(vec4<f32>(-mg.y), h0, f0));
            g0 = fma(vec4<f32>(mg.y), sum0, g0);
        }
        p_off = p_off + len;
    }
    sh_f0[lane] = f0;
    sh_g0[lane] = g0;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride = stride >> 1u) {
        if lane < stride {
            sh_f0[lane] = sh_f0[lane] + sh_f0[lane + stride];
            sh_g0[lane] = sh_g0[lane] + sh_g0[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let ob = (params.out_offset + local_i) * 2u;
        out_buf[ob] = sh_f0[0];
        out_buf[ob + 1u] = sh_g0[0];
    }
}

@compute @workgroup_size(32)
fn near_q8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let local_i = wid.y * params.dispatch_x + wid.x;
    if local_i >= params.target_count {
        return;
    }
    let lane = lid.x;
    let s0 = seg_ptr[local_i];
    let s1 = seg_ptr[local_i + 1u];
    var p_off = pair_ptr[local_i];
    var f0 = vec4<f32>(0.0);
    var f1 = vec4<f32>(0.0);
    var g0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0);
    for (var s = s0; s < s1; s = s + 1u) {
        let seg = segs[s];
        let len = seg.y - seg.x;
        for (var k = lane; k < len; k = k + 32u) {
            let mg = pairs[p_off + k];
            let base = (seg.x + k) * 4u;
            let sum0 = own_buf[base];
            let sum1 = own_buf[base + 1u];
            let h0 = own_buf[base + 2u];
            let h1 = own_buf[base + 3u];
            f0 = fma(vec4<f32>(mg.x), sum0, fma(vec4<f32>(-mg.y), h0, f0));
            f1 = fma(vec4<f32>(mg.x), sum1, fma(vec4<f32>(-mg.y), h1, f1));
            g0 = fma(vec4<f32>(mg.y), sum0, g0);
            g1 = fma(vec4<f32>(mg.y), sum1, g1);
        }
        p_off = p_off + len;
    }
    sh_f0[lane] = f0;
    sh_f1[lane] = f1;
    sh_g0[lane] = g0;
    sh_g1[lane] = g1;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride = stride >> 1u) {
        if lane < stride {
            sh_f0[lane] = sh_f0[lane] + sh_f0[lane + stride];
            sh_f1[lane] = sh_f1[lane] + sh_f1[lane + stride];
            sh_g0[lane] = sh_g0[lane] + sh_g0[lane + stride];
            sh_g1[lane] = sh_g1[lane] + sh_g1[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let ob = (params.out_offset + local_i) * 4u;
        out_buf[ob] = sh_f0[0];
        out_buf[ob + 1u] = sh_f1[0];
        out_buf[ob + 2u] = sh_g0[0];
        out_buf[ob + 3u] = sh_g1[0];
    }
}
