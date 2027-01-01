struct M2pParams {
    target_count: u32,
    dispatch_x_threads: u32,
    least_grid: u32,
    _pad: u32,
}

struct Pos {
    hi: vec4<f32>,
    lo: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: M2pParams;
@group(0) @binding(1) var<storage, read> target_pos: array<Pos>;
@group(0) @binding(2) var<storage, read> node_pos: array<Pos>;
@group(0) @binding(3) var<storage, read> grid_meta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> grid_pts: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> m2p_ptr: array<u32>;
@group(0) @binding(6) var<storage, read> m2p_list: array<u32>;
@group(0) @binding(7) var<storage, read> moments_buf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn m2p_q4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_x_threads + gid.x;
    if idx >= params.target_count {
        return;
    }
    let m0 = m2p_ptr[idx];
    let m1 = m2p_ptr[idx + 1u];
    if m0 == m1 {
        return;
    }
    let tp = target_pos[idx];
    let u = tp.hi.w;
    var f0 = vec4<f32>(0.0);
    var g0 = vec4<f32>(0.0);
    for (var k = m0; k < m1; k = k + 1u) {
        let item = m2p_list[k];
        let nd = item >> 2u;
        let gr = max(item & 3u, params.least_grid);
        let np = node_pos[nd];
        let d = (tp.hi.xyz - np.hi.xyz) + (tp.lo.xyz - np.lo.xyz);
        let gm = grid_meta[nd * 3u + gr];
        let p_off = gm.x;
        let n_pts = gm.y;
        let mo_off = gm.z;
        for (var j = 0u; j < n_pts; j = j + 1u) {
            let dv = d - grid_pts[p_off + j].xyz;
            let one = inverseSqrt(dot(dv, dv));
            let w = u * one;
            let g = -w * one * one * dv.z;
            let mv0 = moments_buf[mo_off + j];
            f0 = fma(vec4<f32>(w), mv0, f0);
            g0 = fma(vec4<f32>(g), mv0, g0);
        }
    }
    let ob = idx * 2u;
    out_buf[ob] = out_buf[ob] + f0;
    out_buf[ob + 1u] = out_buf[ob + 1u] + g0;
}

@compute @workgroup_size(64)
fn m2p_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_x_threads + gid.x;
    if idx >= params.target_count {
        return;
    }
    let m0 = m2p_ptr[idx];
    let m1 = m2p_ptr[idx + 1u];
    if m0 == m1 {
        return;
    }
    let tp = target_pos[idx];
    let u = tp.hi.w;
    var f0 = vec4<f32>(0.0);
    var f1 = vec4<f32>(0.0);
    var g0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0);
    for (var k = m0; k < m1; k = k + 1u) {
        let item = m2p_list[k];
        let nd = item >> 2u;
        let gr = max(item & 3u, params.least_grid);
        let np = node_pos[nd];
        let d = (tp.hi.xyz - np.hi.xyz) + (tp.lo.xyz - np.lo.xyz);
        let gm = grid_meta[nd * 3u + gr];
        let p_off = gm.x;
        let n_pts = gm.y;
        let mo_off = gm.z;
        for (var j = 0u; j < n_pts; j = j + 1u) {
            let dv = d - grid_pts[p_off + j].xyz;
            let one = inverseSqrt(dot(dv, dv));
            let w = u * one;
            let g = -w * one * one * dv.z;
            let mb = (mo_off + j) * 2u;
            let mv0 = moments_buf[mb];
            let mv1 = moments_buf[mb + 1u];
            f0 = fma(vec4<f32>(w), mv0, f0);
            f1 = fma(vec4<f32>(w), mv1, f1);
            g0 = fma(vec4<f32>(g), mv0, g0);
            g1 = fma(vec4<f32>(g), mv1, g1);
        }
    }
    let ob = idx * 4u;
    out_buf[ob] = out_buf[ob] + f0;
    out_buf[ob + 1u] = out_buf[ob + 1u] + f1;
    out_buf[ob + 2u] = out_buf[ob + 2u] + g0;
    out_buf[ob + 3u] = out_buf[ob + 3u] + g1;
}
