struct M2lParams {
    active_count: u32,
    dispatch_x: u32,
    least_grid: u32,
    _pad: u32,
}

struct Pos {
    hi: vec4<f32>,
    lo: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: M2lParams;
@group(0) @binding(1) var<storage, read> active_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> node_pos: array<Pos>;
@group(0) @binding(3) var<storage, read> grid_meta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> grid_pts: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> m2l_ptr: array<u32>;
@group(0) @binding(6) var<storage, read> m2l_list: array<u32>;
@group(0) @binding(7) var<storage, read> moments_buf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> locals_buf: array<vec4<f32>>;

@compute @workgroup_size(64)
fn m2l_q4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = wid.y * params.dispatch_x + wid.x;
    if tid >= params.active_count {
        return;
    }
    let lane = lid.x;
    let tn = active_nodes[tid];
    let tp = node_pos[tn];
    let l0 = m2l_ptr[tn];
    let l1 = m2l_ptr[tn + 1u];
    for (var gr = params.least_grid; gr < 3u; gr = gr + 1u) {
        let tmeta = grid_meta[tn * 3u + gr];
        if lane < tmeta.y {
            let tpt = grid_pts[tmeta.x + lane].xyz;
            var acc0 = vec4<f32>(0.0);
            for (var k = l0; k < l1; k = k + 1u) {
                let item = m2l_list[k];
                let sg = max(item & 3u, params.least_grid);
                if sg != gr {
                    continue;
                }
                let sn = item >> 2u;
                let sp = node_pos[sn];
                let d = (tp.hi.xyz - sp.hi.xyz) + (tp.lo.xyz - sp.lo.xyz) + tpt;
                let smeta = grid_meta[sn * 3u + gr];
                let sp_off = smeta.x;
                let sn_pts = smeta.y;
                let smo_off = smeta.z;
                for (var j = 0u; j < sn_pts; j = j + 1u) {
                    let dv = d - grid_pts[sp_off + j].xyz;
                    let one = inverseSqrt(dot(dv, dv));
                    acc0 = fma(vec4<f32>(one), moments_buf[smo_off + j], acc0);
                }
            }
            locals_buf[tmeta.z + lane] = acc0;
        }
    }
}

@compute @workgroup_size(64)
fn m2l_q8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = wid.y * params.dispatch_x + wid.x;
    if tid >= params.active_count {
        return;
    }
    let lane = lid.x;
    let tn = active_nodes[tid];
    let tp = node_pos[tn];
    let l0 = m2l_ptr[tn];
    let l1 = m2l_ptr[tn + 1u];
    for (var gr = params.least_grid; gr < 3u; gr = gr + 1u) {
        let tmeta = grid_meta[tn * 3u + gr];
        if lane < tmeta.y {
            let tpt = grid_pts[tmeta.x + lane].xyz;
            var acc0 = vec4<f32>(0.0);
            var acc1 = vec4<f32>(0.0);
            for (var k = l0; k < l1; k = k + 1u) {
                let item = m2l_list[k];
                let sg = max(item & 3u, params.least_grid);
                if sg != gr {
                    continue;
                }
                let sn = item >> 2u;
                let sp = node_pos[sn];
                let d = (tp.hi.xyz - sp.hi.xyz) + (tp.lo.xyz - sp.lo.xyz) + tpt;
                let smeta = grid_meta[sn * 3u + gr];
                let sp_off = smeta.x;
                let sn_pts = smeta.y;
                let smo_off = smeta.z;
                for (var j = 0u; j < sn_pts; j = j + 1u) {
                    let dv = d - grid_pts[sp_off + j].xyz;
                    let one = inverseSqrt(dot(dv, dv));
                    let mb = (smo_off + j) * 2u;
                    acc0 = fma(vec4<f32>(one), moments_buf[mb], acc0);
                    acc1 = fma(vec4<f32>(one), moments_buf[mb + 1u], acc1);
                }
            }
            let lb = (tmeta.z + lane) * 2u;
            locals_buf[lb] = acc0;
            locals_buf[lb + 1u] = acc1;
        }
    }
}
