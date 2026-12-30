//! The via model: each via section (a post between two
//! layers) is a metal rod, its wall impedance in series with its own
//! partial inductance over the section, and vias close enough to couple
//! are groups whose sections share one partial-inductance matrix,
//! `Z = jωL + diag(wall)`, stamped as `Z⁻¹` on the sections'
//! node pairs.
//!
//! The partial inductances are the parallel-filament ones (Grover,
//! Ruehli): sections spanning `[a₀, a₁]` and `[b₀, b₁]` in depth at
//! distance `d` couple by `μ₀/4π [φ(b₁−a₀) − φ(b₀−a₀) − φ(b₁−a₁) + φ(b₀−a₁)]`,
//! `φ(x) = x asinh(x/d) − √(x²+d²)`, with `d = max(xy distance, r_a, r_b)`
//! (`r` for a section with itself, giving the rod's self term
//! `F(l, r) = μ₀/2π [l ln((√(l²+r²)+l)/r) + r − √(l²+r²)]`).
//!
//! Grouping: two vias whose
//! layer spans overlap couple by `k = F(h_overlap, d) / min(F(h_i, r_i),
//! F(h_j, r_j))`, `h` from the spans' centre-to-centre depths; an edge when
//! `k` exceeds 0.2; groups of at most 4, cut by a graph partitioner
//! (components, then Kernighan–Lin bisection).

use crate::solve::Post;

mod partition;

/// `μ₀ / 2π`.
const MU0_2PI: f64 = 2e-7;
/// The coupling threshold and the largest group.
pub const THRESHOLD: f64 = 0.2;
pub const MAX_GROUP: usize = 4;

/// A rod's partial self inductance over length `l` at radius `d` (H).
#[must_use]
pub fn rod(l: f64, d: f64) -> f64 {
    if l <= 0.0 || d <= 0.0 {
        return 0.0;
    }
    let s = (l * l + d * d).sqrt();
    MU0_2PI * (l * ((s + l) / d).ln() + d - s)
}

/// The partial mutual inductance of parallel filaments spanning depths `a`
/// and `b` at distance `d` (H).
#[must_use]
pub fn mutual(a: [f64; 2], b: [f64; 2], d: f64) -> f64 {
    let phi = |x: f64| x * (x / d).asinh() - (x * x + d * d).sqrt();
    0.5 * MU0_2PI * (phi(b[1] - a[0]) - phi(b[0] - a[0]) - phi(b[1] - a[1]) + phi(b[0] - a[1]))
}

/// A section's depth span, top first (m).
fn span(p: &Post) -> [f64; 2] {
    [p.span[0].min(p.span[1]), p.span[0].max(p.span[1])]
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// One via: its sections (post indices), centre, radius and depth span.
struct Via {
    posts: Vec<usize>,
    centre: [f64; 2],
    r: f64,
    span: [f64; 2],
}

fn find_existing_via(
    out: &[Via],
    grid: &std::collections::HashMap<(i64, i64), Vec<usize>>,
    (gx, gy): (i64, i64),
    centre: [f64; 2],
) -> Option<usize> {
    let mut hit: Option<usize> = None;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for &idx in grid.get(&(gx + dx, gy + dy)).into_iter().flatten() {
                if dist(out[idx].centre, centre) < 1e-9 {
                    hit = Some(hit.map_or(idx, |best| best.min(idx)));
                }
            }
        }
    }
    hit
}

/// The vias of `posts[first..]`: sections sharing a centre (within 1 nm).
fn vias(posts: &[Post], first: usize) -> Vec<Via> {
    let mut out: Vec<Via> = Vec::new();
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = Default::default();
    let cell = |c: [f64; 2]| ((c[0] * 1e9).floor() as i64, (c[1] * 1e9).floor() as i64);
    for (k, p) in posts.iter().enumerate().skip(first) {
        let s = span(p);
        let key = cell(p.centre);
        if let Some(idx) = find_existing_via(&out, &grid, key, p.centre) {
            let v = &mut out[idx];
            v.posts.push(k);
            v.r = v.r.max(p.r);
            v.span = [v.span[0].min(s[0]), v.span[1].max(s[1])];
        } else {
            let idx = out.len();
            out.push(Via {
                posts: vec![k],
                centre: p.centre,
                r: p.r,
                span: s,
            });
            grid.entry(key).or_default().push(idx);
        }
    }
    out
}

/// Upper bound on xy distance at which a via of length `h` and self
/// inductance `own` can have coupling `> THRESHOLD`.
fn cutoff_radius(h: f64, own: f64, r: f64) -> f64 {
    if h <= 0.0 || own <= 0.0 {
        return 0.0;
    }
    let target = THRESHOLD * own;
    let mut hi = r.max(h).max(1e-6);
    while rod(h, hi) > target && hi < 1e3 {
        hi *= 2.0;
    }
    let mut lo = 0.0;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if rod(h, mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi * 1.001
}

/// The coupled groups of the barrels `posts[first..]`, each a list of post
/// indices (every barrel in exactly one; singletons included).
#[must_use]
pub fn groups(posts: &[Post], first: usize) -> Vec<Vec<usize>> {
    let vs = vias(posts, first);
    let own: Vec<f64> = vs
        .iter()
        .map(|v| rod(v.span[1] - v.span[0], v.r))
        .collect();
    let rad: Vec<f64> = vs
        .iter()
        .zip(&own)
        .map(|(v, &o)| cutoff_radius(v.span[1] - v.span[0], o, v.r))
        .collect();
    let r_max = rad.iter().copied().fold(0.0f64, f64::max);
    let mut order: Vec<usize> = (0..vs.len()).collect();
    order.sort_by(|&a, &b| vs[a].centre[0].total_cmp(&vs[b].centre[0]));
    let mut list: Vec<(usize, usize, f64)> = Vec::new();
    for a_pos in 0..order.len() {
        let i = order[a_pos];
        let (vi, oi, ri) = (&vs[i], own[i], rad[i]);
        if oi <= 0.0 {
            continue;
        }
        for &j in &order[a_pos + 1..] {
            let vj = &vs[j];
            if vj.centre[0] - vi.centre[0] > r_max {
                break;
            }
            let r_lim = ri.max(rad[j]);
            if (vj.centre[1] - vi.centre[1]).abs() > r_lim || vj.centre[0] - vi.centre[0] > r_lim {
                continue;
            }
            let (top, bottom) = (vi.span[0].max(vj.span[0]), vi.span[1].min(vj.span[1]));
            if top >= bottom {
                continue;
            }
            let o = oi.min(own[j]);
            if o <= 0.0 {
                continue;
            }
            let d = dist(vi.centre, vj.centre).max(vi.r).max(vj.r);
            let k = rod(bottom - top, d) / o;
            if k > THRESHOLD {
                list.push((i.min(j), i.max(j), k));
            }
        }
    }
    list.sort_unstable_by_key(|&(i, j, _)| (i, j));
    // components, then Kernighan–Lin bisection down to the cap
    partition::partition(vs.len(), &list, MAX_GROUP)
        .into_iter()
        .map(|g| {
            g.iter()
                .flat_map(|&i| vs[i].posts.iter().copied())
                .collect()
        })
        .collect()
}

/// Depths closer than this are one boundary (m).
const DEPTH_TOL: f64 = 1e-9;

/// The interior depths where a group's coupled
/// multiport into blocks: the group's boundaries are every member's
/// section ends, and a boundary cuts where any member is plane-connected
/// there or where the vias spanning the sections on its two sides differ.
/// `None` where a section's plane connections are not known.
fn cuts(posts: &[Post], group: &[usize]) -> Option<Vec<f64>> {
    let (mut z, mut planes) = (Vec::new(), Vec::new());
    for &k in group {
        let (s, flags) = (span(&posts[k]), posts[k].planes?);
        z.extend(s);
        planes.extend(s.iter().zip(flags).filter(|(_, f)| *f).map(|(d, _)| *d));
    }
    z.sort_by(f64::total_cmp);
    z.dedup_by(|a, b| (*a - *b).abs() < DEPTH_TOL);
    // the vias (by centre) whose sections span depth `d`
    let members = |d: f64| {
        let mut m: Vec<[i64; 2]> = group
            .iter()
            .map(|&k| &posts[k])
            .filter(|p| span(p)[0] < d && d < span(p)[1])
            .map(|p| p.centre.map(|x| (x * 1e9).round() as i64))
            .collect();
        m.sort_unstable();
        m.dedup();
        m
    };
    let intervals: Vec<Vec<[i64; 2]>> = z
        .windows(2)
        .map(|w| members(0.5 * (w[0] + w[1])))
        .collect();
    Some(
        (1..z.len().saturating_sub(1))
            .filter(|&k| {
                planes.iter().any(|p| (p - z[k]).abs() < DEPTH_TOL)
                    || intervals[k - 1] != intervals[k]
            })
            .map(|k| z[k])
            .collect(),
    )
}

/// A piece of a via span between consecutive cuts and its block index.
type CutPiece = ([f64; 2], usize);

/// Pieces of `s` split at `cuts`, each paired with its block index.
fn cut_pieces(s: [f64; 2], cuts: &[f64]) -> Vec<CutPiece> {
    let mut ends = vec![s[0]];
    ends.extend(
        cuts.iter()
            .copied()
            .filter(|&c| s[0] + DEPTH_TOL < c && c < s[1] - DEPTH_TOL),
    );
    ends.push(s[1]);
    ends.windows(2)
        .map(|w| {
            (
                [w[0], w[1]],
                cuts.iter().filter(|&&c| c <= w[0] + DEPTH_TOL).count(),
            )
        })
        .collect()
}

/// The mutual inductance of pre-cut pieces `pa` and `pb` at distance `d` (H).
fn blocked_pieces(pa: &[CutPiece], pb: &[CutPiece], d: f64) -> f64 {
    pa.iter()
        .flat_map(|x| pb.iter().map(move |y| (x, y)))
        .filter(|(x, y)| x.1 == y.1)
        .map(|(x, y)| mutual(x.0, y.0, d))
        .sum()
}

/// The mutual inductance of spans `a` and `b` at distance `d` over the
/// pieces of them that share a block between `cuts` (H).
#[cfg(test)]
fn blocked(a: [f64; 2], b: [f64; 2], d: f64, cuts: &[f64]) -> f64 {
    blocked_pieces(&cut_pieces(a, cuts), &cut_pieces(b, cuts), d)
}

/// The partial inductance matrix of a group's sections (H): the pairs
/// (pieces) in one block of the coupled multiport (`cuts`), else only
/// sections over one span.
#[must_use]
pub fn inductance(posts: &[Post], group: &[usize]) -> Vec<Vec<f64>> {
    let cut = cuts(posts, group);
    let spans: Vec<[f64; 2]> = group.iter().map(|&k| span(&posts[k])).collect();
    let pieces: Option<Vec<Vec<CutPiece>>> = cut
        .as_deref()
        .map(|c| spans.iter().map(|&s| cut_pieces(s, c)).collect());
    group
        .iter()
        .enumerate()
        .map(|(ia, &a)| {
            let pa = &posts[a];
            let sa = spans[ia];
            group
                .iter()
                .enumerate()
                .map(|(ib, &b)| {
                    let pb = &posts[b];
                    let sb = spans[ib];
                    let same = dist(pa.centre, pb.centre) < 1e-9;
                    let d = if same {
                        pa.r.max(pb.r)
                    } else {
                        dist(pa.centre, pb.centre).max(pa.r).max(pb.r)
                    };
                    match &pieces {
                        Some(ps) => blocked_pieces(&ps[ia], &ps[ib], d),
                        None if sa == sb || a == b => mutual(sa, sb, d),
                        None => 0.0,
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_with_itself_is_the_rod() {
        let (l, r) = (1.2e-3, 0.15e-3);
        let m = mutual([0.0, l], [0.0, l], r);
        assert!((m / rod(l, r) - 1.0).abs() < 1e-9, "{m} {}", rod(l, r));
        // about 455 pH for a 1.2 mm section of a 0.3 mm drill
        assert!((rod(l, r) / 455e-12 - 1.0).abs() < 0.01, "{}", rod(l, r));
    }

    #[test]
    fn mutuals_fall_with_distance_and_add_along_the_barrel() {
        let (a, b) = ([0.0, 1e-3], [1e-3, 2e-3]);
        let d = 1e-3;
        assert!(mutual(a, a, 2.0 * d) < mutual(a, a, d));
        // the two halves of a rod: self + self + 2 mutual = the whole rod
        let r = 0.1e-3;
        let whole = mutual([0.0, 2e-3], [0.0, 2e-3], r);
        let parts = mutual(a, a, r) + mutual(b, b, r) + 2.0 * mutual(a, b, r);
        assert!((whole / parts - 1.0).abs() < 1e-9, "{whole} {parts}");
    }

    /// A via at `x` (mm) connected at `layers` (depth = layer, mm), plane
    /// connected at `planes`, as its sections.
    fn via(x: f64, layers: &[u32], planes: &[u32]) -> Vec<Post> {
        layers
            .windows(2)
            .map(|w| Post {
                centre: [x * 1e-3, 0.0],
                r: 0.1e-3,
                layers: [w[0] as usize, w[1] as usize],
                wall: None,
                span: [f64::from(w[0]) * 1e-3, f64::from(w[1]) * 1e-3],
                planes: Some([planes.contains(&w[0]), planes.contains(&w[1])]),
            })
            .collect()
    }

    fn mm(v: &[f64]) -> Vec<u32> {
        v.iter().map(|d| (d * 1e3).round() as u32).collect()
    }

    const ODD: [u32; 10] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19];

    #[test]
    fn a_lone_via_is_cut_at_its_planes() -> Result<(), String> {
        let posts = via(0.0, &ODD, &[3, 7, 9, 13, 17]);
        let all: Vec<usize> = (0..posts.len()).collect();
        let c = cuts(&posts, &all).ok_or("no cuts")?;
        assert_eq!(mm(&c), [3, 7, 9, 13, 17]);
        Ok(())
    }

    #[test]
    fn a_group_is_cut_at_the_union_of_its_planes() -> Result<(), String> {
        let mut posts = via(0.0, &ODD, &[15]);
        posts.extend(via(1.0, &ODD, &[3, 7, 9, 13, 17]));
        let all: Vec<usize> = (0..posts.len()).collect();
        let c = cuts(&posts, &all).ok_or("no cuts")?;
        assert_eq!(mm(&c), [3, 7, 9, 13, 15, 17]);
        Ok(())
    }

    #[test]
    fn a_group_is_cut_where_its_members_change() -> Result<(), String> {
        // the second via ends at 5: its members change there
        let mut posts = via(0.0, &[1, 3, 5, 7], &[]);
        posts.extend(via(1.0, &[1, 5], &[]));
        let all: Vec<usize> = (0..posts.len()).collect();
        let c = cuts(&posts, &all).ok_or("no cuts")?;
        assert_eq!(mm(&c), [5]);
        Ok(())
    }

    #[test]
    fn pieces_in_one_block_add_to_the_whole_mutual() {
        let (a, b, d) = ([1e-3, 7e-3], [1e-3, 3e-3], 1e-3);
        assert!((blocked(a, b, d, &[]) / mutual(a, b, d) - 1.0).abs() < 1e-12);
        // cut at 3: only the piece over [1, 3] couples to b
        let cut = blocked(a, b, d, &[3e-3]);
        assert!((cut / mutual(b, b, d) - 1.0).abs() < 1e-12, "{cut}");
    }
}
