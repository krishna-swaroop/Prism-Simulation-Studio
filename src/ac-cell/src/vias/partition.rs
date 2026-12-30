//! The coupled-via partition: a work list of via sets, starting with every via in index order. A set
//! that falls apart into connected components (edges inside the set) is
//! replaced by its components, ordered by their first member; a single
//! component larger than the cap is bisected by Kernighan–Lin into halves
//! of ⌊m/2⌋ and ⌈m/2⌉; any other set is a final group. Members keep their
//! order in the set throughout.

/// The KL stop test's relative floor on the best prefix gain.
const GAIN_FLOOR: f64 = 1e-10;
/// A guard on the KL passes (each pass that does not stop strictly gains,
/// so it is never reached in practice).
const MAX_PASSES: usize = 1000;

/// The groups of `n` vias joined by `edges` (`i`, `j`, coupling `k`), each
/// at most `cap` vias unless `cap < 2` (then every via alone).
pub(super) fn partition(n: usize, edges: &[(usize, usize, f64)], cap: usize) -> Vec<Vec<usize>> {
    if cap < 2 {
        return (0..n).map(|i| vec![i]).collect();
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &(i, j, k) in edges {
        if i < n && j < n && i != j {
            adj[i].push((j, k));
            adj[j].push((i, k));
        }
    }
    let mut work: std::collections::VecDeque<Vec<usize>> =
        std::collections::VecDeque::from([(0..n).collect()]);
    let mut local = vec![usize::MAX; n];
    let mut out = Vec::new();
    while let Some(set) = work.pop_front() {
        let comps = components(&set, &adj, &mut local);
        if comps.len() >= 2 {
            work.extend(comps);
        } else if set.len() > cap {
            let (a, b) = bisect(&set, &adj, &mut local);
            work.push_back(a);
            work.push_back(b);
        } else {
            out.push(set);
        }
    }
    out
}

/// Populates `local[v]` with `v`'s index in `set`.
fn fill_local(set: &[usize], local: &mut [usize]) {
    for (l, &v) in set.iter().enumerate() {
        local[v] = l;
    }
}

/// Clears `local[v]` back to `usize::MAX` for all `v in set`.
fn clear_local(set: &[usize], local: &mut [usize]) {
    for &v in set {
        local[v] = usize::MAX;
    }
}

/// The connected components of `set` (edges with both ends in it), each in
/// set order, ordered by their first member's position.
fn components(set: &[usize], adj: &[Vec<(usize, f64)>], local: &mut [usize]) -> Vec<Vec<usize>> {
    fill_local(set, local);
    let mut label = vec![usize::MAX; set.len()];
    let mut count = 0;
    for root in 0..set.len() {
        if label[root] != usize::MAX {
            continue;
        }
        let mut stack = vec![root];
        label[root] = count;
        while let Some(u) = stack.pop() {
            for &(w, _) in &adj[set[u]] {
                let lw = local[w];
                if lw != usize::MAX && label[lw] == usize::MAX {
                    label[lw] = count;
                    stack.push(lw);
                }
            }
        }
        count += 1;
    }
    clear_local(set, local);
    let mut out = vec![Vec::new(); count];
    for (l, &v) in set.iter().enumerate() {
        out[label[l]].push(v);
    }
    out
}

/// Flat symmetric weight matrix (`m * m`) and sparse local adjacency of `set`.
struct LocalGraph {
    m: usize,
    w: Vec<f64>,
    adj: Vec<Vec<(usize, f64)>>,
    w_max: f64,
}

fn local_graph(set: &[usize], adj: &[Vec<(usize, f64)>], local: &mut [usize]) -> LocalGraph {
    fill_local(set, local);
    let m = set.len();
    let mut w = vec![0.0; m * m];
    let mut ladj = vec![Vec::new(); m];
    let mut w_max = 0.0f64;
    for (l, &v) in set.iter().enumerate() {
        for &(u, k) in &adj[v] {
            let lu = local[u];
            if lu != usize::MAX {
                w[l * m + lu] += k;
            }
        }
        for j in 0..m {
            let val = w[l * m + j];
            if val != 0.0 {
                ladj[l].push((j, val));
                w_max = w_max.max(val);
            }
        }
    }
    clear_local(set, local);
    LocalGraph {
        m,
        w,
        adj: ladj,
        w_max,
    }
}

/// Kernighan–Lin bisection of `set`: the first ⌊m/2⌋ start in
/// half A, passes of best-gain pair swaps, applied up to the best prefix
/// while that gain clears the stop test. Halves in set order.
fn bisect(
    set: &[usize],
    adj: &[Vec<(usize, f64)>],
    local: &mut [usize],
) -> (Vec<usize>, Vec<usize>) {
    let g = local_graph(set, adj, local);
    let m = g.m;
    let mut s: Vec<f64> = (0..m).map(|i| if i < m / 2 { -1.0 } else { 1.0 }).collect();
    let mut stamp = vec![0u32; m];
    let mut epoch = 0u32;
    for _ in 0..MAX_PASSES {
        let (pairs, rest) = pass(&g, &s, &mut stamp, &mut epoch);
        let mut best = (f64::NEG_INFINITY, 0usize);
        let mut acc = 0.0;
        for (i, p) in pairs.iter().enumerate() {
            acc += p.2;
            if acc > best.0 {
                best = (acc, i);
            }
        }
        if pairs.is_empty() || best.0 <= GAIN_FLOOR * g.w_max + 2.0 * (acc + rest).abs() {
            break;
        }
        for &(a, b, _) in &pairs[..=best.1] {
            s.swap(a, b);
        }
    }
    let half = |neg: bool| {
        (0..m)
            .filter(|&i| (s[i] < 0.0) == neg)
            .map(|i| set[i])
            .collect()
    };
    (half(true), half(false))
}

/// One KL pass: the pairs `(a, b, gain)` in the order taken, and the sum
/// of `D` over the entries left unpaired.
fn pass(
    g: &LocalGraph,
    s: &[f64],
    stamp: &mut [u32],
    epoch: &mut u32,
) -> (Vec<(usize, usize, f64)>, f64) {
    let m = g.m;
    // D_i = external − internal weight
    let mut d: Vec<f64> = (0..m)
        .map(|i| -s[i] * g.adj[i].iter().map(|&(j, wij)| s[j] * wij).sum::<f64>())
        .collect();
    let mut a: Vec<usize> = (0..m).filter(|&i| s[i] < 0.0).collect();
    let mut b: Vec<usize> = (0..m).filter(|&i| s[i] >= 0.0).collect();
    let mut pairs = Vec::new();
    while !a.is_empty() && !b.is_empty() {
        a.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
        b.sort_by(|&x, &y| d[x].total_cmp(&d[y]));
        let Some((ia, ib, gain)) = best_pair(g, &d, &a, &b) else {
            break;
        };
        let (pa, pb) = (a.remove(ia), b.remove(ib));
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 {
            stamp.fill(0);
            *epoch = 1;
        }
        for &(x, _) in g.adj[pa].iter().chain(&g.adj[pb]) {
            if stamp[x] != *epoch {
                stamp[x] = *epoch;
                d[x] += 2.0 * s[pa] * s[x] * g.w[x * m + pa]
                    + 2.0 * s[pb] * s[x] * g.w[x * m + pb];
            }
        }
        pairs.push((pa, pb, gain));
    }
    let rest = a.iter().chain(&b).map(|&i| d[i]).sum();
    (pairs, rest)
}

/// The pair of largest gain `D_a + D_b − 2 w_ab` (first on ties), scanning
/// both lists (sorted ascending) from their highest `D` down, pruned where
/// `D_a + D_b` cannot beat the best.
fn best_pair(g: &LocalGraph, d: &[f64], a: &[usize], b: &[usize]) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    let mut top = f64::MIN;
    let b_hi = d[*b.last()?];
    for ia in (0..a.len()).rev() {
        let x = a[ia];
        if d[x] + b_hi <= top {
            break;
        }
        for ib in (0..b.len()).rev() {
            let y = b[ib];
            if d[x] + d[y] <= top {
                break;
            }
            let gain = d[x] + d[y] - 2.0 * g.w[x * g.m + y];
            if gain > top {
                top = gain;
                best = Some((ia, ib, gain));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_split_before_any_bisection() {
        let g = partition(5, &[(0, 2, 0.5), (1, 3, 0.5)], 4);
        assert_eq!(g, vec![vec![0, 2], vec![1, 3], vec![4]]);
    }

    #[test]
    fn a_chain_of_six_is_cut_at_its_weakest_link() {
        // two strong triangles joined by one weak edge
        let e = [
            (0, 3, 0.9),
            (3, 5, 0.9),
            (0, 5, 0.9),
            (1, 2, 0.9),
            (2, 4, 0.9),
            (1, 4, 0.9),
            (5, 1, 0.21),
        ];
        let mut g = partition(6, &e, 4);
        g.iter_mut().for_each(|x| x.sort_unstable());
        g.sort();
        assert_eq!(g, vec![vec![0, 3, 5], vec![1, 2, 4]]);
    }
}
