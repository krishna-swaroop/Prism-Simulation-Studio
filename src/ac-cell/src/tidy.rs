//! Copper outlines made fit for use: [`clean`] takes the rounding litter
//! out of a boolean's result, [`simplify`] gives the half-cell solve an
//! outline with no more corners than its accuracy needs.

use board_model::poly::{Polygon, Pt, Rect, Ring};

/// Steps, spikes and slits narrower than this (nm) are rounding litter:
/// coordinates are whole nanometres, and each boolean moves a crossing by
/// up to one.
const LITTER_NM: f64 = 4.0;
/// A corner this close to the line past it (nm) is no corner. Less than
/// the two nanometres by which a point of an arc's chords stands off the
/// line past it (`copper::ring`), so arcs keep their points and two layers'
/// equal arcs stay equal.
const STRAIGHT_NM: f64 = 1.0;

/// `p` in whole nanometres without repeats, straight-through points and
/// litter; `None` when nothing of its outer ring is left. Holes with
/// nothing left go.
#[must_use]
pub fn clean(mut p: Polygon) -> Option<Polygon> {
    if p.is_empty() {
        return None;
    }
    clean_ring(&mut p[0]);
    if p[0].is_empty() {
        return None;
    }
    for hole in &mut p[1..] {
        clean_ring(hole);
    }
    p.retain(|r| !r.is_empty());
    Some(p)
}

/// [`clean`] of one ring in place; emptied when fewer than three points are left.
fn clean_ring(r: &mut Ring) {
    for pt in r.iter_mut() {
        pt[0] = pt[0].round();
        pt[1] = pt[1].round();
    }
    loop {
        let n = r.len();
        pass(r);
        if r.len() < 3 {
            r.clear();
            return;
        }
        if r.len() == n {
            return;
        }
    }
}

/// One walk around `r`: each point goes when it is [`needless`] between
/// the last point kept and the next one.
fn pass(r: &mut Ring) {
    let n = r.len();
    let mut kept = 0;
    for at in 0..n {
        if kept + (n - at) < 3 {
            r.clear();
            return;
        }
        let prev = if kept > 0 { r[kept - 1] } else { r[n - 1] };
        let next = if at + 1 < n { r[at + 1] } else { r[0] };
        if !needless(prev, r[at], next) {
            r[kept] = r[at];
            kept += 1;
        }
    }
    r.truncate(kept);
}

/// Whether `b` between `a` and `c` bounds nothing: the triangle `a b c` is
/// thinner than [`STRAIGHT_NM`] when the outline runs on at `b`, than
/// [`LITTER_NM`] when it turns back or square (a spike, or a step).
fn needless(a: Pt, b: Pt, c: Pt) -> bool {
    let (u, w) = (sub(a, b), sub(c, b));
    let runs_on = dot(u, w) < 0.0;
    let tol = if runs_on { STRAIGHT_NM } else { LITTER_NM };
    let v = sub(c, a);
    let longest2 = dot(u, u).max(dot(w, w)).max(dot(v, v));
    cross(u, w).powi(2) <= tol * tol * longest2
}

/// `ring` with the corners an error of `tol` (nm) allows left out
/// (Douglas–Peucker), those on the lines of `b` all kept. Each corner that
/// stays then moves square to the line through its neighbours by what
/// keeps the ring's area, so a hole's chords run to both sides of its
/// circle; corners on `b` do not move.
#[must_use]
pub fn simplify(ring: &[Pt], b: &Rect, tol: f64) -> Ring {
    let n = ring.len();
    let on_box = |p: Pt| p[0] <= b.min_x || p[0] >= b.max_x || p[1] <= b.min_y || p[1] >= b.max_y;
    let mut keep: Vec<bool> = ring.iter().map(|&p| on_box(p)).collect();
    if n < 4 {
        return ring.to_vec();
    }
    // a ring that meets the box at one point or none: two far points hold it
    let first = keep.iter().position(|&k| k).unwrap_or(0);
    let from = |p: Pt| dot(sub(p, ring[first]), sub(p, ring[first]));
    let far = (0..n).max_by(|&i, &j| from(ring[i]).total_cmp(&from(ring[j])));
    keep[first] = true;
    if let Some(far) = far.filter(|_| keep.iter().filter(|&&k| k).count() < 2) {
        keep[far] = true;
    }
    let held: Vec<usize> = (first..=first + n).filter(|&i| keep[i % n]).collect();
    for w in held.windows(2) {
        split(ring, (w[0], w[1]), tol, &mut keep);
    }
    let left: Vec<usize> = (first..first + n).filter(|&i| keep[i % n]).collect();
    if left.len() < 3 {
        return ring.to_vec();
    }
    balanced(ring, &left, on_box)
}

/// Marks in `keep` the corners the span `i..j` (indices past the end wrap)
/// needs for its chords to stay within `tol` of the ring.
fn split(ring: &[Pt], span: (usize, usize), tol: f64, keep: &mut [bool]) {
    let n = ring.len();
    let mut todo = vec![span];
    while let Some((i, j)) = todo.pop() {
        let (a, c) = (ring[i % n], ring[j % n]);
        let off = (i + 1..j)
            .map(|k| (k, off_segment2(ring[k % n], a, c)))
            .max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((k, d2)) = off
            && d2 > tol * tol
        {
            keep[k % n] = true;
            todo.push((i, k));
            todo.push((k, j));
        }
    }
}

/// The corners `left` of `ring`, moved to make up the area cut off
/// between them; those `fixed` stay.
fn balanced(ring: &[Pt], left: &[usize], fixed: impl Fn(Pt) -> bool) -> Ring {
    let (n, m) = (ring.len(), left.len());
    let at = |k: usize| ring[left[k % m] % n];
    // twice the area between the ring and the chord from corner `k` on
    let cut: Vec<f64> = (0..m)
        .map(|k| {
            let end = if k + 1 < m { left[k + 1] } else { left[0] + n };
            let o = at(k);
            (left[k]..end)
                .map(|i| cross(sub(ring[i % n], o), sub(ring[(i + 1) % n], o)))
                .sum()
        })
        .collect();
    (0..m)
        .map(|k| {
            let p = at(k);
            let along = sub(at(k + 1), at(k + m - 1));
            let l2 = dot(along, along);
            if fixed(p) || l2 == 0.0 {
                return p;
            }
            let f = 0.5 * (cut[(k + m - 1) % m] + cut[k]) / l2;
            [p[0] + f * along[1], p[1] - f * along[0]]
        })
        .collect()
}

/// The squared distance from `p` to the segment `a → b`.
fn off_segment2(p: Pt, a: Pt, b: Pt) -> f64 {
    let (ab, ap) = (sub(b, a), sub(p, a));
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 {
        (dot(ap, ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = [ap[0] - t * ab[0], ap[1] - t * ab[1]];
    dot(d, d)
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use board_model::poly::ring_area;

    fn cleaned(r: &[Pt]) -> Ring {
        let mut out = r.to_vec();
        clean_ring(&mut out);
        out
    }

    /// A circle of radius `r` about the origin in `n` chords.
    fn circle(r: f64, n: usize) -> Ring {
        (0..n)
            .map(|k| {
                let t = std::f64::consts::TAU * k as f64 / n as f64;
                [r * t.cos(), r * t.sin()]
            })
            .collect()
    }

    #[test]
    fn litter_goes_and_corners_stay() {
        // a point a nanometre off a side, a one-nanometre step at a corner
        // and a spike out of a side
        let r = cleaned(&[
            [0.0, 0.0],
            [500.0, 1.0],
            [1000.0, 0.0],
            [1000.0, 700.0],
            [5000.0, 702.0],
            [1000.0, 703.0],
            [1000.0, 1000.0],
            [1.0, 1000.0],
            [0.0, 999.0],
        ]);
        assert_eq!(r.len(), 4, "{r:?}");
        assert!((ring_area(&r).abs() - 1e6).abs() < 3e3, "{r:?}");
        // a real corner, and a real step
        let step = [
            [0.0, 0.0],
            [1000.0, 0.0],
            [1100.0, 500.0],
            [1000.0, 1000.0],
            [500.0, 1000.0],
            [500.0, 990.0],
            [0.0, 990.0],
        ];
        assert_eq!(cleaned(&step), step);
    }

    #[test]
    fn a_sliver_leaves_nothing() {
        assert!(cleaned(&[[0.0, 0.0], [100_000.0, 0.0], [0.0, 1.0]]).is_empty());
        let strip = [[0.0, 0.0], [1e6, 0.0], [1e6, 2.0], [0.0, 2.0]];
        assert!(cleaned(&strip).is_empty());
        // back and forth over the same points
        let nested = [[0.0, 0.0], [100.0, 0.0], [100.0, 90.0], [100.0, 0.0]];
        assert!(cleaned(&nested).is_empty());
        assert!(cleaned(&[]).is_empty());
    }

    #[test]
    fn an_arcs_points_stay() {
        // chords half a nanometre deep, as the copper's
        let r = 250_000.0_f64;
        let n = (std::f64::consts::PI / (1.0 - 0.5 / r).acos()).ceil() as usize;
        let kept = cleaned(&circle(r, n)).len();
        assert!(kept as f64 > 0.95 * n as f64, "{kept} of {n}");
    }

    #[test]
    fn a_simplified_hole_keeps_its_area() {
        let b = Rect {
            min_x: -1e6,
            min_y: -1e6,
            max_x: 1e6,
            max_y: 1e6,
        };
        let fine = circle(250_000.0, 1570);
        let s = simplify(&fine, &b, 10_000.0);
        assert!(s.len() < 20, "{}", s.len());
        let ratio = ring_area(&s) / ring_area(&fine);
        assert!((ratio - 1.0).abs() < 5e-3, "{ratio}");
    }

    #[test]
    fn corners_on_the_box_neither_go_nor_move() {
        let b = Rect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 1000.0,
            max_y: 1000.0,
        };
        // a strip reaching both sides, its lower edge bowed
        let r = [
            [0.0, 200.0],
            [250.0, 203.0],
            [500.0, 204.0],
            [750.0, 203.0],
            [1000.0, 200.0],
            [1000.0, 600.0],
            [0.0, 600.0],
        ];
        let s = simplify(&r, &b, 10.0);
        assert_eq!(s, [r[0], r[4], r[5], r[6]]);
    }
}
