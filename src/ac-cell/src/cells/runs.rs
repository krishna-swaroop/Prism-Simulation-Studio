//! The coarsening runs of a split cell's slices.

use super::*;

/// The last slice of the run down from slice `m`: the last passing one
/// before a slice split by its own criteria.
fn run_end(own: &[bool], pass: &[bool], m: usize) -> usize {
    (m..own.len())
        .take_while(|&s| !own[s])
        .filter(|&s| pass[s])
        .last()
        .unwrap_or(m)
}

/// The slices coarsened below and above in a split cell (bit masks), from
/// each slice's `own` (split by its own criteria), `pass` (an outer slice,
/// or one layer's copper in one piece covering the cell) and `forms` (any
/// copper): from each passing slice not split by its own criteria, down to
/// the last passing slice before one that is, when at least two slices of
/// the run hold copper.
pub(super) fn runs(own: &[bool], pass: &[bool], forms: &[bool]) -> (u64, u64) {
    let (mut below, mut above) = (0u64, 0u64);
    let n = own.len();
    if n > 64 {
        return (0, 0);
    }
    for m in 0..n {
        if !pass[m] || own[m] {
            continue;
        }
        let e = run_end(own, pass, m);
        if (m..=e).filter(|&s| forms[s]).count() < 2 {
            continue;
        }
        for s in m..e {
            below |= 1 << s;
            above |= 1 << (s + 1);
        }
    }
    (below, above)
}

/// Per slice of a cell: split by its own criteria, passing the coarsening
/// test, holding copper (`own` per layer, `here` the cell's pieces,
/// `forms` its whole-cell records, `covered` per slice whether the subtree
/// is fully covered by one net, [`covered_here`]).
///
/// The passing test is the shield test without its cavity part: an outer
/// slice, or one net's record on the slice with one contour, fully covered
/// (all four touch flags, in this cell and every cell below it).
pub(super) fn slice_state(
    sl: Slices,
    own: &[bool],
    (here, forms): (&Within, &[Option<Form>]),
    covered: &[bool],
) -> [Vec<bool>; 3] {
    let mut o = vec![false; sl.count];
    let mut count = vec![0usize; sl.count];
    let mut solid = vec![false; sl.count];
    for l in 0..here.len() {
        let s = sl.rank[l];
        o[s] |= own[l];
        if let Some(f) = forms[l] {
            count[s] += 1;
            solid[s] = f.contours == 1 && covered[s];
        }
    }
    let pass = (0..sl.count)
        .map(|s| s == 0 || s + 1 == sl.count || (count[s] == 1 && solid[s]))
        .collect();
    [o, pass, count.iter().map(|&f| f > 0).collect()]
}

/// Per slice: whether this cell alone is fully covered by one net: one
/// record on the slice, touching all four sides.
pub(super) fn covered_here(sl: Slices, forms: &[Option<Form>]) -> Vec<bool> {
    let mut count = vec![0usize; sl.count];
    let mut all = vec![false; sl.count];
    for (l, f) in forms.iter().enumerate() {
        if let Some(f) = f {
            count[sl.rank[l]] += 1;
            all[sl.rank[l]] = f.all_sides();
        }
    }
    (0..sl.count).map(|s| count[s] == 1 && all[s]).collect()
}

/// An ancestor (or the node itself) as the shield's cavity test reads it:
/// its cell and its overlap keys.
pub(super) type Frame<'a> = (&'a Cell, Keys);

/// The keys of cell `c`'s whole-cell overlap map (the walk on its own
/// metal in its own box), kept only where `parent`'s map holds them too.
pub(super) fn node_keys(c: &Cell, sl: Slices, parent: Option<&Keys>) -> Result<Keys, PolyError> {
    let mut keys: std::collections::HashSet<(usize, usize)> =
        crate::cavity::whole(c, sl.rank, sl.min_area)?
            .into_keys()
            .collect();
    if let Some(p) = parent {
        keys.retain(|k| p.contains(k));
    }
    Ok(std::sync::Arc::new(keys))
}

/// The shield test's cavity part: whether, at this
/// node, some slice above `s` has an overlap record whose bottom slice
/// lies below `s` (a cavity passing through `s`).
pub(super) fn cavity_through(stack: &[Frame], s: usize, sl: Slices) -> bool {
    let Some((_, keys)) = stack.last() else {
        return false;
    };
    keys.iter().any(|&(i, j)| sl.rank[i] < s && sl.rank[j] > s)
}
