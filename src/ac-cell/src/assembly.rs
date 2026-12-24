//! The nodal matrix's assembly helpers: each branch's slots found once
//! per circuit, admittances evaluated in parallel chunks.

use crate::material::Stack;
use crate::solve::StackFn;
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymbolicAnalysis};
use std::collections::HashMap;

/// Per branch, its value slots and sign products (`.0[k]..0[k + 1]` into
/// `.1`).
pub(crate) type Scatter = (Vec<usize>, Vec<(usize, f64)>);

/// The stack of `pair`, looked up once per cache.
pub(crate) fn pair_stack<'c>(
    stack: &StackFn<'_>,
    cache: &'c mut HashMap<[usize; 2], Option<Stack>>,
    pair: [usize; 2],
) -> Option<&'c Stack> {
    cache
        .entry(pair)
        .or_insert_with(|| stack(pair[0], pair[1]))
        .as_ref()
}

/// Each branch's value slots and sign products in `sym`'s pattern, from
/// its terms on the unknowns ([`crate::offsets`]).
///
/// # Errors
/// An entry outside the pattern.
pub(crate) fn scatter_of(
    terms: &[Vec<(u32, f64)>],
    index: &[u32],
    sym: &SymbolicAnalysis,
) -> Result<Scatter, SparseError> {
    let pattern = sym.pattern();
    let mut ptr = Vec::with_capacity(terms.len() + 1);
    let mut entries = Vec::new();
    ptr.push(0);
    for v in terms {
        for &(p, sp) in v {
            for &(q, sq) in v {
                let (ip, iq) = (index[p as usize], index[q as usize]);
                if ip != u32::MAX && iq != u32::MAX && ip <= iq {
                    let slot =
                        pattern
                            .slot(ip as usize, iq as usize)
                            .ok_or(SparseError::OutOfBounds {
                                row: ip as usize,
                                column: iq as usize,
                                n: pattern.n(),
                            })?;
                    entries.push((slot, sp * sq));
                }
            }
        }
        ptr.push(entries.len());
    }
    Ok((ptr, entries))
}

/// `f` over `0..n` in chunks on the point's threads, concatenated.
pub(crate) fn par_chunks(
    n: usize,
    f: &(dyn Fn(std::ops::Range<usize>) -> Vec<Complex64> + Sync),
) -> Vec<Complex64> {
    let threads = crate::pool::inner_threads();
    let size = n.div_ceil(threads * 8).max(4096);
    let ranges: Vec<std::ops::Range<usize>> =
        (0..n).step_by(size).map(|a| a..(a + size).min(n)).collect();
    crate::pool::par_map_items(&ranges, threads, &|r| f(r.clone()))
        .into_iter()
        .flatten()
        .collect()
}
