//! The nodal matrix's assembly helpers: each branch's slots found once
//! per circuit, admittances evaluated in parallel chunks.

use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymbolicAnalysis};

/// Per branch, its value slots and sign products (`.0[k]..0[k + 1]` into
/// `.1`).
pub(crate) type Scatter = (Vec<usize>, Vec<(usize, f64)>);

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

/// `f` over `0..n` in chunks on the point's threads, writing directly into
/// one pre-allocated output vector.
pub(crate) fn par_chunks(
    n: usize,
    f: &(dyn Fn(std::ops::Range<usize>, &mut [Complex64]) + Sync),
) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    if n == 0 {
        return out;
    }
    let threads = crate::pool::inner_threads();
    let size = n.div_ceil(threads * 8).max(4096);
    if threads <= 1 || n <= size {
        f(0..n, &mut out);
        return out;
    }
    let chunks: Vec<(usize, &mut [Complex64])> = out
        .chunks_mut(size)
        .enumerate()
        .map(|(k, c)| (k * size, c))
        .collect();
    let queue = std::sync::Mutex::new(chunks.into_iter());
    std::thread::scope(|s| {
        for _ in 0..threads.min(n.div_ceil(size)) {
            s.spawn(|| {
                loop {
                    let next = queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next();
                    let Some((start, slice)) = next else { break };
                    f(start..start + slice.len(), slice);
                }
            });
        }
    });
    out
}
