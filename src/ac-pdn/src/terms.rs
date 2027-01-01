//! One frequency-independent real term of the operator, on the shared pattern.

use sim_numerics::sparse::{SparseError, SymPattern};
use std::sync::Arc;

/// One affine term on the operator's pattern. Only the entries the term
/// touches are stored (slots ascending): a board has one stiffness and one
/// mass term per gap and a transfer term per coupled pair, each living on a
/// small part of the shared pattern, and storing every term at the shared
/// pattern's size made the memory grow with (terms × pattern).
///
/// Values are real: every term is a real symmetric matrix and all frequency
/// dependence is in its weight `θ(ω)`. The entries' positions are an
/// [`Index`] that terms with the same entries share (a gap's stiffness and
/// mass, [`Term::share_index`]). Values are shared too, so a clone (the
/// operator's copy of a transfer term) costs no memory.
#[derive(Clone, Debug)]
pub struct Term {
    pattern: Arc<SymPattern>,
    index: Arc<Index>,
    val: Arc<[f64]>,
}

/// Where a term's entries are: slots ascending and each slot's column
/// (`u32`, as the pattern's indices).
#[derive(Debug, PartialEq, Eq)]
pub struct Index {
    slot: Vec<u32>,
    col: Vec<u32>,
}

impl Index {
    /// The positions of `slots` (ascending) on `pattern`.
    fn of(pattern: &SymPattern, slot: Vec<u32>) -> Self {
        let cp = pattern.col_ptr();
        let mut j = 0;
        let col = slot
            .iter()
            .map(|&s| {
                let s = s as usize;
                if cp[j + 1] <= s {
                    if j + 2 < cp.len() && cp[j + 2] > s {
                        j += 1;
                    } else {
                        j += cp[j + 1..].partition_point(|&p| p <= s);
                    }
                }
                j as u32
            })
            .collect();
        Self { slot, col }
    }
}

impl Term {
    /// The pattern the slots index.
    #[must_use]
    pub fn pattern(&self) -> &Arc<SymPattern> {
        &self.pattern
    }

    /// Stored entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.slot.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.slot.is_empty()
    }

    /// `(slot, row, column, value)` in slot (column-major) order.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, usize, f64)> + '_ {
        let ri = self.pattern.row_idx();
        self.index
            .slot
            .iter()
            .zip(&self.index.col)
            .zip(self.val.iter())
            .map(move |((&s, &c), &v)| (s as usize, ri[s as usize], c as usize, v))
    }

    /// Raw slices `(slots, cols, pattern_row_idx, values)` for hot SpMV loops.
    #[must_use]
    pub fn raw(&self) -> (&[u32], &[u32], &[usize], &[f64]) {
        (
            &self.index.slot,
            &self.index.col,
            self.pattern.row_idx(),
            &self.val,
        )
    }

    /// The stored entries `from..to` of [`Self::entries`].
    pub fn span(
        &self,
        from: usize,
        to: usize,
    ) -> impl Iterator<Item = (usize, usize, usize, f64)> + '_ {
        let ri = self.pattern.row_idx();
        (from..to).map(move |k| {
            let s = self.index.slot[k] as usize;
            (s, ri[s], self.index.col[k] as usize, self.val[k])
        })
    }

    /// The value at `slot` (zero when not stored).
    #[must_use]
    pub fn at(&self, slot: usize) -> f64 {
        self.index
            .slot
            .binary_search(&(slot as u32))
            .map_or(0.0, |k| self.val[k])
    }

    /// Entry `(i, j)` (zero when not stored).
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.pattern.slot(i, j).map_or(0.0, |s| self.at(s))
    }

    /// Largest `|value|`.
    #[must_use]
    pub fn max_norm(&self) -> f64 {
        self.val.iter().map(|v| v.abs()).fold(0.0, f64::max)
    }

    /// Takes `other`'s index when both store the same entries, so the two
    /// keep one copy of it; returns whether it did.
    pub fn share_index(&mut self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.index, &other.index) {
            return true;
        }
        let same = Arc::ptr_eq(&self.pattern, &other.pattern) && self.index == other.index;
        if same {
            self.index = Arc::clone(&other.index);
        }
        same
    }

    /// `self + other` on the union of their entries (same pattern).
    #[must_use]
    pub fn plus(&self, other: &Self) -> Self {
        let (a, b) = (self, other);
        let (sa, sb) = (&a.index.slot, &b.index.slot);
        let cap = sa.len().max(sb.len());
        let (mut slot, mut col, mut val) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
        );
        let (mut i, mut j) = (0, 0);
        while i < sa.len() || j < sb.len() {
            let take_a = j >= sb.len() || (i < sa.len() && sa[i] <= sb[j]);
            let take_b = i >= sa.len() || (j < sb.len() && sb[j] <= sa[i]);
            let (s, c) = if take_a {
                (sa[i], a.index.col[i])
            } else {
                (sb[j], b.index.col[j])
            };
            let mut v = if take_a { 0.0 + a.val[i] } else { 0.0 };
            if take_b {
                v += b.val[j];
            }
            slot.push(s);
            col.push(c);
            val.push(v);
            i += usize::from(take_a);
            j += usize::from(take_b);
        }
        Self {
            pattern: Arc::clone(&a.pattern),
            index: Arc::new(Index { slot, col }),
            val: val.into(),
        }
    }

    /// A term from slots (ascending) and their values.
    pub(crate) fn from_slots(pattern: Arc<SymPattern>, slot: Vec<u32>, val: Vec<f64>) -> Self {
        let index = Arc::new(Index::of(&pattern, slot));
        Self {
            pattern,
            index,
            val: val.into(),
        }
    }

    /// Builds a term from `(row, column, value)` triplets on `pattern`, using
    /// disjoint column bands across `threads` when `entries` is large.
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] or [`SparseError::NotInPattern`].
    pub fn from_triplets(
        pattern: Arc<SymPattern>,
        entries: &[(u32, u32, f64)],
        threads: usize,
    ) -> Result<Self, SparseError> {
        let n = pattern.n();
        if entries.len() < 65_536 || threads <= 1 || n == 0 {
            let mut t = TermBuilder::new(pattern);
            for &(i, j, x) in entries {
                t.add(i as usize, j as usize, x)?;
            }
            return Ok(t.finish());
        }
        let cp = pattern.col_ptr();
        let nnz = pattern.nnz_lower();
        let bands = column_bands(cp, nnz, threads.min(n));
        let parts: Vec<Result<(Vec<u32>, Vec<f64>), SparseError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = bands
                .iter()
                .enumerate()
                .map(|(tid, &(c0, c1))| {
                    let pat = &pattern;
                    scope.spawn(move || fill_band(pat, entries, (c0, c1), tid == 0))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(SparseError::Backend("term thread panicked".into()))
                    })
                })
                .collect()
        });
        let mut total = 0usize;
        let mut ready = Vec::with_capacity(parts.len());
        for part in parts {
            let part = part?;
            total += part.0.len();
            ready.push(part);
        }
        let mut slot = Vec::with_capacity(total);
        let mut val = Vec::with_capacity(total);
        for (s, v) in ready {
            slot.extend_from_slice(&s);
            val.extend_from_slice(&v);
        }
        Ok(Self::from_slots(pattern, slot, val))
    }
}

/// Splits columns `0..n` into `<= t_count` bands of roughly equal pattern nnz.
fn column_bands(cp: &[usize], nnz: usize, t_count: usize) -> Vec<(usize, usize)> {
    let n = cp.len() - 1;
    let target = nnz.div_ceil(t_count.max(1)).max(1);
    let mut bands = Vec::with_capacity(t_count);
    let mut c0 = 0;
    while c0 < n {
        if bands.len() + 1 == t_count {
            bands.push((c0, n));
            break;
        }
        let want = cp[c0] + target;
        let mut c1 = c0 + 1;
        while c1 < n && cp[c1] < want {
            c1 += 1;
        }
        bands.push((c0, c1));
        c0 = c1;
    }
    bands
}

fn fill_band(
    pattern: &SymPattern,
    entries: &[(u32, u32, f64)],
    (c0, c1): (usize, usize),
    check_oob: bool,
) -> Result<(Vec<u32>, Vec<f64>), SparseError> {
    let n = pattern.n();
    let cp = pattern.col_ptr();
    let (s0, s1) = (cp[c0], cp[c1]);
    let len = s1 - s0;
    let mut vals = vec![0.0; len];
    let mut seen = vec![false; len];
    for &(ri, rj, x) in entries {
        let (i, j) = (ri as usize, rj as usize);
        let col = i.min(j);
        if col < c0 || col >= c1 {
            if check_oob && col >= n {
                return Err(SparseError::OutOfBounds {
                    row: i,
                    column: j,
                    n,
                });
            }
            continue;
        }
        let row = i.max(j);
        if row >= n {
            return Err(SparseError::OutOfBounds {
                row: i,
                column: j,
                n,
            });
        }
        let s = pattern
            .slot(row, col)
            .ok_or(SparseError::NotInPattern { row: i, column: j })?;
        let idx = s - s0;
        if !seen[idx] {
            seen[idx] = true;
            vals[idx] = 0.0 + x;
        } else {
            vals[idx] += x;
        }
    }
    let count = seen.iter().filter(|&&b| b).count();
    let mut slot = Vec::with_capacity(count);
    let mut val = Vec::with_capacity(count);
    for (idx, &hit) in seen.iter().enumerate() {
        if hit {
            slot.push((s0 + idx) as u32);
            val.push(vals[idx]);
        }
    }
    Ok((slot, val))
}

/// Builds terms on one pattern, one after another, by summing into a value
/// per slot: memory is one `f64` and one flag per slot of the pattern
/// however many adds there are, and it is reused by every term. Repeated
/// adds to one entry sum in call order, as in [`TermBuilder`], and every
/// slot added to is stored (zero sums included).
pub struct SlotSums {
    pattern: Arc<SymPattern>,
    val: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<u32>,
}

impl SlotSums {
    #[must_use]
    pub fn new(pattern: Arc<SymPattern>) -> Self {
        let nnz = pattern.nnz_lower();
        Self {
            pattern,
            val: vec![0.0; nnz],
            seen: vec![false; nnz],
            touched: Vec::new(),
        }
    }

    /// Adds `value` to entry `(row, column)` (and so to `(column, row)`).
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] or [`SparseError::NotInPattern`].
    pub fn add(&mut self, row: usize, column: usize, value: f64) -> Result<(), SparseError> {
        let n = self.pattern.n();
        if row >= n || column >= n {
            return Err(SparseError::OutOfBounds { row, column, n });
        }
        let s = self
            .pattern
            .slot(row, column)
            .ok_or(SparseError::NotInPattern { row, column })?;
        self.val[s] += value;
        if !self.seen[s] {
            self.seen[s] = true;
            self.touched.push(s as u32);
        }
        Ok(())
    }

    /// The term of the adds since the last `take`; the sums start again
    /// from zero.
    pub fn take(&mut self) -> Term {
        self.touched.sort_unstable();
        let slot = std::mem::take(&mut self.touched);
        let val = slot
            .iter()
            .map(|&s| {
                let s = s as usize;
                self.seen[s] = false;
                std::mem::replace(&mut self.val[s], 0.0)
            })
            .collect();
        Term::from_slots(Arc::clone(&self.pattern), slot, val)
    }
}

/// Builds a [`Term`] from adds in any order; repeated adds to one entry sum
/// in call order (as [`SymMatrix::add`] would).
pub struct TermBuilder {
    pattern: Arc<SymPattern>,
    raw: Vec<(usize, f64)>,
    limit: usize,
}

impl TermBuilder {
    #[must_use]
    pub fn new(pattern: Arc<SymPattern>) -> Self {
        Self {
            pattern,
            raw: Vec::new(),
            limit: 1 << 20,
        }
    }

    /// Adds `value` to entry `(row, column)` (and so to `(column, row)`).
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] or [`SparseError::NotInPattern`].
    pub fn add(&mut self, row: usize, column: usize, value: f64) -> Result<(), SparseError> {
        let n = self.pattern.n();
        if row >= n || column >= n {
            return Err(SparseError::OutOfBounds { row, column, n });
        }
        let s = self
            .pattern
            .slot(row, column)
            .ok_or(SparseError::NotInPattern { row, column })?;
        self.add_slot(s, value);
        Ok(())
    }

    /// Adds `value` at a slot of the pattern.
    pub fn add_slot(&mut self, slot: usize, value: f64) {
        self.raw.push((slot, value));
        if self.raw.len() > self.limit {
            self.compact();
            self.limit = (2 * self.raw.len()).max(1 << 20);
        }
    }

    /// Sums repeated slots in call order (a stable sort keeps it).
    fn compact(&mut self) {
        self.raw.sort_by_key(|e| e.0);
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(self.raw.len());
        for &(s, v) in &self.raw {
            match out.last_mut() {
                Some(last) if last.0 == s => last.1 += v,
                _ => out.push((s, 0.0 + v)),
            }
        }
        out.shrink_to_fit();
        self.raw = out;
    }

    #[must_use]
    pub fn finish(mut self) -> Term {
        self.compact();
        let (slot, val) = self.raw.into_iter().map(|(s, v)| (s as u32, v)).unzip();
        Term::from_slots(self.pattern, slot, val)
    }
}
