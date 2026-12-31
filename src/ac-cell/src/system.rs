//! The nodal system on one choice of unknowns: the basis its branches are
//! expanded on ([`crate::offsets`]), the matrix's symbolic analysis, each
//! branch's slots in it and the port columns.
//!
//! A pin group's ties are a thousand times stiffer than the copper they
//! join ([`crate::grouptie`]), and a fitted part may be next to a short.
//! Stamped as admittances of up to 1e8 S, their round-off would drown the
//! capacitances on the same nodes. So a branch of impedance `z` on the
//! combination `w` of the voltages keeps its current `i` as an unknown, with
//! the row `wᵀv − z i = 0`: eliminating it gives the stamp `w wᵀ / z` back,
//! and no entry is large.

use crate::assembly::{Scatter, scatter_of};
use crate::offsets::Offsets;
use crate::solve::{Chains, Kind};
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseColumns, SparseError, SymPattern, SymbolicAnalysis};
use std::sync::Arc;

/// A branch's or winding's terms: nodes and coefficients.
pub(crate) type Terms = Vec<(u32, f64)>;

/// What a system is made from: the branches, each post's winding, the
/// coupled via groups' posts, the port chains and which of them take
/// stamped parts, and each node's unknown (`u32::MAX`: grounded).
pub(crate) struct Net<'a> {
    pub branches: &'a [(Terms, Kind)],
    pub inc: &'a [Terms],
    pub vias: &'a [(Vec<usize>, Vec<Vec<f64>>)],
    pub chains: &'a Chains,
    pub stamped: &'a [usize],
    pub index: &'a [u32],
    pub unknowns: usize,
}

/// A branch whose current is an unknown: the slots of `w` with their values,
/// and its own.
pub(crate) struct Current {
    w: Vec<(usize, f64)>,
    own: usize,
}

impl Current {
    /// The branch on `w` (by unknown) whose current is unknown `row`.
    fn new(sym: &SymbolicAnalysis, row: usize, w: &[(usize, f64)]) -> Result<Self, SparseError> {
        let slot = |i: usize| {
            let missing = SparseError::NotInPattern { row, column: i };
            sym.pattern().slot(row, i).ok_or(missing)
        };
        let on = w.iter().map(|&(i, v)| Ok((slot(i)?, v)));
        Ok(Self {
            w: on.collect::<Result<_, SparseError>>()?,
            own: slot(row)?,
        })
    }

    /// Puts the branch in the matrix with impedance `z` (`None`: open).
    pub(crate) fn put(&self, values: &mut [Complex64], z: Option<Complex64>) {
        for &(slot, v) in &self.w {
            values[slot] = Complex64::new(if z.is_some() { v } else { 0.0 }, 0.0);
        }
        values[self.own] = -z.unwrap_or(Complex64::new(1.0, 0.0));
    }
}

/// The system on one basis.
pub(crate) struct System {
    pub basis: Offsets,
    pub sym: SymbolicAnalysis,
    /// Per branch, its value slots in the matrix and their sign products
    /// (`scatter.0[k]..scatter.0[k + 1]` into `scatter.1`).
    pub scatter: Scatter,
    /// The ties and their impedances.
    pub ties: Vec<(Current, f64)>,
    /// Per chain with room for a part, the part's branch.
    pub parts: Vec<(usize, Current)>,
    /// The port columns, one per chain.
    pub b: SparseColumns,
    /// Per post, its winding on the unknowns.
    pub inc: Vec<Terms>,
}

impl System {
    /// `net` on the unknowns of `basis`.
    ///
    /// # Errors
    /// The pattern.
    pub(crate) fn new(net: &Net<'_>, basis: Offsets) -> Result<Self, SparseError> {
        let expand = |t: &Terms| basis.expand(t);
        let mut terms: Vec<Terms> = net.branches.iter().map(|b| expand(&b.0)).collect();
        let inc: Vec<Terms> = net.inc.iter().map(expand).collect();
        let nodes = |posts: &[usize]| -> Vec<u32> {
            let mut v: Vec<u32> = posts
                .iter()
                .flat_map(|&q| inc[q].iter().map(|x| x.0))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        // what the coupled via groups couple
        let blocks: Vec<Vec<u32>> = net.vias.iter().map(|g| nodes(&g.0)).collect();
        let of = |t: &Terms| -> Vec<(usize, f64)> {
            let known = t.iter().map(|&(n, s)| (net.index[n as usize], s));
            let free = known.filter(|x| x.0 != u32::MAX);
            free.map(|(i, s)| (i as usize, s)).collect()
        };
        // the branches with currents as unknowns: the ties, then the parts
        let mut on: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut z = Vec::new();
        for (t, branch) in terms.iter_mut().zip(net.branches) {
            if let Kind::Fixed { y } = branch.1 {
                on.push(of(t));
                z.push(1.0 / y);
                t.clear();
            }
        }
        let cols = crate::prep::port_columns(net.chains, &inc, net.index);
        for &k in net.stamped {
            on.push(cols[k].iter().map(|&(i, v)| (i, v.re)).collect());
        }
        let sym = analysis(&terms, blocks, net, &on)?;
        let currents = (net.unknowns..).zip(&on);
        let mut currents = currents.map(|(row, w)| Current::new(&sym, row, w));
        let ties = z.into_iter().zip(currents.by_ref());
        let ties = ties
            .map(|(z, c)| Ok((c?, z)))
            .collect::<Result<_, SparseError>>()?;
        let parts = net.stamped.iter().copied().zip(currents);
        let parts = parts
            .map(|(k, c)| Ok((k, c?)))
            .collect::<Result<_, SparseError>>()?;
        let b = SparseColumns::new(net.unknowns + on.len(), &cols)?;
        let scatter = scatter_of(&terms, net.index, &sym)?;
        Ok(Self {
            basis,
            sym,
            scatter,
            ties,
            parts,
            b,
            inc,
        })
    }

    /// The voltage of `node` from the unknowns' values `x`.
    pub(crate) fn voltage(&self, node: u32, (index, x): (&[u32], &[Complex64])) -> Complex64 {
        self.basis
            .expand(&[(node, 1.0)])
            .iter()
            .filter_map(|&(n, s)| {
                let i = index.get(n as usize).filter(|&&i| i != u32::MAX)?;
                Some(x[*i as usize] * s)
            })
            .sum()
    }
}

/// The symbolic analysis of the nodal matrix the branches stamp, the rows of
/// the currents `on` their nodes after the nodes'.
fn analysis(
    terms: &[Terms],
    blocks: Vec<Vec<u32>>,
    net: &Net<'_>,
    on: &[Vec<(usize, f64)>],
) -> Result<SymbolicAnalysis, SparseError> {
    let (index, m) = (net.index, net.unknowns);
    let rows: Vec<usize> = (m..m + on.len()).collect();
    let term_pairs = terms.iter().flat_map(|v| {
        v.iter().enumerate().flat_map(move |(a, &(p, _))| {
            let ip = index[p as usize];
            v[a..].iter().filter_map(move |&(q, _)| {
                let iq = index[q as usize];
                (ip != u32::MAX && iq != u32::MAX).then_some((ip as usize, iq as usize))
            })
        })
    });
    let block_pairs = blocks.iter().flat_map(|v| {
        v.iter().enumerate().flat_map(move |(a, &p)| {
            let ip = index[p as usize];
            v[a..].iter().filter_map(move |&q| {
                let iq = index[q as usize];
                (ip != u32::MAX && iq != u32::MAX).then_some((ip as usize, iq as usize))
            })
        })
    });
    let cur_pairs = rows
        .iter()
        .zip(on)
        .flat_map(|(&row, w)| w.iter().map(move |&(i, _)| (row, i)));
    let pattern = Arc::new(SymPattern::from_entries(
        m + rows.len(),
        term_pairs.chain(block_pairs).chain(cur_pairs),
    )?);
    drop(blocks);
    SymbolicAnalysis::new(pattern, &rows)
}
