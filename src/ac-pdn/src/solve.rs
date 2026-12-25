//! The sweep: `Z(ω) = Bᵀ A(ω)⁻¹ B` with `A(ω) = Σ θ_t(ω) A_t`, one sparse
//! direct solve per frequency, several frequencies at once.

use crate::assembly::holes::{Holes, Part};
use crate::assembly::slots;
use crate::assembly::transfer::Transfer;
use crate::assembly::via::BarrelKind;
use crate::assembly::{Gap, MlBlocks};
use crate::kernel::cut::par_map_items;
use crate::material::{Series, wall_impedance};
use crate::policy::{COPPER_SIGMA, MU0};
use crate::terms::Term;
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::sparse::{
    Factorization, SparseColumns, SparseError, SymMatrix, SymPattern, SymbolicAnalysis,
};
use std::sync::Arc;

/// A sparse column: `(unknown, value)`.
pub type Column = Vec<(usize, Complex64)>;

#[derive(Clone, Copy, Debug)]
enum Weight {
    /// `1 / Z_ser` of a gap.
    Stiffness(usize),
    /// `jωε / h` of a gap.
    Mass(usize),
    /// `1 / Z_wall` of a plating.
    Barrel(BarrelKind),
    /// A pair of gaps coupled through the plane between them.
    Transfer(usize),
    /// A part of a column of bridged holes.
    Hole(usize, Part),
    /// Bridged openings, by cavity.
    Slot(slots::Part),
    /// The field outside the board between the edges of two gaps.
    Rim(usize, usize),
}

/// The affine operator.
pub struct Operator<'a> {
    pattern: Arc<SymPattern>,
    gaps: &'a [Gap],
    transfer: Option<&'a Transfer>,
    holes: Option<&'a Holes>,
    slots: Option<&'a slots::Slots>,
    terms: Vec<(Weight, Term)>,
}

impl<'a> Operator<'a> {
    #[must_use]
    pub fn new(
        blocks: MlBlocks,
        gaps: &'a [Gap],
        barrels: Vec<(Term, BarrelKind)>,
        transfer: Option<&'a Transfer>,
    ) -> Self {
        let mut terms = Vec::new();
        for (g, (k, m)) in blocks.k.into_iter().zip(blocks.m).enumerate() {
            terms.extend([(Weight::Stiffness(g), k), (Weight::Mass(g), m)]);
        }
        terms.extend(barrels.into_iter().map(|(t, k)| (Weight::Barrel(k), t)));
        if let Some(tr) = transfer {
            let pairs = tr.terms.iter().enumerate();
            terms.extend(pairs.map(|(t, x)| (Weight::Transfer(t), x.3.clone())));
        }
        terms.retain(|(_, t)| !t.is_empty());
        Self {
            pattern: blocks.pattern,
            gaps,
            transfer,
            holes: None,
            slots: None,
            terms,
        }
    }

    /// Adds the bridged holes' terms.
    #[must_use]
    pub fn with_holes(mut self, holes: &'a Holes, terms: Vec<(usize, Part, Term)>) -> Self {
        let kept = terms.into_iter().filter(|(_, _, t)| !t.is_empty());
        self.terms
            .extend(kept.map(|(c, p, t)| (Weight::Hole(c, p), t)));
        self.holes = Some(holes);
        self
    }

    /// Adds the bridged openings' terms.
    #[must_use]
    pub fn with_slots(mut self, slots: &'a slots::Slots, terms: Vec<(slots::Part, Term)>) -> Self {
        let kept = terms.into_iter().filter(|(_, t)| !t.is_empty());
        self.terms.extend(kept.map(|(p, t)| (Weight::Slot(p), t)));
        self.slots = Some(slots);
        self
    }

    /// Adds the outlines' terms ([`crate::assembly::rims`]).
    #[must_use]
    pub fn with_rims(mut self, terms: Vec<((usize, usize), Term)>) -> Self {
        self.terms
            .extend(terms.into_iter().map(|((i, j), t)| (Weight::Rim(i, j), t)));
        self
    }

    /// Unknowns.
    #[must_use]
    pub fn n(&self) -> usize {
        self.pattern.n()
    }

    fn weight(&self, k: Weight, w: f64) -> Complex64 {
        match k {
            Weight::Stiffness(g) => self.gaps[g].stack.series(w).inv(),
            Weight::Mass(g) | Weight::Slot(slots::Part::Shunt(g)) => self.gaps[g].stack.shunt(w),
            Weight::Rim(i, j) => {
                let y = |g: usize| self.gaps[g].stack.h / self.gaps[g].stack.series(w);
                Complex64::new(0.0, w * MU0) * y(i) * y(j)
            }
            Weight::Slot(slots::Part::Left(g)) => self.gaps[g].stack.series(w).inv(),
            Weight::Slot(slots::Part::Open(g)) => {
                let b = self
                    .slots
                    .map_or(Complex64::new(1.0, 0.0), |s| s.bridged(g, self.gaps, w));
                (1.0 - b) * self.gaps[g].stack.series(w).inv()
            }
            Weight::Slot(slots::Part::Series(i, j)) => {
                let y = |g: usize| self.gaps[g].stack.series(w).inv();
                let b = |g: usize| {
                    self.slots
                        .map_or(y(g), |s| y(g) * s.bridged(g, self.gaps, w))
                };
                if i == j { b(i) } else { (b(i) * b(j)).sqrt() }
            }
            Weight::Barrel(b) => wall_impedance(b.plating, COPPER_SIGMA, w).inv(),
            Weight::Transfer(t) => self
                .transfer
                .map_or(Complex64::new(0.0, 0.0), |x| x.weight(t, self.gaps, w)),
            Weight::Hole(c, p) => self
                .holes
                .map_or(Complex64::new(0.0, 0.0), |x| x.weight((c, p), self.gaps, w)),
        }
    }

    fn at(&self, w: f64) -> SymMatrix {
        let mut a = SymMatrix::zeros(Arc::clone(&self.pattern));
        let values = a.values_mut();
        for (k, t) in &self.terms {
            let theta = self.weight(*k, w);
            for (slot, _, _, v) in t.entries() {
                values[slot] += theta * v;
            }
        }
        a
    }

    /// The port matrix (row-major) at each of `freqs`.
    ///
    /// # Errors
    /// A frequency whose system does not factor.
    pub fn sweep(
        &self,
        ports: &[Column],
        freqs: &[f64],
        threads: usize,
    ) -> Result<Vec<CMatrix>, SparseError> {
        let symbolic = SymbolicAnalysis::new(Arc::clone(&self.pattern), &[])?;
        let b = SparseColumns::new(self.n(), ports)?;
        let one = |f: &f64| -> Result<CMatrix, SparseError> {
            let a = self.at(std::f64::consts::TAU * f);
            let z = Factorization::new(&symbolic, &a)?.port_matrix(&b)?;
            Ok(CMatrix::from_fn(ports.len(), |i, j| z[i * ports.len() + j]))
        };
        par_map_items(freqs, threads, &one).into_iter().collect()
    }
}

/// Ties each node's port columns at one voltage: `(Tᵀ Z⁻¹ T)⁻¹`.
///
/// # Errors
/// Port columns that are not independent.
pub fn tie(z: &CMatrix, nodes: &[Vec<usize>]) -> Result<CMatrix, String> {
    let y = z
        .solve(&CMatrix::identity(z.n()))
        .map_err(|_| "ports are not independent".to_string())?;
    let yn = CMatrix::from_fn(nodes.len(), |a, b| {
        let pairs = nodes[a]
            .iter()
            .flat_map(|&i| nodes[b].iter().map(move |&j| (i, j)));
        pairs.map(|(i, j)| y.get(i, j)).sum()
    });
    yn.solve(&CMatrix::identity(nodes.len()))
        .map_err(|_| "a node has no port".to_string())
}

/// `n` frequencies evenly spaced on a log scale.
#[must_use]
pub fn geomspace(f0: f64, f1: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| f0 * (f1 / f0).powf(k as f64 / (n - 1).max(1) as f64))
        .collect()
}
