//! Resistance and inductance between parts from direct current to where
//! current keeps to the copper's faces.
//!
//! On the circuit of [`crate::steady`] the currents `i` answer
//! `(Z + jωL) i = −∇φ` with what enters at the parts, `Z` each foil's own. As frequency rises they
//! go over from the flow of least loss to that of least magnetic energy, part
//! by part of the board: no two flows tell what lies between. They are solved
//! at a few frequencies ([`AT`]); the flows found there span all others, and
//! as the port's impedance is stationary about the true flow an error in a
//! flow is squared in it.

use crate::flux::{Flux, gpu_failed};
use crate::kernel::cut::par_map_items;
use crate::steady::{Circuit, Inner, Link};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::sparse::{Factorization, SymMatrix, SymPattern, SymbolicAnalysis};
use std::sync::Arc;

/// Where the currents are solved, over the highest frequency asked for.
const AT: [f64; 4] = [1.0, 0.22, 0.05, 0.012];
/// Largest residual of a solution: its square is what the answer feels. Nor
/// does it feel more of a rough flux ([`Flux::nearly`]), as the flows' own flux
/// is taken in full in the end.
const CLOSE: f64 = 4e-4;
/// Steps at most.
const STEPS: usize = 200;
/// Parts solved together.
const TOGETHER: usize = 8;
/// The flux of a branch and those beside it over its own, for the
/// preconditioner.
const BESIDE: f64 = 2.0;
/// A direction this small beside its flow is told already.
const NOISE: f64 = 1e-5;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// The parts' matrix on the span of the flows that were solved.
pub struct Slow {
    parts: usize,
    /// By the kind of foil it is in.
    resistance: Vec<(Option<Inner>, Vec<f64>)>,
    inductance: Vec<f64>,
    /// Flows: one per part, then those without current at any part.
    width: usize,
    /// Branches of the circuit.
    pub branches: usize,
}

/// The circuit ready to be solved at one frequency.
struct Fixed<'a> {
    of: &'a Circuit,
    /// Per node its equation; none for one node of each piece of copper.
    row: &'a [usize],
    n: usize,
    y: Vec<Complex64>,
    factor: Factorization,
}

const NONE: usize = usize::MAX;

impl<'a> Fixed<'a> {
    /// With `z` for each branch alone.
    fn new(
        (of, row): (&'a Circuit, &'a [usize]),
        symbolic: &SymbolicAnalysis,
        z: impl Fn(usize) -> Complex64,
    ) -> Result<Self, String> {
        let y: Vec<Complex64> = (0..of.links.len()).map(|l| z(l).inv()).collect();
        let mut a = SymMatrix::zeros(Arc::clone(symbolic.pattern()));
        for (link, &y) in of.links.iter().zip(&y) {
            let (i, j) = (row[link.a], row[link.b]);
            for (p, q, v) in [(i, i, y), (j, j, y), (i, j, -y)] {
                if p != NONE && q != NONE && link.a != link.b {
                    a.add(p, q, v).map_err(text)?;
                }
            }
        }
        Ok(Self {
            of,
            row,
            n: symbolic.pattern().n(),
            y,
            factor: Factorization::new(symbolic, &a).map_err(text)?,
        })
    }

    /// Branch currents that these potentials drive, `q` patterns, a branch's
    /// side by side; the potentials a pattern after the other.
    fn drop(&self, p: &[Complex64], q: usize) -> Vec<Complex64> {
        let at = |node: usize, k: usize| match self.row[node] {
            NONE => ZERO,
            r => p[k * self.n + r],
        };
        let mut out = Vec::with_capacity(self.y.len() * q);
        for (link, y) in self.of.links.iter().zip(&self.y) {
            out.extend((0..q).map(|k| (at(link.a, k) - at(link.b, k)) * y));
        }
        out
    }

    /// The flow with these currents into the nodes, each piece's sum zero.
    fn driven(&self, into: &[Complex64], q: usize) -> Result<Vec<Complex64>, String> {
        Ok(self.drop(&self.factor.solve(into, q).map_err(text)?, q))
    }

    /// The flow without a source that voltages `v` along the branches drive.
    fn least(&self, v: &[Complex64], q: usize) -> Result<Vec<Complex64>, String> {
        let mut out = vec![ZERO; self.n * q];
        for (l, (link, y)) in self.of.links.iter().zip(&self.y).enumerate() {
            for k in 0..q {
                let u = v[l * q + k] * y;
                for (node, u) in [(link.a, u), (link.b, -u)] {
                    if self.row[node] != NONE {
                        out[k * self.n + self.row[node]] += u;
                    }
                }
            }
        }
        let back = self.driven(&out, q)?;
        let own = v
            .chunks(q)
            .zip(&self.y)
            .flat_map(|(v, y)| v.iter().map(move |v| v * y));
        Ok(own.zip(back).map(|(a, b)| a - b).collect())
    }
}

impl Slow {
    /// For frequencies up to `top` (rad/s).
    ///
    /// # Errors
    /// A pair of branches the kernel cannot take, or a matrix that does not
    /// factor.
    pub fn new(circuit: &Circuit, top: f64, threads: usize) -> Result<Self, String> {
        let before = gpu_failed();
        match Self::once(circuit, top, threads) {
            // a GPU that fails on the way leaves the CPU
            Err(_) if !before && gpu_failed() => Self::once(circuit, top, threads),
            done => done,
        }
    }

    fn once(circuit: &Circuit, top: f64, threads: usize) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let tell = |what: &str| {
            if std::env::var_os("TIMES").is_some() {
                eprintln!("  slow {:.2} s {what}", t0.elapsed().as_secs_f64());
            }
        };
        let elements: Vec<_> = circuit.links.iter().map(|l| l.element).collect();
        let flux = Flux::new(&elements, threads)?;
        let (near, far) = flux.seen();
        let n = elements.len();
        tell(&format!("{n} branches, {near} near pairs, {far} far boxes"));
        if std::env::var_os("SIZES").is_some() {
            return Err("sizes only".into());
        }
        // one node of each piece of copper has no equation
        let piece = circuit.pieces();
        let mut n = 0;
        let row: Vec<usize> = (0..circuit.nodes)
            .map(|x| {
                if piece[x] == x {
                    return NONE;
                }
                n += 1;
                n - 1
            })
            .collect();
        let ends = circuit.links.iter().map(|l| (row[l.a], row[l.b]));
        let ends = ends.filter(|e| e.0 != NONE && e.1 != NONE);
        let pattern = Arc::new(SymPattern::from_entries(n, ends).map_err(text)?);
        let symbolic = SymbolicAnalysis::new(pattern, &[]).map_err(text)?;
        let p = circuit.parts.len();
        let still = Fixed::new((circuit, &row), &symbolic, |l| {
            Complex64::new(circuit.links[l].r, 0.0)
        })?;
        let steady = still.driven(&sources(circuit, (&piece, &row), n), p)?;
        drop(still);
        let steady: Vec<f64> = steady.iter().map(|v| v.re).collect();
        tell("steady");
        let own = flux.own();
        let steady_flux = flux.times(&steady, p)?;
        let with = Loaded {
            circuit,
            flux: &flux,
            steady: (&steady, &steady_flux),
            threads,
        };
        let every: Vec<usize> = (0..p).collect();
        let mut known = Known::new(circuit);
        for at in AT {
            let w = at * top;
            let fixed = Fixed::new((circuit, &row), &symbolic, |l| {
                alone(&circuit.links[l], w) + Complex64::new(0.0, BESIDE * w * own[l])
            })?;
            let mut fresh: Vec<Vec<f64>> = Vec::new();
            for some in every.chunks(TOGETHER) {
                let (found, steps, left) = with.solve(&fixed, (w, &known), some)?;
                if left > CLOSE {
                    let f = w / std::f64::consts::TAU;
                    return Err(format!(
                        "the copper's currents at {f:.1e} Hz do not settle: {left:.1e} is left after {steps} steps"
                    ));
                }
                tell(&format!(
                    "{:.1e} Hz in {steps} steps",
                    w / std::f64::consts::TAU
                ));
                for x in found {
                    fresh.push(x.iter().map(|v| v.re).collect());
                    fresh.push(x.iter().map(|v| v.im).collect());
                }
            }
            known.extend(circuit, fresh, &flux, threads)?;
        }
        let m = circuit.links.len();
        let (resistance, inductance, width) =
            known.assemble(circuit, (&steady, &steady_flux, p), threads);
        tell("together");
        Ok(Self {
            parts: p,
            resistance,
            inductance,
            width,
            branches: m,
        })
    }

    /// How many parts there are.
    #[must_use]
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// The parts' matrix at `w` (rad/s), without the voltage all have in
    /// common.
    ///
    /// # Errors
    /// Flows that are not independent.
    pub fn at(&self, w: f64) -> Result<CMatrix, String> {
        let (p, n) = (self.parts, self.width);
        let own = |k: &Option<Inner>| k.map_or(Complex64::new(1.0, 0.0), |k| k.factor(w));
        let foils: Vec<_> = self.resistance.iter().map(|r| (own(&r.0), &r.1)).collect();
        let z = |a: usize, b: usize| {
            let r: Complex64 = foils.iter().map(|(f, r)| f * r[a * n + b]).sum();
            r + Complex64::new(0.0, w * self.inductance[a * n + b])
        };
        if n == p {
            return Ok(CMatrix::from_fn(p, z));
        }
        let more = CMatrix::from_fn(n - p, |a, b| z(p + a, p + b));
        // the kernel takes a square right-hand side
        let size = n - p;
        let mut out = CMatrix::from_fn(p, z);
        for some in (0..p).collect::<Vec<_>>().chunks(size) {
            let side = CMatrix::from_fn(size, |a, b| some.get(b).map_or(ZERO, |&j| z(p + a, j)));
            let x = more.solve(&side).map_err(text)?;
            for (b, &j) in some.iter().enumerate() {
                for i in 0..p {
                    let less: Complex64 = (0..size).map(|a| z(i, p + a) * x.get(a, b)).sum();
                    out.set(i, j, out.get(i, j) - less);
                }
            }
        }
        Ok(CMatrix::from_fn(p, |i, j| {
            0.5 * (out.get(i, j) + out.get(j, i))
        }))
    }
}

/// A branch's own impedance, without the flux its element has.
fn alone(link: &Link, w: f64) -> Complex64 {
    link.skin
        .map_or(Complex64::new(link.r, 0.0), |k| k.factor(w) * link.r)
}

/// One ampere into each part's hub, out all over the copper: a pattern per
/// part, one after the other.
fn sources(c: &Circuit, (piece, row): (&[usize], &[usize]), n: usize) -> Vec<Complex64> {
    let p = c.parts.len();
    let mut to = vec![ZERO; n * p];
    for (k, hubs) in c.parts.iter().enumerate() {
        for (hub, sign) in [(hubs[0], 1.0), (hubs[1], -1.0)] {
            let here = |x: &usize| piece[*x] == piece[hub];
            let whole: f64 = (0..c.nodes).filter(here).map(|x| c.area[x]).sum();
            for x in (0..c.nodes).filter(here).filter(|&x| row[x] != NONE) {
                let mut i = -sign * c.area[x] / whole;
                if x == hub {
                    i += sign;
                }
                to[k * n + row[x]] += i;
            }
        }
    }
    to
}

/// What a solution needs besides its frequency.
struct Loaded<'a> {
    circuit: &'a Circuit,
    flux: &'a Flux,
    /// The steady flows of every part, a branch's side by side, and their
    /// flux.
    steady: (&'a [f64], &'a [f64]),
    threads: usize,
}

impl Loaded<'_> {
    /// `(R + jωL) x` for `q` patterns.
    fn times(&self, w: f64, x: &[Complex64], q: usize) -> Result<Vec<Complex64>, String> {
        let two: Vec<f64> = x.iter().flat_map(|v| [v.re, v.im]).collect();
        let flux = self.flux.nearly(&two, 2 * q)?;
        let mut out = Vec::with_capacity(x.len());
        for (l, link) in self.circuit.links.iter().enumerate() {
            let z = alone(link, w);
            for k in l * q..(l + 1) * q {
                let v = Complex64::new(flux[2 * k], flux[2 * k + 1]);
                out.push(x[k] * z + Complex64::new(0.0, w) * v);
            }
        }
        Ok(out)
    }

    /// What the flow at `w` has besides the steady one, for the parts `some`:
    /// GMRES among flows without a source, all parts' steps in one go. With the
    /// steps taken and the largest residual left.
    fn solve(
        &self,
        fixed: &Fixed,
        (w, known): (f64, &Known),
        some: &[usize],
    ) -> Result<(Vec<Vec<Complex64>>, usize, f64), String> {
        let (q, p, m) = (
            some.len(),
            self.circuit.parts.len(),
            self.circuit.links.len(),
        );
        let mut side = Vec::with_capacity(m * q);
        for (l, link) in self.circuit.links.iter().enumerate() {
            let z = alone(link, w);
            for &k in some {
                let (i, v) = (self.steady.0[l * p + k], self.steady.1[l * p + k]);
                side.push(-(z * i + Complex64::new(0.0, w * v)));
            }
        }
        let size: Vec<f64> = {
            let first = fixed.least(&side, q)?;
            (0..q).map(|k| norm(&column(&first, k, q))).collect()
        };
        // what the flows found so far tell of it
        let guess = known.best((self.circuit, w), &mut side, q, self.threads)?;
        let first = fixed.least(&side, q)?;
        let mut each: Vec<Steps> = (0..q)
            .map(|k| Steps::new(column(&first, k, q), size[k]))
            .collect();
        let mut done = 0;
        while done < STEPS && each.iter().any(|s| s.left > CLOSE) {
            let mut x = vec![ZERO; m * q];
            for (k, s) in each.iter().enumerate() {
                let last = &s.basis[s.basis.len() - 1];
                for (l, &v) in last.iter().enumerate() {
                    x[l * q + k] = v;
                }
            }
            let next = fixed.least(&self.times(w, &x, q)?, q)?;
            add_all(&mut each, &next, self.threads);
            done += 1;
        }
        let left = each.iter().map(|s| s.left).fold(0.0, f64::max);
        let mut found: Vec<Vec<Complex64>> = each.iter().map(Steps::answer).collect();
        for (k, x) in found.iter_mut().enumerate() {
            let more = guess.iter().skip(k).step_by(q);
            x.iter_mut().zip(more).for_each(|(x, g)| *x += g);
        }
        Ok((found, done, left))
    }
}

/// Updates every GMRES basis, one thread per part when there are several.
fn add_all(each: &mut [Steps], next: &[Complex64], threads: usize) {
    let q = each.len();
    if threads <= 1 || q <= 1 {
        for (k, s) in each.iter_mut().enumerate() {
            s.add(column(next, k, q));
        }
        return;
    }
    std::thread::scope(|scope| {
        for (k, s) in each.iter_mut().enumerate() {
            scope.spawn(move || s.add(column(next, k, q)));
        }
    });
}

/// Branches one thread takes at a time in dense projections.
const BRANCH_RUN: usize = 4096;

fn chunk_ranges(m: usize) -> Vec<(usize, usize)> {
    (0..m)
        .step_by(BRANCH_RUN)
        .map(|lo| (lo, (lo + BRANCH_RUN).min(m)))
        .collect()
}

fn sum_blocks(r_all: &mut [Vec<f64>], l_all: &mut [f64], parts: Vec<(Vec<Vec<f64>>, Vec<f64>)>) {
    for (r_part, l_part) in parts {
        for (rb, rp) in r_all.iter_mut().zip(r_part) {
            rb.iter_mut().zip(rp).for_each(|(a, b)| *a += b);
        }
        l_all.iter_mut().zip(l_part).for_each(|(a, b)| *a += b);
    }
}

/// Flows found so far, at right angles, what flux they drive, and their
/// frequency-independent resistance and inductance blocks.
struct Known {
    flows: Vec<Vec<f64>>,
    driven: Vec<Vec<f64>>,
    kinds: Vec<Option<Inner>>,
    link_kind: Vec<u16>,
    /// Per foil kind, flat `n × n` resistance matrix on `flows`.
    r_blocks: Vec<Vec<f64>>,
    /// Flat `n × n` unsymmetrized `flows[a] · driven[b]`.
    l_unsym: Vec<f64>,
}

impl Known {
    fn new(circuit: &Circuit) -> Self {
        let mut kinds: Vec<Option<Inner>> = Vec::new();
        let mut link_kind = Vec::with_capacity(circuit.links.len());
        for link in &circuit.links {
            let pos = kinds
                .iter()
                .position(|k| *k == link.skin)
                .unwrap_or_else(|| {
                    kinds.push(link.skin);
                    kinds.len() - 1
                });
            link_kind.push(pos as u16);
        }
        let r_blocks = vec![Vec::new(); kinds.len()];
        Self {
            flows: Vec::new(),
            driven: Vec::new(),
            kinds,
            link_kind,
            r_blocks,
            l_unsym: Vec::new(),
        }
    }

    /// Adds the parts of `fresh` not already spanned, computes their flux once,
    /// and updates the Gram blocks.
    fn extend(
        &mut self,
        circuit: &Circuit,
        fresh: Vec<Vec<f64>>,
        flux: &Flux,
        threads: usize,
    ) -> Result<(), String> {
        let added = apart_against(&self.flows, fresh);
        let k_new = added.len();
        if k_new == 0 {
            return Ok(());
        }
        let m = circuit.links.len();
        let mut packed = vec![0.0; m * k_new];
        for (c, f) in added.iter().enumerate() {
            for (l, &v) in f.iter().enumerate() {
                packed[l * k_new + c] = v;
            }
        }
        let driven_packed = flux.times(&packed, k_new)?;
        let mut added_driven = vec![vec![0.0; m]; k_new];
        for (l, row) in driven_packed.chunks_exact(k_new).enumerate() {
            for (dst, &v) in added_driven.iter_mut().zip(row) {
                dst[l] = v;
            }
        }
        let old = self.flows.len();
        self.flows.extend(added);
        self.driven.extend(added_driven);
        self.grow_blocks(circuit, old, threads);
        Ok(())
    }

    /// Fills the newly added rows and columns (`>= old`) of `r_blocks` and
    /// `l_unsym`.
    fn grow_blocks(&mut self, circuit: &Circuit, old: usize, threads: usize) {
        let (n, nk) = (self.flows.len(), self.kinds.len());
        let ranges = chunk_ranges(circuit.links.len());
        let parts = par_map_items(&ranges, threads, &|&(lo, hi)| {
            let mut r_part = vec![vec![0.0; n * n]; nk];
            let mut l_part = vec![0.0; n * n];
            for l in lo..hi {
                let r = circuit.links[l].r;
                let rb = &mut r_part[self.link_kind[l] as usize];
                for a in 0..n {
                    let ia = self.flows[a][l];
                    let b0 = if a < old { old } else { 0 };
                    for b in b0..n {
                        if b >= a {
                            rb[a * n + b] += r * ia * self.flows[b][l];
                        }
                        l_part[a * n + b] += ia * self.driven[b][l];
                    }
                }
            }
            (r_part, l_part)
        });
        let mut r_new = vec![vec![0.0; n * n]; nk];
        let mut l_new = vec![0.0; n * n];
        for a in 0..old {
            for b in 0..old {
                for k in 0..nk {
                    r_new[k][a * n + b] = self.r_blocks[k][a * old + b];
                }
                l_new[a * n + b] = self.l_unsym[a * old + b];
            }
        }
        sum_blocks(&mut r_new, &mut l_new, parts);
        for rb in &mut r_new {
            for a in 0..n {
                for b in a + 1..n {
                    rb[b * n + a] = rb[a * n + b];
                }
            }
        }
        self.r_blocks = r_new;
        self.l_unsym = l_new;
    }

    fn system_at(&self, factors: &[Complex64], w: f64, size: usize) -> CMatrix {
        let n = self.flows.len();
        CMatrix::from_fn(size, |x, y| {
            if x >= n || y >= n {
                return Complex64::new(f64::from(u8::from(x == y)), 0.0);
            }
            let r: Complex64 = factors
                .iter()
                .zip(&self.r_blocks)
                .map(|(f, rb)| f * rb[x * n + y])
                .sum();
            r + Complex64::new(0.0, w * self.l_unsym[x * n + y])
        })
    }

    /// The best answer to `side` among these flows, `q` patterns; what it
    /// answers is taken off `side`.
    fn best(
        &self,
        (circuit, w): (&Circuit, f64),
        side: &mut [Complex64],
        q: usize,
        threads: usize,
    ) -> Result<Vec<Complex64>, String> {
        let n = self.flows.len();
        let mut out = vec![ZERO; side.len()];
        if n == 0 {
            return Ok(out);
        }
        let factors: Vec<Complex64> = self
            .kinds
            .iter()
            .map(|k| k.map_or(Complex64::new(1.0, 0.0), |k| k.factor(w)))
            .collect();
        let size = n.max(q);
        let a = self.system_at(&factors, w, size);
        let ranges = chunk_ranges(circuit.links.len());
        let b_parts = par_map_items(&ranges, threads, &|&(lo, hi)| {
            let mut part = vec![ZERO; n * q];
            for l in lo..hi {
                let s = &side[l * q..(l + 1) * q];
                for x in 0..n {
                    let ix = self.flows[x][l];
                    let row = &mut part[x * q..(x + 1) * q];
                    row.iter_mut().zip(s).for_each(|(r, v)| *r += v * ix);
                }
            }
            part
        });
        let mut b_sum = vec![ZERO; n * q];
        for part in b_parts {
            b_sum.iter_mut().zip(part).for_each(|(t, v)| *t += v);
        }
        let b = CMatrix::from_fn(size, |x, k| {
            if x < n && k < q {
                b_sum[x * q + k]
            } else {
                ZERO
            }
        });
        let c = a.solve(&b).map_err(text)?;
        let c_flat: Vec<Complex64> = (0..n * q).map(|idx| c.get(idx / q, idx % q)).collect();
        let updated = par_map_items(&ranges, threads, &|&(lo, hi)| {
            self.apply_weights(circuit, (&factors, &c_flat, w, q), (lo, hi))
        });
        for ((lo, hi), (oc, sc)) in ranges.iter().zip(updated) {
            out[lo * q..hi * q].copy_from_slice(&oc);
            side[lo * q..hi * q]
                .iter_mut()
                .zip(sc)
                .for_each(|(s, v)| *s -= v);
        }
        Ok(out)
    }

    fn apply_weights(
        &self,
        circuit: &Circuit,
        (factors, c_flat, w, q): (&[Complex64], &[Complex64], f64, usize),
        (lo, hi): (usize, usize),
    ) -> (Vec<Complex64>, Vec<Complex64>) {
        let mut out_chunk = vec![ZERO; (hi - lo) * q];
        let mut sub_chunk = vec![ZERO; (hi - lo) * q];
        for l in lo..hi {
            let z = factors[self.link_kind[l] as usize] * circuit.links[l].r;
            let off = (l - lo) * q;
            for x in 0..self.flows.len() {
                let ix = self.flows[x][l];
                let vx = z * ix + Complex64::new(0.0, w * self.driven[x][l]);
                let cx = &c_flat[x * q..(x + 1) * q];
                for k in 0..q {
                    out_chunk[off + k] += cx[k] * ix;
                    sub_chunk[off + k] += cx[k] * vx;
                }
            }
        }
        (out_chunk, sub_chunk)
    }

    /// Assembles the full `(steady + flows)` resistance and inductance matrices
    /// reusing the already-computed flux and `flows × flows` blocks.
    fn assemble(
        &self,
        circuit: &Circuit,
        (steady, steady_flux, p): (&[f64], &[f64], usize),
        threads: usize,
    ) -> (Vec<(Option<Inner>, Vec<f64>)>, Vec<f64>, usize) {
        let (nf, nk) = (self.flows.len(), self.kinds.len());
        let width = p + nf;
        let ranges = chunk_ranges(circuit.links.len());
        let parts = par_map_items(&ranges, threads, &|&(lo, hi)| {
            let mut r_part = vec![vec![0.0; width * width]; nk];
            let mut l_part = vec![0.0; width * width];
            for l in lo..hi {
                let r = circuit.links[l].r;
                let rb = &mut r_part[self.link_kind[l] as usize];
                let si = &steady[l * p..(l + 1) * p];
                let sv = &steady_flux[l * p..(l + 1) * p];
                for a in 0..p {
                    for b in a..p {
                        rb[a * width + b] += r * si[a] * si[b];
                        l_part[a * width + b] += 0.5 * (si[a] * sv[b] + si[b] * sv[a]);
                    }
                    for b in 0..nf {
                        let (fb, fv) = (self.flows[b][l], self.driven[b][l]);
                        rb[a * width + (p + b)] += r * si[a] * fb;
                        l_part[a * width + (p + b)] += 0.5 * (si[a] * fv + fb * sv[a]);
                    }
                }
            }
            (r_part, l_part)
        });
        let mut r_all = vec![vec![0.0; width * width]; nk];
        let mut l_all = vec![0.0; width * width];
        sum_blocks(&mut r_all, &mut l_all, parts);
        for a in 0..nf {
            for b in 0..nf {
                for k in 0..nk {
                    r_all[k][(p + a) * width + (p + b)] = self.r_blocks[k][a * nf + b];
                }
                l_all[(p + a) * width + (p + b)] =
                    0.5 * (self.l_unsym[a * nf + b] + self.l_unsym[b * nf + a]);
            }
        }
        for a in 0..p {
            for b in a + 1..width {
                for rb in &mut r_all {
                    rb[b * width + a] = rb[a * width + b];
                }
                l_all[b * width + a] = l_all[a * width + b];
            }
        }
        let resistance = self.kinds.iter().copied().zip(r_all).collect();
        (resistance, l_all, width)
    }
}

fn column(x: &[Complex64], k: usize, q: usize) -> Vec<Complex64> {
    x.iter().skip(k).step_by(q).copied().collect()
}

/// GMRES of one right-hand side.
struct Steps {
    basis: Vec<Vec<Complex64>>,
    /// Columns of the triangle the rotations make.
    upper: Vec<Vec<Complex64>>,
    turns: Vec<(f64, Complex64)>,
    side: Vec<Complex64>,
    /// The residual over the whole answer's first one, `size`.
    left: f64,
    size: f64,
}

impl Steps {
    /// For a residual `first` where the whole answer's was `whole`.
    fn new(mut first: Vec<Complex64>, whole: f64) -> Self {
        let size = norm(&first);
        if size > 0.0 {
            first.iter_mut().for_each(|v| *v /= size);
        }
        Self {
            basis: vec![first],
            upper: Vec::new(),
            turns: Vec::new(),
            side: vec![Complex64::new(size, 0.0)],
            left: if size > 0.0 { size / whole } else { 0.0 },
            size: whole,
        }
    }

    fn add(&mut self, mut v: Vec<Complex64>) {
        if self.left == 0.0 {
            // solved: the others go on
            self.basis.push(v);
            return;
        }
        let k = self.upper.len();
        let mut h = vec![ZERO; k + 2];
        for _ in 0..2 {
            for (h, b) in h.iter_mut().zip(&self.basis) {
                let d: Complex64 = b.iter().zip(&v).map(|(b, v)| b.conj() * v).sum();
                v.iter_mut().zip(b).for_each(|(v, b)| *v -= d * b);
                *h += d;
            }
        }
        let long = norm(&v);
        h[k + 1] = Complex64::new(long, 0.0);
        for (j, (c, s)) in self.turns.iter().enumerate() {
            let (a, b) = (h[j], h[j + 1]);
            h[j] = a * c + s * b;
            h[j + 1] = -s.conj() * a + b * c;
        }
        // the turn that takes the last entry away
        let (a, b) = (h[k], h[k + 1]);
        let r = a.norm().hypot(b.norm());
        let (c, s) = if a.norm() > 0.0 {
            (a.norm() / r, a / a.norm() * b.conj() / r)
        } else {
            (0.0, Complex64::new(1.0, 0.0))
        };
        h[k] = a * c + s * b;
        h.pop();
        self.turns.push((c, s));
        let g = self.side[k];
        self.side[k] = g * c;
        self.side.push(-s.conj() * g);
        self.upper.push(h);
        self.left = self.side[k + 1].norm() / self.size;
        if long > 1e-14 * self.size.max(f64::MIN_POSITIVE) && long > 0.0 {
            v.iter_mut().for_each(|v| *v /= long);
        } else {
            self.left = 0.0;
        }
        self.basis.push(v);
    }

    fn answer(&self) -> Vec<Complex64> {
        let m = self.upper.len();
        let mut y = self.side[..m].to_vec();
        for i in (0..m).rev() {
            for j in i + 1..m {
                let d = self.upper[j][i] * y[j];
                y[i] -= d;
            }
            y[i] /= self.upper[i][i];
        }
        let mut x = vec![ZERO; self.basis[0].len()];
        for (b, y) in self.basis.iter().zip(&y) {
            x.iter_mut().zip(b).for_each(|(x, b)| *x += y * b);
        }
        x
    }
}

fn norm(v: &[Complex64]) -> f64 {
    v.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// The parts of `fresh` at right angles to `existing` and to each other, of
/// length one, without those told already.
fn apart_against(existing: &[Vec<f64>], fresh: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    for mut f in fresh {
        let whole = dot(&f, &f).sqrt();
        for _ in 0..2 {
            for o in existing.iter().chain(&out) {
                let d = dot(o, &f);
                f.iter_mut().zip(o).for_each(|(f, o)| *f -= d * o);
            }
        }
        let left = dot(&f, &f).sqrt();
        if left > NOISE * whole && whole > 0.0 {
            f.iter_mut().for_each(|v| *v /= left);
            out.push(f);
        }
    }
    out
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use peec_loop::kernel::{Axis, Bar, Element};
    use peec_loop::multiport::Skin;

    /// A strip above another, `n` cells long and `m` wide, joined at the far
    /// end; the part at the near one.
    fn hairpin(n: usize, m: usize) -> Result<Circuit, String> {
        let (d, h) = (0.5e-3, 0.2e-3);
        let at = |s: usize, i: usize, j: usize| s * n * m + i * m + j;
        let hubs = [2 * n * m, 2 * n * m + 1];
        let foil = Inner {
            skin: Skin::sheet(35e-6, 0.5e-3),
            counted: 0.5,
        };
        let mut links = Vec::new();
        let bar = |lo: [f64; 3], hi: [f64; 3], axis| -> Result<Option<Element>, String> {
            Ok(Some(Bar::new(lo, hi, axis).map_err(text)?.into()))
        };
        for s in 0..2 {
            let z = -h * s as f64;
            for i in 0..n {
                for j in 0..m {
                    let (x, y) = (i as f64 * d, j as f64 * d);
                    if i + 1 < n {
                        links.push(Link {
                            a: at(s, i, j),
                            b: at(s, i + 1, j),
                            r: 0.5e-3,
                            element: bar([x, y, z], [x + d, y + d, z], Axis::X)?,
                            skin: Some(foil),
                        });
                    }
                    if j + 1 < m {
                        links.push(Link {
                            a: at(s, i, j),
                            b: at(s, i, j + 1),
                            r: 0.5e-3,
                            element: bar(
                                [x - 0.5 * d, y + 0.5 * d, z],
                                [x + 0.5 * d, y + 1.5 * d, z],
                                Axis::Y,
                            )?,
                            skin: Some(foil),
                        });
                    }
                }
            }
        }
        for j in 0..m {
            for (a, b) in [(hubs[0], at(0, 0, j)), (at(1, 0, j), hubs[1])] {
                links.push(Link {
                    a,
                    b,
                    r: 1e-6,
                    element: None,
                    skin: None,
                });
            }
        }
        // the far end is a second part's: both nets stay apart
        let far = [2 * n * m + 2, 2 * n * m + 3];
        for j in 0..m {
            for (a, b) in [(far[0], at(0, n - 1, j)), (at(1, n - 1, j), far[1])] {
                links.push(Link {
                    a,
                    b,
                    r: 1e-6,
                    element: None,
                    skin: None,
                });
            }
        }
        let nodes = 2 * n * m + 4;
        let mut area = vec![d * d; nodes];
        area[2 * n * m..].fill(0.0);
        Ok(Circuit {
            links,
            nodes,
            parts: vec![hubs, far],
            area,
            facing: Vec::new(),
            thickest: 35e-6,
        })
    }

    /// Loop between the two parts from every pair of branches, solved in full.
    fn whole(c: &Circuit, w: f64) -> Result<Complex64, String> {
        let m = c.links.len();
        let n = c.nodes - 1;
        // branches, then the potentials of all nodes but the last; the two
        // nets are tied at the far part
        let tie = |x: usize| if x == c.parts[1][1] { c.parts[1][0] } else { x };
        let size = m + n;
        let mut l = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..m {
                if let (Some(p), Some(q)) = (&c.links[a].element, &c.links[b].element) {
                    let v = peec_loop::kernel::evaluate(p, q).map_err(text)?;
                    l[a * m + b] = v.value;
                }
            }
        }
        let end = |k: usize| (tie(c.links[k].a), tie(c.links[k].b));
        let a = CMatrix::from_fn(size, |i, j| match (i < m, j < m) {
            (true, true) => {
                let own = if i == j { alone(&c.links[i], w) } else { ZERO };
                own + Complex64::new(0.0, w * l[i * m + j])
            }
            (true, false) | (false, true) => {
                let (k, x) = if i < m { (i, j - m) } else { (j, i - m) };
                let (p, q) = end(k);
                let v = f64::from(u8::from(q == x)) - f64::from(u8::from(p == x));
                Complex64::new(v, 0.0)
            }
            // nothing hangs on the node that is tied away, nor on the ground
            _ => {
                let alone = i == j && (i - m == c.parts[1][1] || i - m == c.parts[0][1]);
                Complex64::new(f64::from(u8::from(alone)), 0.0)
            }
        });
        // the first part's second hub is the ground: drop its equation
        let ground = m + c.parts[0][1];
        let a = CMatrix::from_fn(size, |i, j| {
            if (i == ground) != (j == ground) {
                ZERO
            } else if i == ground {
                Complex64::new(1.0, 0.0)
            } else {
                a.get(i, j)
            }
        });
        let into = CMatrix::from_fn(size, |i, j| {
            let here = j == 0 && i == m + c.parts[0][0];
            Complex64::new(if here { -1.0 } else { 0.0 }, 0.0)
        });
        let x = a.solve(&into).map_err(text)?;
        Ok(x.get(m + c.parts[0][0], 0))
    }

    #[test]
    fn a_few_flows_tell_every_frequency() -> Result<(), String> {
        let c = hairpin(9, 4)?;
        let top = 2e7;
        let slow = Slow::new(&c, top, 2)?;
        for w in [1e3, 3e4, 1e5, 4e5, 1e6, 3e6, 1e7, 2e7] {
            let z = slow.at(w)?;
            let loops = z.get(0, 0) + z.get(1, 1) - z.get(0, 1) - z.get(1, 0);
            let full = whole(&c, w)?;
            assert!(
                (loops.re / full.re - 1.0).abs() < 0.01 && (loops.im / full.im - 1.0).abs() < 0.01,
                "at {w:e}: {loops} for {full}"
            );
        }
        Ok(())
    }
}
