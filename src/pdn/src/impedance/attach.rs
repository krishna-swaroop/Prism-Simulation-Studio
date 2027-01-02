//! Parts attached to a port matrix at one frequency.
//!
//! With observed ports `K` (driven, read) and loaded sites `L` (each ended
//! by its part's impedance `Z_T`, a part from the site to the reference),
//!
//! ```text
//! W  = (Z_LL + diag Z_T)⁻¹
//! Z′ = Z_KK − Z_KL W Z_LK
//! ```
//!
//! which is exact for linear parts. The current into the parts for a unit
//! current into observed port `k` is column `k` of `X = W Z_LK`. Removing
//! part `j` (leaving its site open) is a rank-one downdate of `W`:
//! `Z′(−j) = Z′ + u_j x_jᵀ / W_jj`, with `u = Z_KL W` and `x_j` row `j` of
//! `X`.
//!
//! A regulator may answer the voltage at another port than its own, where it
//! senses: its row in `Z_LL` and `Z_LK` is then that port's.
//!
//! A rail off its parts floats: at low frequency all its ports share the
//! voltage of its small capacitance, megohms in every entry of `Z`, and tell
//! the milliohms between them in the last digits. Written as above, those
//! digits are lost in the products. So each port that shares such a voltage
//! is taken as its difference to one site of its rail, the base (the one with
//! the part of the lowest impedance). Subtracting a loaded site's row and
//! column from another's leaves `Z′` as it is, and the common voltage then
//! stands in the base's own entry alone.

use faer::Mat;
use faer::linalg::solvers::Solve;
use sim_numerics::Complex64;

/// A port is taken against a base when it is nearer to it than this part of
/// its own impedance. Any value gives the same answer but for rounding.
const SHARED: f64 = 0.5;

/// The loaded matrix at one frequency, with what per-part results need.
#[derive(Clone, Debug)]
pub struct Attached {
    /// Observed ports.
    pub k: usize,
    /// Loaded sites.
    pub l: usize,
    /// `K × K` loaded impedance, row-major.
    pub z: Vec<Complex64>,
    /// `L × K`: currents into the parts per unit current at each observed port.
    x: Vec<Complex64>,
    /// `K × L`: `Z_KL W`.
    u: Vec<Complex64>,
    /// Diagonal of `W`.
    w_diag: Vec<Complex64>,
}

fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}

/// Where a part sits: the port its current goes into, and the one whose
/// voltage it answers, which for a regulator with remote sense is another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seat {
    pub port: usize,
    pub sense: usize,
}

impl From<usize> for Seat {
    fn from(port: usize) -> Self {
        Self { port, sense: port }
    }
}

/// The sites (first) and observed ports of one attachment.
struct Ports<'a> {
    z: &'a [Complex64],
    p: usize,
    /// Every site, then every observed port.
    at: Vec<Seat>,
    zt: &'a [Complex64],
    /// The site each one is taken against.
    base: Vec<Option<usize>>,
}

impl<'a> Ports<'a> {
    fn new(
        z: &'a [Complex64],
        p: usize,
        (obs, sites): (&[usize], &[Seat]),
        zt: &'a [Complex64],
    ) -> Self {
        let mut out = Self {
            z,
            p,
            at: sites
                .iter()
                .copied()
                .chain(obs.iter().map(|&o| o.into()))
                .collect(),
            zt,
            base: vec![None; sites.len() + obs.len()],
        };
        let mut order: Vec<usize> = (0..sites.len()).collect();
        order.sort_by(|&a, &b| zt[a].norm().total_cmp(&zt[b].norm()));
        let mut bases: Vec<usize> = Vec::new();
        for i in order.into_iter().chain(sites.len()..out.at.len()) {
            out.base[i] = bases.iter().copied().find(|&b| out.shares(i, b));
            if out.base[i].is_none() && i < sites.len() {
                bases.push(i);
            }
        }
        out
    }

    fn raw(&self, i: usize, j: usize) -> Complex64 {
        self.z[self.at[i].sense * self.p + self.at[j].port]
    }

    fn shares(&self, i: usize, b: usize) -> bool {
        let own = self.raw(i, i);
        (own - self.raw(i, b)).norm() < SHARED * own.norm()
    }

    /// Row `i` at column `j`, less its base's.
    fn row(&self, i: usize, j: usize) -> Complex64 {
        self.base[i].map_or(self.raw(i, j), |b| self.raw(i, j) - self.raw(b, j))
    }

    /// The part at `i`, if `i` is a site and `j` the same one.
    fn part(&self, i: usize, j: usize) -> Complex64 {
        if i == j {
            self.zt.get(i).copied().unwrap_or_else(zero)
        } else {
            zero()
        }
    }

    /// The entry of `Z + diag Z_T` with both rows and columns taken against
    /// their bases.
    fn entry(&self, i: usize, j: usize) -> Complex64 {
        let (a, b) = (self.base[i], self.base[j]);
        let board = b.map_or(self.row(i, j), |b| self.row(i, j) - self.row(i, b));
        let own = self.part(i, j);
        let row = a.map_or_else(zero, |a| self.part(a, j));
        let column = b.map_or_else(zero, |b| self.part(i, b));
        let both = a.zip(b).map_or_else(zero, |(a, b)| self.part(a, b));
        board + (own - row - column + both)
    }

    /// Turns the inverse and currents of the differences between `l` sites
    /// into those of the sites: a base carries what its ports gave up.
    fn undo(
        &self,
        l: usize,
        (w, x, u): (
            &mut Mat<Complex64>,
            &mut Mat<Complex64>,
            &mut Mat<Complex64>,
        ),
    ) {
        let bases = |range: std::ops::Range<usize>| {
            let of = &self.base[range];
            of.iter().enumerate().filter_map(|(i, b)| b.map(|b| (i, b)))
        };
        for (i, b) in bases(0..l) {
            for c in 0..x.ncols() {
                let (from_x, from_u) = (x[(i, c)], u[(c, i)]);
                x[(b, c)] -= from_x;
                u[(c, b)] -= from_u;
            }
            for c in 0..l {
                let from = w[(i, c)];
                w[(b, c)] -= from;
            }
            for c in 0..l {
                let from = w[(c, i)];
                w[(c, b)] -= from;
            }
        }
        for (c, b) in bases(l..self.base.len()) {
            x[(b, c)] += Complex64::new(1.0, 0.0);
            u[(c, b)] += Complex64::new(1.0, 0.0);
        }
    }
}

/// Attaches `zt[i]` at site `sites[i]` of the `p × p` matrix `z`, observing
/// `obs`. A site may also be observed.
///
/// # Errors
/// An index out of range, `zt` unlike `sites` in length, or a loaded
/// system that is singular.
pub fn attach(
    z: &[Complex64],
    p: usize,
    obs: &[usize],
    sites: &[impl Into<Seat> + Copy],
    zt: &[Complex64],
) -> Result<Attached, String> {
    let sites: Vec<Seat> = sites.iter().map(|&s| s.into()).collect();
    let beyond = |s: &Seat| s.port >= p || s.sense >= p;
    if z.len() != p * p
        || zt.len() != sites.len()
        || obs.iter().any(|&i| i >= p)
        || sites.iter().any(beyond)
    {
        return Err("attach: index or size out of range".into());
    }
    let (k, l) = (obs.len(), sites.len());
    let ports = Ports::new(z, p, (obs, &sites), zt);
    let block = |rows: usize, r0: usize, cols: usize, c0: usize| {
        Mat::<Complex64>::from_fn(rows, cols, |i, j| ports.entry(r0 + i, c0 + j))
    };
    let mut out = Attached {
        k,
        l,
        z: flat(&block(k, l, k, l)),
        x: Vec::new(),
        u: Vec::new(),
        w_diag: Vec::new(),
    };
    if l == 0 {
        return Ok(out);
    }
    let (zlk, zkl) = (block(l, 0, k, l), block(k, l, l, 0));
    let mut w = block(l, 0, l, 0)
        .partial_piv_lu()
        .solve(Mat::<Complex64>::identity(l, l));
    let mut x = &w * &zlk;
    let mut u = &zkl * &w;
    let taken = &zkl * &x;
    for (n, z) in out.z.iter_mut().enumerate() {
        *z -= taken[(n / k, n % k)];
    }
    ports.undo(l, (&mut w, &mut x, &mut u));
    (out.x, out.u) = (flat(&x), flat(&u));
    out.w_diag = (0..l).map(|i| w[(i, i)]).collect();
    if out
        .z
        .iter()
        .chain(&out.w_diag)
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err("attach: the loaded system is singular".into());
    }
    Ok(out)
}

/// Row-major entries.
fn flat(a: &Mat<Complex64>) -> Vec<Complex64> {
    (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| a[(i, j)]))
        .collect()
}

impl Attached {
    /// The loaded `K × K` matrix with part `j` removed (its site left open).
    #[must_use]
    pub fn without(&self, j: usize) -> Vec<Complex64> {
        let (k, l) = (self.k, self.l);
        let d = self.w_diag[j];
        let mut z = self.z.clone();
        for a in 0..k {
            for b in 0..k {
                z[a * k + b] += self.u[a * l + j] * self.x[j * k + b] / d;
            }
        }
        z
    }

    /// Currents into the parts (A, site order) for 1 A into observed port `col`.
    #[must_use]
    pub fn part_currents(&self, col: usize) -> Vec<Complex64> {
        (0..self.l).map(|i| self.x[i * self.k + col]).collect()
    }

    /// Exact rank-1 Woodbury update of self-impedance `Z'_{port,port}` when
    /// site `j`'s termination impedance changes by `dz`.
    #[must_use]
    pub fn self_with_delta(&self, port: usize, j: usize, dz: Complex64) -> Complex64 {
        let base = self.z[port * self.k + port];
        if dz == zero() {
            return base;
        }
        let denom = Complex64::new(1.0, 0.0) + dz * self.w_diag[j];
        let num = dz * self.u[port * self.l + j] * self.x[j * self.k + port];
        base + num / denom
    }

    /// Exact first-order sensitivity `∂Z'_{port,port} / ∂Z_{T,j} = u_{port,j} x_{j,port}`.
    #[must_use]
    pub fn sensitivity(&self, port: usize, j: usize) -> Complex64 {
        self.u[port * self.l + j] * self.x[j * self.k + port]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// A small symmetric, passive-looking port matrix.
    fn board(p: usize) -> Vec<Complex64> {
        (0..p * p)
            .map(|n| {
                let (i, j) = (n / p, n % p);
                let d = (i as f64 - j as f64).abs();
                c(
                    1e-3 / (1.0 + d),
                    0.2 / (1.0 + d) + if i == j { 0.05 } else { 0.0 },
                )
            })
            .collect()
    }

    #[test]
    fn one_site_matches_the_closed_form() {
        let z = board(2);
        let t = c(0.01, -0.3);
        let a = attach(&z, 2, &[0], &[1], &[t]).unwrap();
        let exact = z[0] - z[1] * z[2] / (z[3] + t);
        assert!((a.z[0] - exact).norm() < 1e-14);
        // the part's current for 1 A in: Z_LK / (Z_LL + Z_T)
        let i = a.part_currents(0)[0];
        assert!((i - z[2] / (z[3] + t)).norm() < 1e-14);
    }

    #[test]
    fn leave_one_out_equals_a_full_attach_without_the_part() {
        let p = 6;
        let z = board(p);
        let sites = [1, 2, 3, 4, 5];
        let zt: Vec<Complex64> = (0..5)
            .map(|i| c(0.005 * (i as f64 + 1.0), -0.1 * i as f64))
            .collect();
        let obs = [0, 3];
        let a = attach(&z, p, &obs, &sites, &zt).unwrap();
        for j in 0..sites.len() {
            let keep: Vec<usize> = (0..sites.len()).filter(|&i| i != j).collect();
            let s: Vec<usize> = keep.iter().map(|&i| sites[i]).collect();
            let t: Vec<Complex64> = keep.iter().map(|&i| zt[i]).collect();
            let full = attach(&z, p, &obs, &s, &t).unwrap();
            let down = a.without(j);
            for (x, y) in down.iter().zip(&full.z) {
                assert!((x - y).norm() <= 1e-9 * y.norm(), "{j} {x} {y}");
            }
        }
    }

    /// Four ports milliohms apart on a rail that floats at `float`.
    fn rail(float: Complex64) -> Vec<Complex64> {
        let path = [0.0f64, 1e-3, 2.5e-3, 4e-3];
        (0..16)
            .map(|n| float + c(1.0, 1e-3) * path[n / 4].min(path[n % 4]))
            .collect()
    }

    /// A regulator and two capacitors as they are at 100 Hz.
    const PARTS: [Complex64; 3] = [
        Complex64::new(2e-3, 1e-6),
        Complex64::new(0.01, -1.6e4),
        Complex64::new(0.005, -160.0),
    ];

    #[test]
    fn a_floating_rail_keeps_its_milliohms() {
        // 3.5 pF at 100 Hz against 1.6 nF: the regulator holds the rail, so
        // the answers are the same but for the two stored matrices' own
        // rounding, 6e-8 ohm at most
        let at = |z: &[Complex64]| attach(z, 4, &[0, 3], &[1, 2, 3], &PARTS).unwrap();
        let (low, high) = (at(&rail(c(3.5e5, -4.5e8))), at(&rail(c(0.0, -1e6))));
        for (a, b) in low.z.iter().zip(&high.z) {
            assert!((a - b).norm() < 3e-7, "{a} {b}");
        }
        for col in 0..2 {
            let sum: Complex64 = low.part_currents(col).iter().sum();
            assert!((sum - c(1.0, 0.0)).norm() < 1e-9, "{sum}");
        }
    }

    #[test]
    fn a_capacitor_leaves_a_floating_rail_as_if_never_there() {
        let (z, sites) = (rail(c(0.0, -1e6)), [1, 2, 3]);
        let all = attach(&z, 4, &[0, 3], &sites, &PARTS).unwrap();
        for j in 0..3 {
            let keep: Vec<usize> = (0..3).filter(|&i| i != j).collect();
            let (s, t): (Vec<usize>, Vec<Complex64>) =
                keep.iter().map(|&i| (sites[i], PARTS[i])).unzip();
            let without = attach(&z, 4, &[0, 3], &s, &t).unwrap();
            for (a, b) in all.without(j).iter().zip(&without.z) {
                assert!((a - b).norm() < 1e-6 * b.norm(), "{j}: {a} {b}");
            }
        }
    }

    /// A regulator holds the voltage where it senses, whatever the copper
    /// from it drops, and by the closed form for one part.
    #[test]
    fn a_regulator_holds_the_port_it_senses() {
        let z = board(4);
        let seat = Seat { port: 1, sense: 2 };
        let t = c(0.01, 0.02);
        let a = attach(&z, 4, &[0, 2, 3], &[seat], &[t]).unwrap();
        let at = |i: usize, j: usize| z[i * 4 + j];
        for (n, got) in a.z.iter().enumerate() {
            let (i, j) = ([0, 2, 3][n / 3], [0, 2, 3][n % 3]);
            let exact = at(i, j) - at(i, 1) * at(2, j) / (at(2, 1) + t);
            assert!((got - exact).norm() < 1e-13, "{i} {j}");
        }
        let stiff = attach(&z, 4, &[2], &[seat], &[zero()]).unwrap();
        assert!(stiff.z[0].norm() < 1e-13);
        // beside a capacitor on a floating rail, and with it gone again
        let (z, sites) = (rail(c(0.0, -1e6)), [Seat { port: 1, sense: 3 }, 2.into()]);
        let zt = [PARTS[0], PARTS[1]];
        let both = attach(&z, 4, &[0, 3], &sites, &zt).unwrap();
        let alone = attach(&z, 4, &[0, 3], &sites[..1], &zt[..1]).unwrap();
        for (a, b) in both.without(1).iter().zip(&alone.z) {
            assert!((a - b).norm() < 1e-8, "{a} {b}");
        }
    }

    #[test]
    fn no_sites_is_the_bare_matrix_and_bad_indices_are_refused() {
        let z = board(3);
        let a = attach(&z, 3, &[0, 2], &[0; 0], &[]).unwrap();
        assert_eq!(a.z, vec![z[0], z[2], z[6], z[8]]);
        assert!(attach(&z, 3, &[3], &[0; 0], &[]).is_err());
        assert!(attach(&z, 3, &[0], &[1], &[]).is_err());
    }

    #[test]
    fn a_short_at_an_observed_site_reads_zero() {
        let z = board(3);
        let a = attach(&z, 3, &[1], &[1], &[zero()]).unwrap();
        assert!(a.z[0].norm() < 1e-12);
    }

    #[test]
    fn self_with_delta_matches_full_attach_and_sensitivity_matches_fd() {
        let (z, sites) = (rail(c(0.0, -1e6)), [Seat { port: 1, sense: 3 }, 2.into()]);
        let zt = [PARTS[0], PARTS[1]];
        let base = attach(&z, 4, &[0, 3], &sites, &zt).unwrap();
        let deltas = [c(0.003, -0.01), c(-0.002, 4000.0)];
        for j in 0..2 {
            let mut next = zt;
            next[j] += deltas[j];
            let full = attach(&z, 4, &[0, 3], &sites, &next).unwrap();
            for obs in 0..2 {
                let fast = base.self_with_delta(obs, j, deltas[j]);
                let exact = full.z[obs * 2 + obs];
                assert!((fast - exact).norm() < 1e-6 * exact.norm().max(1e-6));
            }
            let eps = c(1e-6, 0.0);
            let mut plus = zt;
            let mut minus = zt;
            plus[j] += eps;
            minus[j] -= eps;
            let zp = attach(&z, 4, &[0, 3], &sites, &plus).unwrap();
            let zm = attach(&z, 4, &[0, 3], &sites, &minus).unwrap();
            let fd = (zp.z[0] - zm.z[0]) / (2.0 * eps);
            let sens = base.sensitivity(0, j);
            assert!((sens - fd).norm() < 1e-5 * sens.norm().max(1e-9));
        }
    }
}
