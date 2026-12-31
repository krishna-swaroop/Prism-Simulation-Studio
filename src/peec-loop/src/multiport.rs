//! A network seen from ports that may be the only thing joining its
//! conductors.
//!
//! A hot loop's rail and return meet only inside parts: the switches and
//! the capacitors. Each of those is a port, and the loop basis runs through
//! ports as it runs through copper. One dense factorisation per frequency
//! gives the short-circuit admittance matrix `Y` between all of them
//! ([`Solved`]); what stands on each port (a source, a part, nothing) is
//! put in afterwards ([`Solved::terminate`]), so removing a capacitor or
//! adding a via costs a solve of a few unknowns, and is exact.
//!
//! # Skin effect
//!
//! A sheet stands at the face its current runs on, the one towards its
//! return ([`crate::dcmesh::faces`]). Its own impedance per square is then
//! that of a plate carrying current on one face, `Rs x coth x` with `x^2 =
//! j w mu0 t / Rs` (`Rs` the DC sheet resistance, `t` the thickness). Two
//! plates a gap `d` apart have `mu0 (d + 2 t / 3)` per square at DC and
//! `mu0 d` at high frequency, both exact.

use crate::kernel::MU0;
use crate::network::{self, Loop, Network, NetworkError};
use faer::Mat;
use faer::linalg::solvers::Solve;
use sim_numerics::Complex64;

/// "DC" is solved here (Hz): resistance alone sets the current, and the
/// inductance is that of the DC current distribution.
pub const DC_HZ: f64 = 1.0;
/// Conductance across a port left open (S): keeps an island that only open
/// ports reach from having an undefined voltage.
const OPEN_S: f64 = 1e-9;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const J: Complex64 = Complex64::new(0.0, 1.0);

/// How a branch's series impedance rises with frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skin {
    /// `mu0 sigma t^2` (s).
    tau: f64,
}

impl Skin {
    /// Copper of thickness `t` (m) and sheet resistance `rs` (Ω/sq).
    #[must_use]
    pub fn sheet(t: f64, rs: f64) -> Self {
        Self { tau: MU0 * t / rs }
    }

    /// A barrel's plating of thickness `t` (m) and resistivity `rho` (Ω m).
    /// The tube's inductance is already that of current on its outside.
    #[must_use]
    pub fn wall(t: f64, rho: f64) -> Self {
        Self {
            tau: MU0 * t * t / rho,
        }
    }

    /// `mu0 sigma t^2` (s).
    #[must_use]
    pub fn tau(&self) -> f64 {
        self.tau
    }

    /// The branch's series impedance over its DC resistance at `w` (rad/s).
    #[must_use]
    pub fn factor(&self, w: f64) -> Complex64 {
        let x2 = J * (w * self.tau);
        let x = x2.sqrt();
        if x.norm() < 1e-3 {
            ONE + x2 / 3.0
        } else {
            let e = (-2.0 * x).exp();
            x * (ONE + e) / (ONE - e)
        }
    }
}

/// A network prepared for sweeping from its ports.
#[derive(Clone, Debug)]
pub struct Multiport {
    /// `M L_p Mᵀ` (H), loops × loops, row-major.
    l: Vec<f64>,
    /// Loops over conductor branches, then ports.
    loops: Vec<Loop>,
    r: Vec<f64>,
    skins: Vec<Option<Skin>>,
    ports: usize,
}

/// One frequency's answer.
#[derive(Clone, Debug)]
pub struct Solved {
    /// The frequency asked for (Hz); 0 is solved at [`DC_HZ`].
    pub f_hz: f64,
    /// Short-circuit admittance (S), ports × ports, row-major.
    y: Vec<Complex64>,
    ports: usize,
    /// Loop currents per port voltage, loops × ports, column-major.
    x: Vec<Complex64>,
}

/// What stands on a port.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Termination {
    /// An ideal source (V), driving current into the port's plus node.
    Source(Complex64),
    /// An impedance (Ω); zero is a short.
    Load(Complex64),
    Open,
}

/// Port voltages and currents; a current enters the copper at the port's
/// plus node.
#[derive(Clone, Debug, PartialEq)]
pub struct Terminated {
    pub v: Vec<Complex64>,
    pub i: Vec<Complex64>,
}

impl Multiport {
    /// Loop basis and loop matrices of `net`, whose ports may join
    /// conductors nothing else joins. `skins` is per branch.
    ///
    /// # Errors
    /// A node out of range or a kernel failure.
    pub fn prepare(net: &Network, skins: &[Option<Skin>]) -> Result<Self, NetworkError> {
        let bad = |n: &[usize; 2]| n.iter().any(|&n| n >= net.nodes);
        if let Some(b) = net.branches.iter().position(|b| bad(&b.nodes)) {
            return Err(NetworkError::Node(b));
        }
        if let Some(p) = net.ports.iter().position(bad) {
            return Err(NetworkError::Open(p));
        }
        let n = net.branches.len();
        let mut edges: Vec<[usize; 2]> = net.branches.iter().map(|b| b.nodes).collect();
        // a port's current runs through the source from minus to plus
        edges.extend(net.ports.iter().map(|&[plus, minus]| [minus, plus]));
        let (forest, in_tree) = network::forest(net.nodes, &edges);
        let loops = network::chords(&forest, &in_tree, &edges);
        let copper: Vec<Loop> = loops
            .iter()
            .map(|lp| lp.iter().copied().filter(|&(b, _)| b < n).collect())
            .collect();
        let lp = network::partial_inductances(&net.branches)?;
        Ok(Self {
            l: network::project(&lp, n, &copper),
            loops,
            r: net.branches.iter().map(|b| b.r).collect(),
            skins: (0..n).map(|b| skins.get(b).copied().flatten()).collect(),
            ports: net.ports.len(),
        })
    }

    /// The loop matrix at `w`.
    fn matrix(&self, w: f64) -> Mat<Complex64> {
        let m = self.loops.len();
        let mut a =
            Mat::<Complex64>::from_fn(m, m, |i, j| Complex64::new(0.0, w * self.l[i * m + j]));
        let mut on: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.r.len()];
        for (i, lp) in self.loops.iter().enumerate() {
            for &(b, s) in lp.iter().filter(|x| x.0 < self.r.len()) {
                on[b].push((i, s));
            }
        }
        for (b, list) in on.iter().enumerate() {
            let z = self.skins[b].map_or(ONE, |s| s.factor(w)) * self.r[b];
            for &(j, sj) in list {
                for &(i, si) in list {
                    a[(i, j)] += z * (si * sj);
                }
            }
        }
        a
    }

    /// Factorises at `f_hz` and solves for every port.
    ///
    /// # Errors
    /// A singular loop matrix.
    pub fn solve(&self, f_hz: f64) -> Result<Solved, NetworkError> {
        let (m, p, n) = (self.loops.len(), self.ports, self.r.len());
        let w = std::f64::consts::TAU * f_hz.max(DC_HZ);
        let mut rhs = Mat::<Complex64>::zeros(m, p);
        for (i, lp) in self.loops.iter().enumerate() {
            for &(b, s) in lp.iter().filter(|x| x.0 >= n) {
                rhs[(i, b - n)] += Complex64::new(s, 0.0);
            }
        }
        let x = self.matrix(w).partial_piv_lu().solve(&rhs);
        let mut y = vec![ZERO; p * p];
        for (i, lp) in self.loops.iter().enumerate() {
            for &(b, s) in lp.iter().filter(|x| x.0 >= n) {
                for k in 0..p {
                    y[(b - n) * p + k] += x[(i, k)] * s;
                }
            }
        }
        if !y.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(NetworkError::Singular(f_hz));
        }
        let x = (0..p)
            .flat_map(|k| (0..m).map(move |i| (i, k)))
            .map(|(i, k)| x[(i, k)])
            .collect();
        Ok(Solved {
            f_hz,
            y,
            ports: p,
            x,
        })
    }

    /// Current of every conductor branch with the ports at voltages `v`.
    #[must_use]
    pub fn branch_currents(&self, solved: &Solved, v: &[Complex64]) -> Vec<Complex64> {
        let m = self.loops.len();
        let mut out = vec![ZERO; self.r.len()];
        for (i, lp) in self.loops.iter().enumerate() {
            let columns = v.iter().enumerate();
            let current: Complex64 = columns.map(|(k, v)| solved.x[k * m + i] * v).sum();
            for &(b, s) in lp.iter().filter(|x| x.0 < self.r.len()) {
                out[b] += current * s;
            }
        }
        out
    }
}

impl Solved {
    /// Angular frequency of the solve (rad/s).
    #[must_use]
    pub fn w(&self) -> f64 {
        std::f64::consts::TAU * self.f_hz.max(DC_HZ)
    }

    /// Port voltages and currents with `on` standing on the ports; `None`
    /// when the closed ports leave no path or `on` has the wrong length.
    ///
    /// `I = Y V`, with `V = Vs` at a source, `V = -Z I` at a load, and
    /// `I = 0` at an open port. Unknowns are the loads' currents and the
    /// open ports' voltages.
    #[must_use]
    pub fn terminate(&self, on: &[Termination]) -> Option<Terminated> {
        let p = self.ports;
        if on.len() != p {
            return None;
        }
        let y = |i: usize, k: usize| self.y[i * p + k];
        let a = Mat::<Complex64>::from_fn(p, p, |i, k| {
            let own = if i == k { ONE } else { ZERO };
            match on[k] {
                Termination::Source(_) => own,
                Termination::Load(z) => own + y(i, k) * z,
                Termination::Open => -y(i, k) - own * OPEN_S,
            }
        });
        let source = |k: usize| match on[k] {
            Termination::Source(v) => v,
            _ => ZERO,
        };
        let b = Mat::<Complex64>::from_fn(p, 1, |i, _| (0..p).map(|k| y(i, k) * source(k)).sum());
        let x = a.partial_piv_lu().solve(&b);
        let (mut v, mut i) = (vec![ZERO; p], vec![ZERO; p]);
        for (k, t) in on.iter().enumerate() {
            let own = x[(k, 0)];
            (v[k], i[k]) = match *t {
                Termination::Source(s) => (s, own),
                Termination::Load(z) => (-z * own, own),
                Termination::Open => (own, ZERO),
            };
        }
        let finite = i
            .iter()
            .chain(&v)
            .all(|x| x.re.is_finite() && x.im.is_finite());
        finite.then_some(Terminated { v, i })
    }
}
