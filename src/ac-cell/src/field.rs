//! The plane voltage at one frequency: one port
//! driven with 1 A, the others ended in given impedances or left open; the
//! nodes' voltages over the cells, written as mesh packs (magnitude and
//! phase per rail layer against its nearest reference layer).
//!
//! With the port matrix `Z`, the drive `d` and the ended set `S`,
//! `I_S = −(Z_SS + Z_T)⁻¹ Z_Sd`, `I_d = 1`. The ports' voltages are
//! `V = Z I`, and the nodes' voltages one more solve of the nodal system,
//! `x = A⁻¹ B I`.

use crate::solve::Circuit;
use sim_numerics::Complex64;
use sim_numerics::sparse::{Factorization, SparseError};

/// Most residual corrections of the node solve.
const REFINE: usize = 3;

/// A port ended in an impedance.
#[derive(Clone, Debug)]
pub struct End {
    pub port: String,
    /// Ω.
    pub z: Complex64,
    /// The port whose voltage drives its current, when not its own: where a
    /// regulator senses.
    pub sense: Option<String>,
}

/// An [`End`] by port indices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ended {
    pub port: usize,
    pub sense: usize,
    pub z: Complex64,
}

/// A driven port and its complex current phasor (A).
#[derive(Clone, Debug)]
pub struct Drive {
    pub port: String,
    pub current: Complex64,
}

/// What to excite at one frequency with one or more simultaneous drives.
#[derive(Clone, Debug)]
pub struct FieldPointSpec {
    pub f_hz: f64,
    /// One or more driven ports with their complex current phasors (A).
    pub drives: Vec<Drive>,
    /// The other ports are open.
    pub terminations: Vec<End>,
}

/// What to excite at one frequency (legacy single 1 A drive).
#[derive(Clone, Debug)]
pub struct FieldSpec {
    pub f_hz: f64,
    /// The driven port (a part, as the setup names it).
    pub drive: String,
    /// The other ports are open.
    pub terminations: Vec<End>,
}

impl From<&FieldSpec> for FieldPointSpec {
    fn from(spec: &FieldSpec) -> Self {
        Self {
            f_hz: spec.f_hz,
            drives: vec![Drive {
                port: spec.drive.clone(),
                current: Complex64::new(1.0, 0.0),
            }],
            terminations: spec.terminations.clone(),
        }
    }
}

/// Per port: its name, its voltage and the current into it (the drive's is
/// 1 A).
pub type PortState = (String, Complex64, Complex64);

/// The index of the part `name` among `ports`: its own name, or `name`
/// before `@rail`.
///
/// # Errors
/// No such port, or more than one.
pub(crate) fn port(ports: &[String], name: &str) -> Result<usize, String> {
    let hit = |p: &str| p == name || p.split_once('@').is_some_and(|x| x.0 == name);
    let found: Vec<usize> = (0..ports.len()).filter(|&i| hit(&ports[i])).collect();
    match found[..] {
        [one] => Ok(one),
        [] => Err(format!("field: no port {name}")),
        _ => Err(format!(
            "field: {name} names several ports; name one by part@rail"
        )),
    }
}

fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}

/// The ports' currents for each drive individually (scaled by each drive's
/// current phasor), from the port matrix `zd` (`p × p`). One dense solve of
/// `Z_SS + Z_T` answers all drives at once.
pub(crate) fn drive_currents(
    zd: &[Complex64],
    p: usize,
    drives: &[(usize, Complex64)],
    ends: &[Ended],
) -> Result<Vec<Vec<Complex64>>, String> {
    if drives.is_empty() {
        return Err("field: at least one drive is required".into());
    }
    let d = drives.len();
    let mut each: Vec<Vec<Complex64>> = drives
        .iter()
        .map(|&(port, cur)| {
            let mut i = vec![zero(); p];
            i[port] = cur;
            i
        })
        .collect();
    if ends.is_empty() {
        return Ok(each);
    }
    let s = ends.len();
    let m: Vec<Complex64> = (0..s * s)
        .map(|n| {
            let (a, b) = (n / s, n % s);
            zd[ends[a].sense * p + ends[b].port] + if a == b { ends[a].z } else { zero() }
        })
        .collect();
    // dense::solve expects rhs in row-major order: row r, col c at r * d + c
    let mut rhs = Vec::with_capacity(s * d);
    for e in ends {
        for &(drive, cur) in drives {
            rhs.push(-zd[e.sense * p + drive] * cur);
        }
    }
    let x = sim_numerics::dense::solve(m, rhs, s, d).ok_or("field: ended ports singular")?;
    for (row, e) in ends.iter().enumerate() {
        for (col, i) in each.iter_mut().enumerate() {
            i[e.port] += x[row * d + col];
        }
    }
    Ok(each)
}

/// The ports' currents for one unit drive and the ends, from the port matrix
/// `zd` (`p × p`).
#[cfg(test)]
pub(crate) fn currents(
    zd: &[Complex64],
    p: usize,
    (drive, ends): (usize, &[Ended]),
) -> Result<Vec<Complex64>, String> {
    let mut all = drive_currents(zd, p, &[(drive, Complex64::new(1.0, 0.0))], ends)?;
    Ok(all.pop().unwrap_or_else(|| vec![zero(); p]))
}

impl Circuit<'_> {
    /// The nodal system's solution for port currents `i` (one per port, into
    /// its winding) reusing an already-assembled matrix and factor.
    ///
    /// # Errors
    /// A singular system.
    pub(crate) fn node_voltages_with(
        &self,
        a: &sim_numerics::sparse::SymMatrix,
        fac: &Factorization,
        i: &[Complex64],
    ) -> Result<Vec<Complex64>, SparseError> {
        let on = &self.on;
        let mut rhs = vec![zero(); on.b.n()];
        for (c, &ic) in i.iter().enumerate() {
            let (rows, vals) = on.b.column(c);
            for (&r, &v) in rows.iter().zip(vals) {
                rhs[r] += v * ic;
            }
        }
        // corrected by its residual (summed in double-double,
        // [`crate::refine`]) while that shrinks it, at most `REFINE` times
        let mut x = fac.solve(&rhs, 1)?;
        let norm = |v: &[Complex64]| v.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let mut last = f64::INFINITY;
        for _ in 0..REFINE {
            let r = crate::refine::residual(a, &x, &rhs);
            let size = norm(&r);
            if size == 0.0 || size >= last {
                break;
            }
            last = size;
            let dx = fac.solve(&r, 1)?;
            for (xi, d) in x.iter_mut().zip(dx) {
                *xi += d;
            }
        }
        Ok(x)
    }
}

/// `z i`, `z` row-major.
pub(crate) fn times(z: &[Complex64], i: &[Complex64]) -> Vec<Complex64> {
    z.chunks_exact(i.len())
        .map(|row| row.iter().zip(i).map(|(z, i)| z * i).sum())
        .collect()
}

/// A field run's result: every port's state, the mesh packs
/// (`(slice, bytes)`) and, per port, its voltage read back from the node
/// voltages (`Model::read_back`).
#[derive(Clone, Debug)]
pub struct FieldOutcome {
    pub ports: Vec<PortState>,
    pub from_field: Vec<Complex64>,
    /// Per port, the same from the port matrix without its series terms:
    /// equal to [`Self::from_field`] when the node solve is right.
    pub nodal: Vec<Complex64>,
    pub packs: Vec<(String, Vec<u8>)>,
}

/// A multi-drive plane-noise map at one frequency: coherent (phased) port
/// states, unknown-phase upper bounds, peak plane voltages, and mesh packs
/// (`v_abs`, `v_phase_deg`, `v_bound_abs`).
#[derive(Clone, Debug)]
pub struct FieldMapOutcome {
    pub f_hz: f64,
    pub ports: Vec<PortState>,
    /// Per port, unknown-phase upper bound `Σ_m |V_m|`.
    pub port_bounds: Vec<f64>,
    pub from_field: Vec<Complex64>,
    pub nodal: Vec<Complex64>,
    /// Peak coherent `|V|` across all rail cells.
    pub max_v_abs: f64,
    /// Peak unknown-phase upper bound `Σ_m |V_m|` across all rail cells.
    pub max_v_bound_abs: f64,
    pub packs: Vec<(String, Vec<u8>)>,
}

/// What the packs read: the cells, layers and structure, the circuit, the
/// per-drive and total node voltages, and the reference net.
pub(crate) struct Model<'a> {
    pub cells: &'a crate::cells::Cells,
    pub layers: &'a [crate::copper::Layer],
    pub s: &'a crate::structure::Structure,
    pub c: &'a Circuit<'a>,
    /// Coherent total node voltages `Σ_m x_m`.
    pub x: &'a [Complex64],
    /// Individual drive node voltages `[x_1, ..., x_D]` for unknown-phase bounds.
    pub x_each: &'a [Vec<Complex64>],
    pub reference: &'a str,
}

impl Model<'_> {
    /// Node voltage of leaf `k` on layer `l` under `x` (0 on the reference,
    /// `None` where the leaf has no metal there).
    fn volt_of(&self, x: &[Complex64], k: usize, l: usize) -> Option<Complex64> {
        let n = *self.s.node.get(&(k, l))?;
        Some(self.c.voltage(n, x))
    }

    /// Voltage of leaf `k` on rail layer `l` against the nearest reference
    /// layer holding the leaf, under nodal solution `x`.
    fn against_ref_of(&self, x: &[Complex64], k: usize, l: usize) -> Option<Complex64> {
        if self.layers[l].net == self.reference {
            return None;
        }
        let near = (0..self.layers.len())
            .filter(|&r| self.layers[r].net == self.reference && self.s.node.contains_key(&(k, r)))
            .min_by_key(|&r| r.abs_diff(l));
        Some(self.volt_of(x, k, l)? - near.and_then(|r| self.volt_of(x, k, r))?)
    }

    /// Unknown-phase upper bound `Σ_m |V_m(k, l)|` on leaf `k`, rail layer `l`.
    fn bound_against_ref(&self, k: usize, l: usize) -> Option<f64> {
        if self.x_each.len() <= 1 {
            return self.against_ref_of(self.x, k, l).map(Complex64::norm);
        }
        let mut sum = 0.0;
        for xm in self.x_each {
            sum += self.against_ref_of(xm, k, l)?.norm();
        }
        Some(sum)
    }

    /// Peak coherent `|V|` and peak unknown-phase upper bound across all rail
    /// leaves and layers.
    pub(crate) fn peaks(&self) -> (f64, f64) {
        let (mut max_coh, mut max_bnd) = (0.0f64, 0.0f64);
        for k in 0..self.cells.leaves.len() {
            for l in 0..self.layers.len() {
                if let Some(v) = self.against_ref_of(self.x, k, l) {
                    max_coh = max_coh.max(v.norm());
                }
                if let Some(b) = self.bound_against_ref(k, l) {
                    max_bnd = max_bnd.max(b);
                }
            }
        }
        (max_coh, max_bnd)
    }

    /// Per port, its voltage read back from the node voltages, its
    /// winding's `bᵀx`. It differs from the port's voltage only by the
    /// series terms the port matrix adds after the nodal solve.
    pub(crate) fn read_back(&self, ports: usize) -> Vec<Complex64> {
        (0..ports)
            .map(|p| {
                let (rows, vals) = self.c.on.b.column(p);
                rows.iter().zip(vals).map(|(&r, &w)| self.x[r] * w).sum()
            })
            .collect()
    }

    /// The mesh packs: frames `v_abs` (coherent, V), `v_phase_deg` (coherent,
    /// deg), and `v_bound_abs` (unknown-phase sum-of-magnitudes bound, V), per
    /// slice.
    pub(crate) fn packs(&self, meta: &serde_json::Value) -> Vec<(String, Vec<u8>)> {
        let value = |fr: usize, k: usize, l: usize| -> f32 {
            match fr {
                0 => self
                    .against_ref_of(self.x, k, l)
                    .map_or(f32::NAN, |v| v.norm() as f32),
                1 => self
                    .against_ref_of(self.x, k, l)
                    .map_or(f32::NAN, |v| v.arg().to_degrees() as f32),
                _ => self.bound_against_ref(k, l).map_or(f32::NAN, |b| b as f32),
            }
        };
        let frames = crate::pack::Frames {
            names: vec![
                "v_abs".to_owned(),
                "v_phase_deg".to_owned(),
                "v_bound_abs".to_owned(),
            ],
            value: &value,
        };
        crate::pack::packs(self.cells, self.layers, meta, &frames)
            .into_iter()
            .map(|(slice, h, d)| (slice, mesh_pack::pack(&h, &d)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    #[test]
    fn an_ended_port_sees_its_impedance() {
        let z = [2.0, 0.5, 0.5, 2.5].map(|re| c(re, 0.3 * re));
        let zt = c(0.1, -0.2);
        let end = |sense| Ended {
            port: 1,
            sense,
            z: zt,
        };
        let i = currents(&z, 2, (0, &[end(1)])).unwrap();
        let v = times(&z, &i);
        assert_eq!(i[0], c(1.0, 0.0));
        // the ended port's voltage is −Z_T times its current
        assert!((v[1] + zt * i[1]).norm() < 1e-12);
        // and the sensed one's, when that is another
        let i = currents(&z, 2, (0, &[end(0)])).unwrap();
        assert!((times(&z, &i)[0] + zt * i[1]).norm() < 1e-12);
    }

    #[test]
    fn a_port_is_found_by_its_part_unless_several_rails_have_one() {
        let ports = ["U1@A", "U1@B", "C1@A"].map(String::from);
        assert_eq!(port(&ports, "C1").unwrap(), 2);
        assert_eq!(port(&ports, "U1@B").unwrap(), 1);
        assert!(port(&ports, "U1").is_err());
        assert!(port(&ports, "C2").is_err());
    }

    #[test]
    fn multi_drive_superposition_and_phase_bounds_hold() {
        // 5 ports: drives on 0 and 1, ended capacitors/VRM on 2, 3, 4 (s > 1 and d > 1)
        let p = 5;
        let z: Vec<Complex64> = (0..p * p)
            .map(|n| {
                let (i, j) = (n / p, n % p);
                let d = (i as f64 - j as f64).abs();
                c(
                    1.0 / (1.0 + d) + if i == j { 0.8 } else { 0.0 },
                    0.4 / (1.0 + d) + if i == j { 0.3 } else { 0.0 },
                )
            })
            .collect();
        let ends = [
            Ended {
                port: 2,
                sense: 2,
                z: c(0.05, -0.3),
            },
            Ended {
                port: 3,
                sense: 3,
                z: c(0.02, -0.8),
            },
            Ended {
                port: 4,
                sense: 0, // remote sense at port 0
                z: c(0.01, 0.04),
            },
        ];
        let a = Complex64::from_polar(2.0, 0.0);
        let b = Complex64::from_polar(1.5, std::f64::consts::FRAC_PI_2);
        let each = drive_currents(&z, p, &[(0, a), (1, b)], &ends).unwrap();
        let i0_alone = currents(&z, p, (0, &ends)).unwrap();
        let i1_alone = currents(&z, p, (1, &ends)).unwrap();
        for k in 0..p {
            assert!((each[0][k] - i0_alone[k] * a).norm() < 1e-12);
            assert!((each[1][k] - i1_alone[k] * b).norm() < 1e-12);
        }
        let i_sum: Vec<Complex64> = (0..p).map(|k| each[0][k] + each[1][k]).collect();
        let v_sum = times(&z, &i_sum);
        let v0 = times(&z, &each[0]);
        let v1 = times(&z, &each[1]);
        for k in 0..p {
            assert!((v_sum[k] - (v0[k] + v1[k])).norm() < 1e-12);
            let bound = v0[k].norm() + v1[k].norm();
            assert!(v_sum[k].norm() <= bound + 1e-12);
        }
        // Every ended port satisfies V_sense = -Z_T I_port under simultaneous drives
        for e in &ends {
            assert!((v_sum[e.sense] + e.z * i_sum[e.port]).norm() < 1e-12);
        }
    }
}
