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

/// What to excite at one frequency.
#[derive(Clone, Debug)]
pub struct FieldSpec {
    pub f_hz: f64,
    /// The driven port (a part, as the setup names it).
    pub drive: String,
    /// The other ports are open.
    pub terminations: Vec<End>,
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

/// The ports' currents for the drive and the ends, from the port matrix
/// `zd` (`p × p`).
pub(crate) fn currents(
    zd: &[Complex64],
    p: usize,
    (drive, ends): (usize, &[Ended]),
) -> Result<Vec<Complex64>, String> {
    let mut i = vec![zero(); p];
    i[drive] = Complex64::new(1.0, 0.0);
    if ends.is_empty() {
        return Ok(i);
    }
    let s = ends.len();
    let m: Vec<Complex64> = (0..s * s)
        .map(|n| {
            let (a, b) = (n / s, n % s);
            zd[ends[a].sense * p + ends[b].port] + if a == b { ends[a].z } else { zero() }
        })
        .collect();
    let rhs: Vec<Complex64> = ends.iter().map(|e| -zd[e.sense * p + drive]).collect();
    let x = sim_numerics::dense::solve(m, rhs, s, 1).ok_or("field: ended ports singular")?;
    for (e, x) in ends.iter().zip(x) {
        i[e.port] = x;
    }
    Ok(i)
}

impl Circuit<'_> {
    /// The nodal system's solution at `f` for port currents `i` (one per
    /// port, into its winding): the voltage of every unknown.
    ///
    /// # Errors
    /// A singular system.
    pub(crate) fn node_voltages(
        &self,
        f: f64,
        i: &[Complex64],
    ) -> Result<Vec<Complex64>, SparseError> {
        let on = &self.on;
        let a = self.assemble(f)?;
        let fac = Factorization::new(&on.sym, &a)?;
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
            let r = crate::refine::residual(&a, &x, &rhs);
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

/// What the packs read: the cells, layers and structure, the circuit, the
/// node voltages and the reference net.
pub(crate) struct Model<'a> {
    pub cells: &'a crate::cells::Cells,
    pub layers: &'a [crate::copper::Layer],
    pub s: &'a crate::structure::Structure,
    pub c: &'a Circuit<'a>,
    pub x: &'a [Complex64],
    pub reference: &'a str,
}

impl Model<'_> {
    /// Node voltage of leaf `k` on layer `l` (0 on the reference, `None`
    /// where the leaf has no metal there).
    fn volt(&self, k: usize, l: usize) -> Option<Complex64> {
        let n = *self.s.node.get(&(k, l))?;
        Some(self.c.voltage(n, self.x))
    }

    /// Voltage of leaf `k` on rail layer `l` against the nearest reference
    /// layer holding the leaf.
    fn against_ref(&self, k: usize, l: usize) -> Option<Complex64> {
        if self.layers[l].net == self.reference {
            return None;
        }
        let near = (0..self.layers.len())
            .filter(|&r| self.layers[r].net == self.reference && self.s.node.contains_key(&(k, r)))
            .min_by_key(|&r| r.abs_diff(l));
        Some(self.volt(k, l)? - near.and_then(|r| self.volt(k, r))?)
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

    /// The mesh packs: frames `v_abs` (V) and `v_phase_deg`, per slice.
    pub(crate) fn packs(&self, meta: &serde_json::Value) -> Vec<(String, Vec<u8>)> {
        let value = |fr: usize, k: usize, l: usize| -> f32 {
            self.against_ref(k, l).map_or(f32::NAN, |v| {
                if fr == 0 {
                    v.norm() as f32
                } else {
                    v.arg().to_degrees() as f32
                }
            })
        };
        let frames = crate::pack::Frames {
            names: vec!["v_abs".to_owned(), "v_phase_deg".to_owned()],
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
}
