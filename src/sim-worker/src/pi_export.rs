//! The network a pi-ac analysis is asked to write: its ports' matrix over
//! the sweep as a Touchstone file (sim-adr-0029).

use crate::Produced;
use crate::output::{Failure, write_stream};
use crate::pi_engine::{ENGINE_ID, Plan, evaluated, port_of, remote};
use crate::pi_extract::{Extracted, PortSpec, Role};
use crate::progress::Progress;
use crate::staging::Staged;
use pdn::impedance::extraction::Extraction;
use pdn::parts::Part;
use sim_contracts::{AnalysisSummary, PiAcNetworkResolved, PiNetworkFile, PiNetworkPort};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::network::{ParameterKind, asymmetry, convert, largest_gain};
use sim_numerics::touchstone::{Header, Writer};
use std::io::Write;

/// Significant digits of the file's values. S at 50 ohm holds a rail's
/// milliohms behind its first digits: sim-adr-0029 has the error this leaves.
const DIGITS: usize = 15;

/// The matrices to write and the ports they are of, in order.
struct Network<'a> {
    ports: Vec<(String, &'a PortSpec)>,
    freqs: &'a [f64],
    /// Per frequency, row-major, ohms.
    z: Vec<Vec<Complex64>>,
}

fn role(r: Role) -> &'static str {
    match r {
        Role::Load => "load",
        Role::Probe => "probe",
        Role::Regulator => "regulator",
        Role::Sense => "sense",
        Role::Site => "site",
    }
}

/// The plan's ports that `keep` takes, with their place in `x`.
fn places<'a>(
    pl: &'a Plan,
    x: &Extraction,
    wanted: &PiAcNetworkResolved,
    keep: impl Fn(&PortSpec) -> bool,
) -> Result<Vec<(usize, &'a PortSpec)>, Failure> {
    let asked = |p: &PortSpec| {
        let parts = wanted.parts.as_ref();
        parts.is_none_or(|all| all.iter().any(|part| part == p.component()))
    };
    let mut out: Vec<(usize, &PortSpec)> = Vec::new();
    for p in pl.ports.iter().filter(|p| keep(p) && asked(p)) {
        let Some(k) = port_of(x, p) else { continue };
        match out.iter().find(|o| o.0 == k) {
            None => out.push((k, p)),
            // two loads of one part on one rail share its port
            Some((_, q)) if q.name(true) == p.name(true) => {}
            Some((_, q)) => {
                let what = format!("{} and {} have one port", q.name(true), p.name(true));
                return Err(Failure::new("network-port", what));
            }
        }
    }
    for part in wanted.parts.iter().flatten() {
        if !out.iter().any(|(_, p)| p.component() == part) {
            let what = format!("{part}: the {} board has no port there", wanted.board);
            return Err(Failure::new("network-port", what));
        }
    }
    Ok(out)
}

/// The ports with their names in the file: a check of several rails tags each
/// with its own.
fn named<'a>(pl: &Plan, at: &[(usize, &'a PortSpec)]) -> Vec<(String, &'a PortSpec)> {
    let several = pl.rails.len() > 1;
    at.iter().map(|&(_, p)| (p.name(several), p)).collect()
}

/// The bare board at every port, from the extraction droop and decoupling use.
fn bare<'a>(
    pl: &'a Plan,
    ex: &'a Extracted,
    wanted: &PiAcNetworkResolved,
) -> Result<Network<'a>, Failure> {
    let x = &ex.x;
    let at = places(pl, x, wanted, |_| true)?;
    let n = x.ports();
    let kept = |z: &Vec<Complex64>| -> Vec<Complex64> {
        let row = |i: usize| at.iter().map(move |&(j, _)| z[i * n + j]);
        at.iter().flat_map(|&(i, _)| row(i)).collect()
    };
    Ok(Network {
        ports: named(pl, &at),
        freqs: &x.freqs,
        z: x.z.iter().map(kept).collect(),
    })
}

/// The fitted board at its loads and probes, from the check's own run.
fn fitted<'a>(
    staged: &Staged,
    pl: &'a Plan,
    (ex, models): (&'a Extracted, &[Option<Part>]),
    wanted: &PiAcNetworkResolved,
) -> Result<Network<'a>, Failure> {
    let x = &ex.x;
    let seen = |p: &PortSpec| matches!(p.role, Role::Load | Role::Probe);
    let at = places(pl, x, wanted, seen)?;
    let observed: Vec<usize> = at.iter().map(|a| a.0).collect();
    let e = evaluated(x, &observed, &remote(staged, pl, models, x))?;
    Ok(Network {
        ports: named(pl, &at),
        freqs: &x.freqs,
        z: e.points.into_iter().map(|p| p.z).collect(),
    })
}

/// What the file says of itself.
fn comments(pl: &Plan, n: &Network<'_>, wanted: &PiAcNetworkResolved, limit: f64) -> Vec<String> {
    let version = env!("CARGO_PKG_VERSION");
    let mut out = vec![format!(
        "Power rail network {}, {ENGINE_ID} {version}",
        pl.a.id
    )];
    let links: Vec<&str> = pl.links.parts().collect();
    out.push(if wanted.board == "bare" {
        "The bare board: every port is open and no part is fitted".into()
    } else {
        "The board with its modelled parts fitted; parts without a model are left open".into()
    });
    if wanted.board == "bare" && !links.is_empty() {
        let parts = links.join(", ");
        out.push(format!("In the network, joining two rails: {parts}"));
    }
    if wanted.parts.is_some() {
        out.push("Only the ports asked for: the others are open and not listed".into());
    }
    match wanted.parameter.as_str() {
        "z" => out.push("The values are Z / R, R the reference in the line below".into()),
        "y" => out.push("The values are Y R, R the reference in the line below".into()),
        _ => {}
    }
    let reference = &pl.reference;
    out.push(format!(
        "A port is a part's pads on its rail (+) against its pads on {reference} (-); a \
         regulator's is at its output terminal"
    ));
    if let (Some(a), Some(b)) = (n.freqs.first(), n.freqs.last()) {
        let points = n.freqs.len();
        out.push(format!("{points} points from {a} to {b} Hz, none at DC"));
    }
    out.push(format!("The plane model holds to {limit:.3e} Hz"));
    let roles = n.ports.iter().enumerate().map(|(k, (_, p))| {
        let (part, role) = (p.component(), role(p.role));
        format!("{}: {role} {part} on {}", k + 1, p.rail)
    });
    out.extend(roles);
    out
}

/// Writes the matrices, and finds how far the network is from passive (the
/// largest gain and where) and from reciprocal.
fn fill(
    out: &mut dyn Write,
    n: &Network<'_>,
    (h, progress): (&Header<'_>, &mut Progress),
) -> Result<([f64; 2], f64), Failure> {
    let failed = |e| Failure::new("write-failed", e);
    let reference = vec![h.reference_ohm; n.ports.len()];
    let mut w = Writer::new(out, h).map_err(failed)?;
    let (mut gain, mut skew) = ([0.0, 0.0], 0.0_f64);
    for (k, (&f, z)) in n.freqs.iter().zip(&n.z).enumerate() {
        let to = |kind, m: &CMatrix| {
            convert(m, ParameterKind::Z, kind, &reference)
                .map_err(|e| Failure::new("network-singular", format!("{e} at {f} Hz")))
        };
        let z = CMatrix::from_fn(reference.len(), |i, j| z[i * reference.len() + j]);
        let s = to(ParameterKind::S, &z)?;
        let g = largest_gain(&s)
            .ok_or_else(|| Failure::new("network-gain", format!("no singular values at {f} Hz")))?;
        if g > gain[0] {
            gain = [g, f];
        }
        skew = skew.max(asymmetry(&s));
        match h.kind {
            ParameterKind::S => w.point(f, &s),
            kind => w.point(f, &to(kind, &z)?),
        }
        .map_err(failed)?;
        progress.fraction((k + 1) as f64 / n.freqs.len() as f64, "network");
    }
    w.finish().map_err(failed)?;
    Ok((gain, skew))
}

fn kind(parameter: &str) -> Result<ParameterKind, Failure> {
    match parameter {
        "s" => Ok(ParameterKind::S),
        "z" => Ok(ParameterKind::Z),
        "y" => Ok(ParameterKind::Y),
        other => Err(Failure::new(
            "setup-unreadable",
            format!("network parameter {other}"),
        )),
    }
}

/// Writes the network `wanted` of a check whose run with the parts is
/// `loaded`, and adds it to what the check `produced`.
///
/// # Errors
/// A part without a port, the engine's failure, or a file that cannot be
/// written.
pub(crate) fn add(
    staged: &Staged,
    pl: &Plan,
    wanted: &PiAcNetworkResolved,
    (loaded, models): (&Extracted, &[Option<Part>]),
    (produced, progress): (&mut Produced, &mut Progress),
) -> Result<(), Failure> {
    let every;
    let n = match wanted.board.as_str() {
        "bare" => {
            progress.stage("extract");
            every = crate::pi_network::solve(staged, pl, progress)?;
            for w in crate::pi_summary::engine_warnings(&every) {
                if !produced.warnings.contains(&w) {
                    produced.warnings.push(w);
                }
            }
            bare(pl, &every, wanted)?
        }
        "fitted" => fitted(staged, pl, (loaded, models), wanted)?,
        other => {
            let what = format!("network board {other}");
            return Err(Failure::new("setup-unreadable", what));
        }
    };
    progress.stage("network");
    let names: Vec<String> = n.ports.iter().map(|p| p.0.clone()).collect();
    let header = Header {
        kind: kind(&wanted.parameter)?,
        reference_ohm: wanted.reference_ohm,
        names: &names,
        comments: &comments(pl, &n, wanted, loaded.validity_hz),
        digits: DIGITS,
    };
    let path = format!("out/pi-ac/{}.s{}p", pl.a.id, names.len());
    let mut found = ([0.0; 2], 0.0);
    let artifact = write_stream(&staged.root, &path, ("text/plain", "touchstone"), |out| {
        found = fill(out, &n, (&header, progress))?;
        Ok(())
    })?;
    produced.artifacts.push(artifact);
    if let AnalysisSummary::PiAc(summary) = &mut produced.summary {
        summary.network = Some(PiNetworkFile {
            path,
            board: wanted.board.clone(),
            parameter: wanted.parameter.clone(),
            reference_ohm: wanted.reference_ohm,
            points: u32::try_from(n.freqs.len()).unwrap_or(u32::MAX),
            ports: n.ports.iter().map(|(name, p)| port(pl, name, p)).collect(),
            largest_gain: found.0[0],
            largest_gain_hz: found.0[1],
            asymmetry: found.1,
        });
    }
    Ok(())
}

fn port(pl: &Plan, name: &str, p: &PortSpec) -> PiNetworkPort {
    let rail = pl.rails.iter().position(|r| *r == p.rail);
    let rail = rail.and_then(|i| pl.a.rails.get(i)).unwrap_or(&p.rail);
    PiNetworkPort {
        name: name.to_owned(),
        part: p.component().to_owned(),
        rail: rail.clone(),
        role: role(p.role).into(),
    }
}
