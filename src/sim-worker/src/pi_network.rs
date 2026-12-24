//! The solved board behind every question about loaded rails: the
//! impedance check's rails swept once with a port at every load, regulator
//! and capacitor site, and the setup's part models beside it. A field job,
//! the decoupling and the droop of one check share this extraction, so the
//! board is solved for the first of them only.

use crate::output::Failure;
use crate::pi_engine::{Plan, cache_dir, net, plan, port_of, rail_v};
use crate::pi_extract::{self, Extracted, PortSpec};
use crate::pi_regulator;
use crate::progress::Progress;
use crate::staging::Staged;
use pdn::impedance::evaluate::Site;
use pdn::parts::{Conditions, Part};

pub(crate) struct Network {
    pub plan: Plan,
    pub ex: Extracted,
    /// Per plan port, its part's model.
    pub models: Vec<Option<Part>>,
}

/// A port of the plan with a part on it.
pub(crate) struct Fitted<'a> {
    pub port: &'a PortSpec,
    pub part: &'a Part,
    pub conditions: Conditions,
    pub site: Site,
}

/// The network of the `pi-ac` analysis `id`.
///
/// # Errors
/// No such analysis, or what its check would fail with.
pub(crate) fn network(
    staged: &Staged,
    id: &str,
    geometry: &prism_geometry::Geometry<'_>,
    progress: &mut Progress,
) -> Result<Network, Failure> {
    let analysis = staged
        .setup
        .analysis(id)
        .ok_or_else(|| Failure::new("no-analysis", format!("no impedance check {id}")))?;
    let plan = plan(staged, analysis, geometry)?;
    let models = pi_regulator::models(staged, &plan)?;
    progress.stage("extract");
    let ex = solve(staged, &plan, progress)?;
    Ok(Network { plan, ex, models })
}

/// The every-site extraction of `plan`, from the cache when it is there.
pub(crate) fn solve(
    staged: &Staged,
    plan: &Plan,
    progress: &mut Progress,
) -> Result<Extracted, Failure> {
    let freqs = pi_extract::sweep(plan.s.f_min_hz, plan.s.f_max_hz, plan.s.points);
    let setup = plan.engine_setup(&plan.ports, &freqs);
    pi_extract::extract(
        (&staged.bundle_bytes, &staged.job.bundle.sha256),
        &setup,
        &cache_dir(staged),
        progress,
    )
}

impl Network {
    /// The loads' ports, in the check's order.
    ///
    /// # Errors
    /// A load without a port.
    pub fn load_ports(&self) -> Result<Vec<usize>, Failure> {
        let of = |l: &sim_contracts::PiAcLoad| port_of(&self.ex.x, self.plan.load_port(l)?);
        self.plan
            .a
            .loads
            .iter()
            .map(|l| {
                of(l).ok_or_else(|| {
                    Failure::new("load-not-found", format!("{}: no port at {}", l.id, l.part))
                })
            })
            .collect()
    }

    /// Every modelled part the check does not watch, at its port, with its
    /// impedance over the sweep.
    pub fn fitted(&self, staged: &Staged) -> Vec<Fitted<'_>> {
        self.plan
            .ports
            .iter()
            .zip(&self.models)
            .enumerate()
            .filter(|(_, (p, _))| !p.watched())
            .filter_map(|(i, (port, m))| {
                let part = m.as_ref()?;
                let conditions = self.plan.conditions(rail_v(staged, &port.rail));
                let z = |f: &f64| part.impedance(std::f64::consts::TAU * f, &conditions);
                let site = Site {
                    at: self.plan.seat(&self.ex.x, i)?,
                    z: self.ex.x.freqs.iter().map(z).collect(),
                };
                Some(Fitted {
                    port,
                    part,
                    conditions,
                    site,
                })
            })
            .collect()
    }

    /// Two-pin parts on the rails without a model: left open. A part the
    /// tree leaves out on purpose is not one.
    pub fn unmodelled(&self, staged: &Staged) -> Vec<String> {
        let all = staged.setup.components().unwrap_or_default();
        let left_out = |part: &str| {
            all.iter()
                .any(|(k, c)| net(k) == part && c.source == "ignored")
        };
        self.plan
            .ports
            .iter()
            .zip(&self.models)
            .filter(|(p, m)| p.site() && m.is_none() && !left_out(&p.part))
            .map(|(p, _)| p.part.clone())
            .collect()
    }
}
