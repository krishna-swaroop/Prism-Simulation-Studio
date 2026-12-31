//! The pi-ac extraction: the board solved once by
//! ac-cell with a port at every load, the regulator, every probe and every
//! two-pin footprint between the rails and the reference, kept in the
//! job's cache under a key of everything that shapes it.

use crate::output::Failure;
use crate::pi_links::Links;
use crate::progress::Progress;
use pdn::impedance::extraction::Extraction;
use serde_json::{Value, json};
use sim_contracts::{
    Defaults, PiAcAnalysis, RealizedDefault, SettingsRealization, SimSetup, Source, Terminal,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Why the extraction has a port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The check asks for the impedance here; the port stays open.
    Load,
    Probe,
    Regulator,
    /// Where a regulator senses, when no other port stands there.
    Sense,
    /// A two-pin footprint between a rail and the reference.
    Site,
}

/// A port of the extraction: the part, its rail and its role; `pins`
/// (positive, reference, as `REF.PAD`) when it stands at a setup terminal
/// rather than on the part's own pads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortSpec {
    pub part: String,
    pub rail: String,
    pub role: Role,
    pub pins: Option<[Vec<String>; 2]>,
}

/// What a regulator's port adds to its part's name when the part also loads
/// the rail.
const OUTPUT: &str = " output";

impl PortSpec {
    /// The part the port belongs to.
    pub fn component(&self) -> &str {
        self.part.strip_suffix(OUTPUT).unwrap_or(&self.part)
    }

    /// Whether this port stays open: nothing is fitted there.
    pub fn watched(&self) -> bool {
        matches!(self.role, Role::Load | Role::Probe | Role::Sense)
    }

    pub fn site(&self) -> bool {
        self.role == Role::Site
    }

    /// The engine's name of the port; a check of several rails tags it with
    /// its own.
    pub fn name(&self, several: bool) -> String {
        if several {
            format!("{}@{}", self.part, self.rail)
        } else {
            self.part.clone()
        }
    }
}

/// An extraction with what the result reports of it.
#[derive(Clone)]
pub struct Extracted {
    pub x: Extraction,
    pub key: String,
    pub cached: bool,
    pub validity_hz: f64,
    pub unknowns: Option<u32>,
    pub seconds: Option<f64>,
    pub warnings: Vec<String>,
    /// The values assumed for data the board does not state.
    pub assumed: Vec<RealizedDefault>,
    /// The setup's variants, by name: their impedance on the same model.
    pub variants: Vec<(String, Extraction)>,
}

impl Extracted {
    /// What an analysis on this extraction ran with: its settings and the
    /// defaults among them, then what is assumed of the board.
    pub fn realization<S>(
        &self,
        kind: &str,
        settings: S,
        mut defaults: Defaults,
    ) -> SettingsRealization<S> {
        defaults.0.extend(self.assumed.iter().cloned());
        SettingsRealization {
            kind: kind.into(),
            settings,
            defaults: defaults.0,
        }
    }

    /// This extraction as it is, without its variants.
    #[must_use]
    pub fn variant_free(&self) -> Self {
        Self {
            variants: Vec::new(),
            ..self.clone()
        }
    }

    /// This extraction with variant `name`'s impedance in place of its own.
    #[must_use]
    pub fn variant(&self, name: &str) -> Option<Self> {
        let (_, x) = self.variants.iter().find(|v| v.0 == name)?;
        Some(Self {
            x: x.clone(),
            warnings: Vec::new(),
            ..self.variant_free()
        })
    }
}

/// Each part's pads on `net`, as `REF.PAD`.
pub fn pads_on(
    geometry: &prism_geometry::Geometry<'_>,
    net: &str,
) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for e in geometry.binding() {
        if let (Some(part), Some(pad)) = (&e.refdes, &e.pad_number)
            && e.net_key.as_deref() == Some(net)
        {
            let pads = out.entry(part.clone()).or_default();
            let pad = format!("{part}.{pad}");
            if !pads.contains(&pad) {
                pads.push(pad);
            }
        }
    }
    out
}

/// Each part's nets, one per pad, from the bundle's pad binding (which
/// repeats a pad once per operation that draws it, without a net on mask
/// and paste).
pub fn part_nets(geometry: &prism_geometry::Geometry<'_>) -> BTreeMap<String, Vec<String>> {
    pads_to_nets(
        geometry
            .binding()
            .iter()
            .filter_map(|e| Some((e.refdes.clone()?, e.pad_number.clone()?, e.net_key.clone()?))),
    )
}

fn pads_to_nets(
    entries: impl Iterator<Item = (String, String, String)>,
) -> BTreeMap<String, Vec<String>> {
    let mut pads: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for (part, pad, net) in entries {
        pads.entry(part).or_default().entry(pad).or_insert(net);
    }
    pads.into_iter()
        .map(|(part, p)| (part, p.into_values().collect()))
        .collect()
}

/// The rails of a check by net, with what stands on them.
pub struct Rails<'a> {
    pub nets: &'a [String],
    pub reference: &'a str,
    /// Each part's nets, one per pad.
    pub parts: &'a BTreeMap<String, Vec<String>>,
    /// Each part's pads on the reference, as `REF.PAD`.
    pub grounds: &'a BTreeMap<String, Vec<String>>,
    pub links: &'a Links,
}

impl Rails<'_> {
    /// The first of the rails `part` has a pad on.
    fn of(&self, part: &str) -> Option<String> {
        let nets = self.parts.get(part)?;
        self.nets.iter().find(|r| nets.contains(r)).cloned()
    }

    fn touches(&self, part: &str, rail: &str) -> bool {
        let nets = self.parts.get(part);
        nets.is_some_and(|n| n.iter().any(|n| n == rail))
    }
}

/// The extraction's ports: the loads, the regulators and the probes on
/// their rails, then every two-pin part with one pad on a rail and one on
/// the reference (by rail, then part), the named ones left out.
///
/// # Errors
/// A regulator the check names that is not on its rails.
pub fn ports(a: &PiAcAnalysis, on: &Rails<'_>, setup: &SimSetup) -> Result<Vec<PortSpec>, Failure> {
    let mut out: Vec<PortSpec> = a
        .loads
        .iter()
        .map(|l| PortSpec {
            part: l.part.clone(),
            rail: net_of(a, on.nets, &l.rail),
            role: Role::Load,
            pins: None,
        })
        .collect();
    let taken = |out: &[PortSpec], part: &str, rail: &str| {
        out.iter().any(|p| p.part == part && p.rail == rail)
    };
    for mut r in regulators(a, on, setup)? {
        if let Some(load) = out
            .iter_mut()
            .find(|p| p.part == r.part && p.rail == r.rail)
        {
            separate_self_load(setup, on, load, &mut r)?;
        }
        // a part's pads can stand in one port only
        if out.iter().any(|p| p.part == r.part) && on.touches(&r.part, &r.rail) {
            r.pins = None;
        }
        out.push(r);
    }
    for p in a.probes.iter().flatten() {
        if let Some(rail) = on.of(p).filter(|r| !taken(&out, p, r)) {
            out.push(PortSpec {
                part: p.clone(),
                rail,
                role: Role::Probe,
                pins: None,
            });
        }
    }
    let named: Vec<String> = out.iter().map(|p| p.part.clone()).collect();
    out.extend(sites(on).filter(|s| !named.contains(&s.part)));
    Ok(out)
}

/// Separates a regulator whose own part also loads the rail into two disjoint
/// pin ports; refuses rather than dropping the regulator when the pads cannot
/// be separated.
fn separate_self_load(
    setup: &SimSetup,
    on: &Rails<'_>,
    load: &mut PortSpec,
    r: &mut PortSpec,
) -> Result<(), Failure> {
    let output = r.pins.clone().or_else(|| source_pins(setup, on, r));
    let pads = drawing(setup, on, load);
    let Some((load_pins, out_pins)) = output.as_ref().and_then(|o| apart(pads?, o)) else {
        let what = format!(
            "{}: regulator shares pads with a load on {} and cannot have a separate port",
            r.part, r.rail
        );
        return Err(Failure::new("regulator-shares-load-pads", what));
    };
    load.pins = Some(load_pins);
    r.pins = Some(out_pins);
    r.part += OUTPUT;
    Ok(())
}

/// The pins of the power-tree source feeding `r`'s rail from `r`'s part.
fn source_pins(setup: &SimSetup, on: &Rails<'_>, r: &PortSpec) -> Option<[Vec<String>; 2]> {
    let bare = crate::pi_engine::net;
    let src = setup.sources.iter().find(|s| {
        let rail = setup.rail(&s.rail).map(|x| bare(&x.net));
        s.component.as_deref().map(bare) == Some(r.part.as_str()) && rail == Some(r.rail.as_str())
    })?;
    let t = setup.terminal(&src.terminal)?;
    at_terminal(&r.part, t, on)?.pins
}

fn extend_unique_pins(dst: &mut Vec<String>, pins: &[String]) {
    for pin in pins {
        let bare = crate::pi_engine::net(pin).to_owned();
        if !dst.contains(&bare) {
            dst.push(bare);
        }
    }
}

/// The pads the setup's load or converter input at port `p` draws through.
fn drawing(setup: &SimSetup, on: &Rails<'_>, p: &PortSpec) -> Option<[Vec<String>; 2]> {
    let bare = crate::pi_engine::net;
    let rail_matches = |id: &str| setup.rail(id).map(|r| bare(&r.net)) == Some(p.rail.as_str());
    let load_tids = setup
        .loads
        .iter()
        .filter(|l| {
            l.component.as_deref().map(bare) == Some(p.part.as_str()) && rail_matches(&l.rail)
        })
        .map(|l| l.terminal.as_str());
    let conv_tids = setup
        .converters
        .iter()
        .filter(|c| bare(&c.component) == p.part.as_str() && rail_matches(&c.input_rail))
        .map(|c| c.input_terminal.as_str());
    let mut positive = Vec::new();
    let mut reference = Vec::new();
    for t in load_tids
        .chain(conv_tids)
        .filter_map(|id| setup.terminal(id))
    {
        extend_unique_pins(&mut positive, &t.positive);
        extend_unique_pins(&mut reference, &t.reference);
    }
    if reference.is_empty() {
        reference = on.grounds.get(&p.part).cloned().unwrap_or_default();
    }
    (!positive.is_empty() && !reference.is_empty()).then_some([positive, reference])
}

/// The pins of a part's load and of its output beside each other: a pad
/// stands in one port only, so of the ground pads they share the output
/// keeps one (preferring a pad not used by the load, else the first) and the
/// load keeps the others. `None` when one is left without.
#[allow(clippy::type_complexity, reason = "two ports' pins")]
fn apart(
    load: [Vec<String>; 2],
    output: &[Vec<String>; 2],
) -> Option<([Vec<String>; 2], [Vec<String>; 2])> {
    let ([draws, back], [feeds, returns]) = (load, output);
    let chosen = returns
        .iter()
        .find(|p| !back.contains(p))
        .or_else(|| returns.first())?
        .clone();
    let output = vec![chosen];
    let load: Vec<String> = back.into_iter().filter(|p| !output.contains(p)).collect();
    let clear = !load.is_empty() && !feeds.iter().any(|p| draws.contains(p));
    clear.then(|| ([draws, load], [feeds.clone(), output]))
}

/// Every two-pin part from a rail to the reference, by rail, then part.
fn sites<'a>(on: &'a Rails<'_>) -> impl Iterator<Item = PortSpec> + 'a {
    let of = move |rail: &'a String| {
        let across = move |nets: &Vec<String>| {
            nets.len() == 2 && nets.contains(rail) && nets.iter().any(|n| n == on.reference)
        };
        let parts = on.parts.iter().filter(move |(_, nets)| across(nets));
        parts.map(move |(part, _)| PortSpec {
            part: part.clone(),
            rail: rail.clone(),
            role: Role::Site,
            pins: None,
        })
    };
    on.nets.iter().flat_map(of)
}

/// The regulators of the check's rails: the one it names, else the power
/// tree's source of each rail, at its terminal.
fn regulators(
    a: &PiAcAnalysis,
    on: &Rails<'_>,
    setup: &SimSetup,
) -> Result<Vec<PortSpec>, Failure> {
    let terminal = |id: &String| setup.terminals.iter().find(|t| &t.id == id);
    if let Some(named) = &a.vrm {
        let part = named.split_once(':').map_or(named.as_str(), |x| x.1);
        let t = a.vrm_terminal.as_ref().and_then(terminal);
        let found = t.and_then(|t| at_terminal(part, t, on)).or_else(|| {
            on.touches(part, on.reference)
                .then(|| on.of(part))
                .flatten()
                .map(|rail| PortSpec {
                    part: part.to_owned(),
                    rail,
                    role: Role::Regulator,
                    pins: None,
                })
        });
        let missing = || {
            let what = format!("{named}: this regulator has no pad on the check's rails");
            Failure::new("regulator-not-found", what)
        };
        return Ok(vec![found.ok_or_else(missing)?]);
    }
    let of_tree = |s: &Source| {
        let i = a.rails.iter().position(|r| *r == s.rail)?;
        let part = s.component.as_ref()?;
        let part = part.split_once(':').map_or(part.as_str(), |x| x.1);
        // a link passes on what another rail's source holds
        if on.links.has(part) {
            return None;
        }
        let rail = on.nets.get(i)?;
        let port = at_terminal(part, terminal(&s.terminal)?, on);
        port.filter(|p| p.rail == *rail).or_else(|| {
            (on.touches(part, rail) && on.touches(part, on.reference)).then(|| PortSpec {
                part: part.to_owned(),
                rail: rail.clone(),
                role: Role::Regulator,
                pins: None,
            })
        })
    };
    Ok(setup.sources.iter().filter_map(of_tree).collect())
}

/// Regulator `part`'s port at terminal `t`: its pins without the board
/// prefix, on the rail its first positive pin's part reaches. A terminal
/// without return pads returns through the regulator's own.
pub(crate) fn at_terminal(part: &str, t: &Terminal, on: &Rails<'_>) -> Option<PortSpec> {
    let pin = |p: &String| p.split_once(':').map_or(p.as_str(), |x| x.1).to_owned();
    let positive: Vec<String> = t.positive.iter().map(pin).collect();
    let mut reference: Vec<String> = t.reference.iter().map(pin).collect();
    if reference.is_empty() {
        reference = on.grounds.get(part).cloned().unwrap_or_default();
    }
    let owner = positive.first()?.split_once('.')?.0.to_owned();
    if reference.is_empty() {
        return None;
    }
    Some(PortSpec {
        part: part.to_owned(),
        rail: on.of(&owner)?,
        role: Role::Regulator,
        pins: Some([positive, reference]),
    })
}

/// The net of a setup rail id (`board_id:net` in the setup), else the id.
fn net_of(a: &PiAcAnalysis, rail_nets: &[String], rail: &str) -> String {
    let i = a.rails.iter().position(|r| r == rail);
    i.and_then(|i| rail_nets.get(i).cloned())
        .unwrap_or_else(|| rail.to_owned())
}

/// `n` frequencies from `f0` to `f1`, log spaced.
pub fn sweep(f0: f64, f1: f64, n: u32) -> Vec<f64> {
    let n = n.max(2);
    (0..n)
        .map(|k| f0 * (f1 / f0).powf(f64::from(k) / f64::from(n - 1)))
        .collect()
}

/// The engine setup of an extraction (or a field run, without `freqs`): its
/// ports, no parts.
pub fn engine_setup(
    rail_nets: &[String],
    reference: &str,
    ports: &[PortSpec],
    freqs: &[f64],
) -> ac_cell::api::Setup {
    use ac_cell::api::PortSpec as Port;
    let several = rail_nets.len() > 1;
    let port = |p: &PortSpec| {
        if let Some([positive, reference]) = &p.pins {
            Port::Pins {
                id: p.part.clone(),
                positive: positive.clone(),
                reference: reference.clone(),
            }
        } else if several || !p.site() {
            Port::OnRail {
                part: p.part.clone(),
                rail: Some(p.rail.clone()),
            }
        } else {
            Port::Part(p.part.clone())
        }
    };
    ac_cell::api::Setup {
        rails: rail_nets.to_vec(),
        reference: reference.to_owned(),
        ports: ports.iter().map(port).collect(),
        components: Vec::new(),
        tables: Vec::new(),
        freqs: freqs.to_vec(),
        resolve: false,
        variants: Vec::new(),
    }
}

/// The cache key: the bundle, the engine setup and the engine's version.
pub fn key(bundle_sha256: &str, setup: &ac_cell::api::Setup) -> String {
    let doc = json!({"bundle": bundle_sha256, "setup": setup, "engine": "ac-cell",
        "version": env!("CARGO_PKG_VERSION")});
    prism_bundle::manifest::sha256_hex(doc.to_string().as_bytes())
}

/// The progress the engine reports, through the job's progress stream.
struct Heard<'a> {
    progress: Mutex<&'a mut Progress>,
    points: std::sync::atomic::AtomicUsize,
    total: usize,
    resolving: bool,
}

impl ac_cell::api::Observer for Heard<'_> {
    fn stage(&self, stage: ac_cell::api::Stage) {
        if let Ok(mut p) = self.progress.lock() {
            p.stage(&format!("{stage:?}").to_lowercase());
        }
    }

    fn point(&self, _f_hz: f64) {
        let done = self
            .points
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if let Ok(mut p) = self.progress.lock() {
            let total = self.total.max(1) as f64;
            let share = if !self.resolving {
                (done as f64 / total).min(1.0)
            } else if (done as f64) <= total {
                0.85 * (done as f64 / total)
            } else {
                let extra = done as f64 - total;
                0.85 + 0.14 * (extra / (extra + 0.5 * total))
            };
            p.fraction(share, "sweep");
        }
    }
}

/// The extraction `key` as [`write_cached`] left it in `dir`.
fn read_cached(dir: &Path, key: &str) -> Option<Extracted> {
    let meta: Value =
        serde_json::from_slice(&std::fs::read(dir.join("extraction.json")).ok()?).ok()?;
    let names: Vec<String> = serde_json::from_value(meta["names"].clone()).ok()?;
    let x = Extraction::read(&std::fs::read(dir.join("z.bin")).ok()?, names.clone()).ok()?;
    let listed: Vec<String> = serde_json::from_value(meta["variants"].clone()).unwrap_or_default();
    let variants = listed
        .into_iter()
        .map(|v| {
            let bytes = std::fs::read(dir.join("variants").join(&v).join("z.bin")).ok()?;
            Some((v, Extraction::read(&bytes, names.clone()).ok()?))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Extracted {
        x,
        variants,
        key: key.to_owned(),
        cached: true,
        validity_hz: meta["validity_hz"].as_f64().unwrap_or(f64::INFINITY),
        unknowns: serde_json::from_value(meta["unknowns"].clone()).ok()?,
        seconds: None,
        warnings: serde_json::from_value(meta["warnings"].clone()).ok()?,
        assumed: serde_json::from_value(meta["assumed"].clone()).ok()?,
    })
}

/// Stores an extraction where [`read_cached`] looks for it; its record
/// goes last, so a half-written one is never read.
fn write_cached(dir: &Path, e: &Extracted) -> std::io::Result<()> {
    let names: Vec<&String> = e.variants.iter().map(|v| &v.0).collect();
    let meta = json!({"key": e.key, "names": e.x.names, "validity_hz": e.validity_hz,
        "unknowns": e.unknowns, "seconds": e.seconds, "warnings": e.warnings,
        "assumed": e.assumed, "variants": names});
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("z.bin"), e.x.write())?;
    for (name, v) in &e.variants {
        let of = dir.join("variants").join(name);
        std::fs::create_dir_all(&of)?;
        std::fs::write(of.join("z.bin"), v.write())?;
    }
    std::fs::write(dir.join("extraction.json"), meta.to_string())
}

/// Holds the extraction `key` for this process: another run that wants the
/// same one waits here and then reads it, instead of solving it as well.
/// The system lets go of it when the file closes, also after a crash.
fn claim(cache: &Path, key: &str) -> std::io::Result<std::fs::File> {
    let dir = cache.join("pi-ac");
    std::fs::create_dir_all(&dir)?;
    let file = std::fs::File::create(dir.join(format!("{key}.lock")))?;
    file.lock()?;
    Ok(file)
}

/// The extraction for `setup`, from `cache` when it holds it, else solved
/// and stored there.
///
/// # Errors
/// The engine's failure, or a cache that cannot be written.
pub fn extract(
    bundle: (&[u8], &str),
    setup: &ac_cell::api::Setup,
    cache: &Path,
    progress: &mut Progress,
) -> Result<Extracted, Failure> {
    let key = key(bundle.1, setup);
    let dir: PathBuf = cache.join("pi-ac").join(&key);
    // a file system without locks only costs the second solve
    let _claim = claim(cache, &key).ok();
    if let Some(stored) = read_cached(&dir, &key) {
        return Ok(stored);
    }
    let heard = Heard {
        progress: Mutex::new(progress),
        points: 0.into(),
        total: setup.freqs.len(),
        resolving: setup.resolve,
    };
    let o = ac_cell::api::run(bundle.0, setup, &ac_cell::api::Options::default(), &heard).map_err(
        |e| {
            Failure::new(
                if e.cancelled {
                    "cancelled"
                } else {
                    "extract-failed"
                },
                e,
            )
        },
    )?;
    let unknowns = u32::try_from(o.counts.unknowns).ok();
    let of = |z| Extraction {
        names: o.names.clone(),
        freqs: o.freqs.clone(),
        z,
    };
    let x = of(o.z);
    let variants = o.variants.into_iter();
    let assumed = o.assumed.iter().map(|a| RealizedDefault {
        path: a.path(),
        value: a.value.into(),
    });
    let solved = Extracted {
        x,
        key,
        cached: false,
        validity_hz: o.validity_hz,
        unknowns,
        seconds: Some(o.seconds),
        warnings: o.warnings,
        assumed: assumed.collect(),
        variants: variants.map(|(name, z)| (name, of(z))).collect(),
    };
    write_cached(&dir, &solved).map_err(|e| Failure::new("cache-unwritable", e))?;
    Ok(solved)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ports of a check of `rails` on a board of `parts`, with the
    /// setup's other members in `tree`.
    fn planned(
        check: Value,
        rails: &[&str],
        parts: &[(&str, &[&str])],
        tree: Value,
    ) -> Result<Vec<PortSpec>, String> {
        let a: PiAcAnalysis = serde_json::from_value(check).unwrap();
        let mut setup = json!({"schema": "prism.sim.setup", "version": "a0", "name": "t",
            "bundle": {"board_id": "main"}, "analyses": []});
        for (k, v) in tree.as_object().into_iter().flatten() {
            setup[k] = v.clone();
        }
        let setup: SimSetup = serde_json::from_value(setup).unwrap();
        let nets: Vec<String> = rails.iter().map(|r| (*r).to_owned()).collect();
        let parts = parts
            .iter()
            .map(|(p, n)| ((*p).to_owned(), n.iter().map(|n| (*n).to_owned()).collect()))
            .collect();
        let grounds = BTreeMap::from([("U14".to_owned(), vec!["U14.1".to_owned()])]);
        let on = Rails {
            nets: &nets,
            reference: "GND",
            parts: &parts,
            grounds: &grounds,
            links: &Links::default(),
        };
        ports(&a, &on, &setup).map_err(|f| f.code.to_owned())
    }

    fn names(p: &[PortSpec]) -> Vec<(&str, Role)> {
        p.iter().map(|x| (x.part.as_str(), x.role)).collect()
    }

    /// U14 makes +0V9 through L1: no pad of U14 is on the rail.
    const BUCK: &[(&str, &[&str])] = &[
        ("U1", &["+0V9", "GND"]),
        ("U14", &["SW", "GND", "+20V0"]),
        ("L1", &["SW", "+0V9"]),
        ("C1", &["+0V9", "GND"]),
    ];

    #[test]
    fn a_regulator_behind_its_inductor_stands_at_its_terminal() {
        let check = |extra: Value| {
            let mut a = json!({"id": "z", "kind": "pi-ac", "rails": ["0v9"],
                "loads": [{"id": "u1", "part": "U1", "rail": "0v9"}]});
            for (k, v) in extra.as_object().into_iter().flatten() {
                a[k] = v.clone();
            }
            a
        };
        let tree = json!({"terminals": [{"id": "u14-out", "positive": ["main:L1.2"],
                "reference": ["main:U14.1", "main:U14.3"]}],
            "sources": [{"id": "s", "rail": "0v9", "terminal": "u14-out", "component": "main:U14"}]});
        let want = [
            ("U1", Role::Load),
            ("U14", Role::Regulator),
            ("C1", Role::Site),
        ];
        // named by the check, or found in the power tree
        for extra in [json!({"vrm": "U14", "vrm_terminal": "u14-out"}), json!({})] {
            let p = planned(check(extra), &["+0V9"], BUCK, tree.clone()).unwrap();
            assert_eq!(names(&p), want);
            let s = json!(engine_setup(&["+0V9".to_owned()], "GND", &p, &[]));
            assert_eq!(
                s["ports"][1],
                json!({"id": "U14", "positive": ["L1.2"], "reference": ["U14.1", "U14.3"]})
            );
        }
        // a terminal without return pads returns through the part's own
        let mut bare = tree;
        bare["terminals"][0]["reference"] = json!([]);
        let p = planned(check(json!({})), &["+0V9"], BUCK, bare).unwrap();
        assert_eq!(p[1].pins.as_ref().unwrap()[1], ["U14.1"]);
        // named without its terminal it has no pad on the rail: not ignored
        let lost = planned(check(json!({"vrm": "U14"})), &["+0V9"], BUCK, json!({}));
        assert_eq!(lost, Err("regulator-not-found".to_owned()));
    }

    #[test]
    fn a_part_on_two_rails_has_a_port_on_each() {
        // U4 loads +3V3 and makes +1V1 from it; U1 draws from both
        let parts: &[(&str, &[&str])] = &[
            ("U1", &["+3V3", "+1V1", "GND"]),
            ("U3", &["+5V", "+3V3", "GND"]),
            ("U4", &["+3V3", "+1V1", "GND"]),
        ];
        let check = json!({"id": "z", "kind": "pi-ac", "rails": ["3v3", "1v1"], "loads": [
            {"id": "io", "part": "U1", "rail": "3v3"}, {"id": "core", "part": "U1", "rail": "1v1"},
            {"id": "u4", "part": "U4", "rail": "3v3"}]});
        let tree = json!({"terminals": [
                {"id": "a", "positive": ["main:U3.2"], "reference": ["main:U3.3"]},
                {"id": "b", "positive": ["main:U4.2"], "reference": ["main:U4.3"]}],
            "sources": [{"id": "s3", "rail": "3v3", "terminal": "a", "component": "main:U3"},
                {"id": "s1", "rail": "1v1", "terminal": "b", "component": "main:U4"}]});
        let p = planned(check, &["+3V3", "+1V1"], parts, tree).unwrap();
        let got: Vec<(String, Role)> = p.iter().map(|x| (x.name(true), x.role)).collect();
        let want = [
            ("U1@+3V3", Role::Load),
            ("U1@+1V1", Role::Load),
            ("U4@+3V3", Role::Load),
            ("U3@+3V3", Role::Regulator),
            ("U4@+1V1", Role::Regulator),
        ];
        assert_eq!(got, want.map(|(n, r)| (n.to_owned(), r)));
        // U4's pads already stand in a port of their own
        assert!(p[3].pins.is_some() && p[4].pins.is_none());
    }

    /// A PHY whose own regulator makes the rail its core draws from: the
    /// regulator's port is at its inductor, beside the load's.
    #[test]
    fn a_part_that_feeds_itself_has_a_port_for_each() {
        let parts: &[(&str, &[&str])] = &[("U4", &["+1V0", "GND"]), ("L5", &["SW", "+1V0"])];
        let check = json!({"id": "z", "kind": "pi-ac", "rails": ["1v0"],
            "loads": [{"id": "core", "part": "U4", "rail": "1v0"}]});
        let tree = |pin: &str, back: &[&str]| {
            json!({"terminals": [{"id": "a", "positive": [pin], "reference": back},
                {"id": "b", "positive": ["main:U4.3"], "reference": back}],
            "sources": [{"id": "s", "rail": "1v0", "terminal": "a", "component": "main:U4"}],
            "rails": [{"id": "1v0", "net": "main:+1V0", "voltage_v": 1.0}],
            "loads": [{"id": "core", "rail": "1v0", "terminal": "b", "component": "main:U4",
                "current_a": 0.1, "distribution": "uniform"}]})
        };
        let (two, one) = (["main:U4.8", "main:U4.9"], ["main:U4.9"]);
        let p = planned(check.clone(), &["+1V0"], parts, tree("main:L5.2", &two)).unwrap();
        assert_eq!(
            names(&p),
            [("U4", Role::Load), ("U4 output", Role::Regulator)]
        );
        assert_eq!(p[1].component(), "U4");
        let pins = |a: &str, b: &str| Some([vec![a.to_owned()], vec![b.to_owned()]]);
        assert_eq!(p[0].pins, pins("U4.3", "U4.9"));
        assert_eq!(p[1].pins, pins("L5.2", "U4.8"));
        // with one ground pad, or at the load's own, refuse instead of dropping the regulator
        for tree in [tree("main:L5.2", &one), tree("main:U4.3", &two)] {
            let err = planned(check.clone(), &["+1V0"], parts, tree);
            assert_eq!(err, Err("regulator-shares-load-pads".to_owned()));
        }
    }

    #[test]
    fn self_feeding_regulator_resolves_converter_input_and_tree_source_terminal() {
        let parts: &[(&str, &[&str])] = &[
            ("IC1", &["+3V3", "+1V2", "GND"]),
            ("L1", &["SW", "+3V3"]),
            ("U1", &["+2V5", "GND"]),
        ];
        // Case 1: load on the rail is a downstream converter's input (not in setup.loads)
        let check1 = json!({"id": "z", "kind": "pi-ac", "rails": ["3v3"], "vrm": "IC1",
            "vrm_terminal": "out",
            "loads": [{"id": "conv", "part": "IC1", "rail": "3v3"}]});
        let tree1 = json!({
            "rails": [
                {"id": "3v3", "net": "main:+3V3", "voltage_v": 3.3},
                {"id": "1v2", "net": "main:+1V2", "voltage_v": 1.2}
            ],
            "terminals": [
                {"id": "out", "positive": ["main:L1.2"], "reference": ["main:IC1.1", "main:IC1.2"]},
                {"id": "cin", "positive": ["main:IC1.9"], "reference": ["main:IC1.1", "main:IC1.2"]}
            ],
            "sources": [{"id": "s3", "rail": "3v3", "terminal": "out", "component": "main:IC1"}],
            "converters": [{
                "id": "conv", "component": "main:IC1", "input_rail": "3v3",
                "input_terminal": "cin", "output_source": "s1", "kind": "linear"
            }]
        });
        let p1 = planned(check1, &["+3V3"], parts, tree1).unwrap();
        assert_eq!(
            names(&p1),
            [("IC1", Role::Load), ("IC1 output", Role::Regulator)]
        );
        // Case 2: vrm named without vrm_terminal falls back to setup.sources terminal
        let check2 = json!({"id": "z", "kind": "pi-ac", "rails": ["2v5"], "vrm": "U1",
            "loads": [{"id": "u1-load", "part": "U1", "rail": "2v5"}]});
        let tree2 = json!({
            "rails": [{"id": "2v5", "net": "main:+2V5", "voltage_v": 2.5}],
            "terminals": [
                {"id": "out", "positive": ["main:U1.3"], "reference": ["main:U1.1", "main:U1.2"]},
                {"id": "in", "positive": ["main:U1.4"], "reference": ["main:U1.1", "main:U1.2"]}
            ],
            "sources": [{"id": "s2", "rail": "2v5", "terminal": "out", "component": "main:U1"}],
            "loads": [{"id": "u1-load", "rail": "2v5", "terminal": "in", "component": "main:U1",
                "current_a": 0.1, "distribution": "uniform"}]
        });
        let p2 = planned(check2, &["+2V5"], parts, tree2).unwrap();
        assert_eq!(
            names(&p2),
            [("U1", Role::Load), ("U1 output", Role::Regulator)]
        );
    }

    #[test]
    fn source_without_reference_pad_does_not_create_shorted_regulator_port() {
        // A series pass element (e.g. MOSFET load switch) has pads on VIN and VOUT, none on GND.
        let parts: &[(&str, &[&str])] = &[
            ("Q1", &["VIN", "VOUT", "VOUT", "GATE"]),
            ("U1", &["VOUT", "GND"]),
            ("C1", &["VOUT", "GND"]),
        ];
        let check = json!({"id": "z", "kind": "pi-ac", "rails": ["vout"],
            "loads": [{"id": "u1", "part": "U1", "rail": "vout"}]});
        let tree = json!({
            "terminals": [{"id": "q1-out", "positive": ["main:Q1.1", "main:Q1.2"], "reference": []}],
            "sources": [{"id": "s", "rail": "vout", "terminal": "q1-out", "component": "main:Q1"}]
        });
        let p = planned(check, &["VOUT"], parts, tree).unwrap();
        assert_eq!(names(&p), [("U1", Role::Load), ("C1", Role::Site)]);
    }

    #[test]
    fn sites_are_the_two_pin_parts_between_rail_and_reference() {
        let check = json!({"id": "z", "kind": "pi-ac", "rails": ["3v3"],
            "loads": [{"id": "mcu", "part": "U1", "rail": "3v3"}], "vrm": "U5"});
        let parts: &[(&str, &[&str])] = &[
            ("U1", &["+3V3", "GND", "+3V3", "X"]),
            ("U5", &["+3V3", "GND", "VIN"]),
            ("C1", &["+3V3", "GND"]),
            ("C2", &["GND", "+3V3"]),
            ("R1", &["+3V3", "X"]),
            ("C3", &["+1V8", "GND"]),
        ];
        let p = planned(check, &["+3V3"], parts, json!({})).unwrap();
        assert_eq!(
            names(&p),
            [
                ("U1", Role::Load),
                ("U5", Role::Regulator),
                ("C1", Role::Site),
                ("C2", Role::Site)
            ]
        );
        let repeated = [
            ("C9", "1", "+3V3"),
            ("C9", "1", "+3V3"),
            ("C9", "2", "GND"),
            ("C9", "2", "GND"),
        ];
        let n = pads_to_nets(
            repeated
                .iter()
                .map(|(a, b, c)| ((*a).into(), (*b).into(), (*c).into())),
        );
        assert_eq!(n["C9"], ["+3V3", "GND"]);
        let s = engine_setup(&["+3V3".to_owned()], "GND", &p, &[1e6]);
        assert_eq!(json!(s)["ports"][2], json!("C1"));
        assert_ne!(key("a", &s), key("b", &s));
    }
}
