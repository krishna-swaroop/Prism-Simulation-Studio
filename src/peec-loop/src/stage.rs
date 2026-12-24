//! A power stage on its copper: the switches driven, the capacitors and
//! any candidate vias as terminations.
//!
//! The switches of the loop are closed and driven together by one volt;
//! what flows is the loop's admittance. Every capacitor and via site is a
//! port, so which capacitors are fitted, what their impedance is and which
//! vias exist are chosen after the solve ([`Stage::answer`]). The answers
//! are exact on the network: none is an extrapolation.
//!
//! A part stands in the network as flat strips on the board's surface: one
//! from each of its pads to the nearest pad of the other side, as wide as
//! the narrower of the two. Each strip has a port of its own and the ports
//! of a part act together, so how the current divides between its pads comes
//! from the copper. A strip meets the copper along the edge of the pad it
//! starts at, not over the whole pad: the current crosses the pad, and what
//! that adds to the loop is counted. A plane underneath has the part's current above it to
//! return, as on the board. What a part's own body adds to a flat short is
//! its own inductance, and comes with its impedance.

use crate::dcmesh::Origin;
use crate::kernel::{Axis, Bar};
use crate::multiport::{Multiport, Skin, Solved, Terminated, Termination};
use crate::network::{Branch, Network, NetworkError};
use crate::region::{FIRST_SITE, NM, Region, gap};
use board_model::model::ContactKind;
use board_model::poly::Rect;
use sim_numerics::Complex64;
use std::ops::Range;

const SHORT: Complex64 = Complex64::new(0.0, 0.0);
/// Shorter legs of a part's strip are left out (m).
const LEAST_LEG_M: f64 = 1e-6;
/// Depth of a pad's edge a strip lies on (nm).
const FOOT_NM: f64 = 0.1e6;
/// Gaps this close count as equal (nm).
const SAME_GAP_NM: f64 = 1e3;

/// A part joining two pad sets (`REFDES.PAD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub part: String,
    /// Pads towards the hot net.
    pub upper: Vec<String>,
    /// Pads towards the return.
    pub lower: Vec<String>,
}

/// The parts of one loop.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Devices {
    /// High-side switches, or parts holding the whole switch pair.
    pub high: Vec<Device>,
    /// Low-side switches; empty when `high` holds them.
    pub low: Vec<Device>,
    pub capacitors: Vec<Device>,
    /// The parts stand between their pads as they are, each pad set one node
    /// and no strip: how a filament solver places its ports.
    pub ideal: bool,
}

impl Devices {
    /// Every device, in the order of the ports.
    fn all(&self) -> impl Iterator<Item = &Device> {
        let switches = self.high.iter().chain(&self.low);
        switches.chain(&self.capacitors)
    }
}

/// Why a stage cannot be solved.
#[derive(Debug, thiserror::Error)]
pub enum StageError {
    #[error("no pad of {part} ({pads}) is on the copper solved")]
    Pad { part: String, pads: String },
    #[error("both ends of {0} are one piece of copper")]
    Shorted(String),
    #[error(transparent)]
    Network(#[from] NetworkError),
}

/// A solved stage.
#[derive(Debug)]
pub struct Stage {
    pub region: Region,
    pub devices: Devices,
    /// The network solved: copper with contacts merged, and its ports in
    /// the order high, low, capacitors, sites.
    pub net: Network,
    pub origins: Vec<Origin>,
    /// Ports of each device, in the order high, low, capacitors.
    device_ports: Vec<Range<usize>>,
    /// Per site asked for, its port; `None` where it met no copper.
    site_port: Vec<Option<usize>>,
    multiport: Multiport,
    solved: Vec<Solved>,
}

/// The loop with given parts, per ampere of loop current.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// Loop impedance seen by the switches (Ω).
    pub z: Complex64,
    pub inductance_h: f64,
    /// Each device's share of the loop current, complex.
    pub high: Vec<Complex64>,
    pub low: Vec<Complex64>,
    pub capacitors: Vec<Complex64>,
    /// Port voltages and currents for one ampere of loop current.
    pub ports: Terminated,
}

/// Node renaming as contacts are tied together.
struct Ties(Vec<usize>);

impl Ties {
    fn find(&self, mut n: usize) -> usize {
        while self.0[n] != n {
            n = self.0[n];
        }
        n
    }

    /// Makes `nodes` a single one; `None` when there are none.
    fn join(&mut self, nodes: impl IntoIterator<Item = usize>) -> Option<usize> {
        let mut nodes = nodes.into_iter();
        let root = nodes.next()?;
        let root = self.find(root);
        for n in nodes {
            let r = self.find(n);
            self.0[r] = root;
        }
        Some(root)
    }
}

/// A pad of a device that is on the copper solved.
#[derive(Clone, Copy)]
struct Land<'a> {
    slice: &'a str,
    area: Rect,
    key: &'a str,
}

fn lands<'a>(region: &'a Region, keys: &[String]) -> Vec<Land<'a>> {
    let mut out = Vec::new();
    for plane in &region.model.planes {
        for contact in &plane.contacts {
            if let ContactKind::Pad(key) = &contact.kind
                && keys.contains(key)
                && region.mesh.pads.get(key).is_some_and(Option::is_some)
            {
                out.push(Land {
                    slice: &plane.slice_key,
                    area: contact.bounds,
                    key,
                });
            }
        }
    }
    out
}

/// The pads a part joins: each pad with the nearest of the other side on its
/// slice, every pair once. Pads of one side equally near all count.
fn pairs<'a>(upper: &[Land<'a>], lower: &[Land<'a>]) -> Vec<[Land<'a>; 2]> {
    let nearest = |from: &Land<'a>, to: &[Land<'a>]| -> Vec<usize> {
        let far = |k: usize| gap(&from.area, &to[k].area);
        let there: Vec<usize> = (0..to.len())
            .filter(|&k| to[k].slice == from.slice)
            .collect();
        let least = there.iter().map(|&k| far(k)).fold(f64::INFINITY, f64::min);
        there
            .into_iter()
            .filter(|&k| far(k) <= least + SAME_GAP_NM)
            .collect()
    };
    let mut out = std::collections::BTreeSet::new();
    for (u, pad) in upper.iter().enumerate() {
        out.extend(nearest(pad, lower).into_iter().map(|l| (u, l)));
    }
    for (l, pad) in lower.iter().enumerate() {
        out.extend(nearest(pad, upper).into_iter().map(|u| (u, l)));
    }
    out.into_iter().map(|(u, l)| [upper[u], lower[l]]).collect()
}

/// One leg of a strip: its bar, and whether the current from the upper to
/// the lower pad runs against its axis.
type Leg = (Bar, bool);

/// A leg along axis `k` (0: X, 1: Y) from `from` to `to`, centred on
/// `across` and `width` wide, at height `z` (m).
fn leg(k: usize, [from, to]: [f64; 2], (across, width): (f64, f64), z: f64) -> Option<Leg> {
    let (mut min, mut max) = ([0.0, 0.0, z], [0.0, 0.0, z]);
    (min[k], max[k]) = (from.min(to), from.max(to));
    (min[1 - k], max[1 - k]) = (across - width / 2.0, across + width / 2.0);
    let axis = [Axis::X, Axis::Y][k];
    let bar = Bar::new(min, max, axis).ok()?;
    (max[k] - min[k] > LEAST_LEG_M).then_some((bar, to < from))
}

/// Where the shortest line between two spans starts and ends: the middle of
/// their overlap, or the facing ends.
fn facing(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let (lo, hi) = (a[0].max(b[0]), a[1].min(b[1]));
    if lo <= hi {
        [f64::midpoint(lo, hi); 2]
    } else if a[1] < b[0] {
        [a[1], b[0]]
    } else {
        [a[0], b[1]]
    }
}

/// The nodes of a pad's copper.
fn whole(region: &Region, pad: &Land<'_>) -> Vec<usize> {
    let spread = region.mesh.pad_spread.get(pad.key).into_iter().flatten();
    spread.map(|&(n, _)| n as usize).collect()
}

/// The nodes of a pad's copper along `edge` (nm), where a strip meets it:
/// the row of fragments nearest to it, and those a foot's depth away.
fn foot(region: &Region, pad: &Land<'_>, edge: &Rect) -> Vec<usize> {
    let mesh = &region.mesh;
    let on = whole(region, pad);
    let away = mesh
        .fragments
        .iter()
        .zip(&mesh.unknown_of)
        .filter_map(|(f, &n)| {
            let here = region.model.planes[f.plane as usize].slice_key == pad.slice;
            let [x, y] = f.centroid_m.map(|v| v * NM);
            let at = Rect {
                min_x: x,
                min_y: y,
                max_x: x,
                max_y: y,
            };
            (here && on.contains(&(n as usize))).then(|| (gap(&at, edge), n as usize))
        });
    let away: Vec<(f64, usize)> = away.collect();
    let least = away.iter().map(|a| a.0).fold(f64::INFINITY, f64::min);
    let reach = FOOT_NM.max(least + SAME_GAP_NM);
    let near = away.into_iter().filter(|a| a.0 <= reach);
    near.map(|a| a.1).collect()
}

/// Where a strip starts and ends (nm): the pads' edges it meets.
fn edges([u, l]: &[Land<'_>; 2]) -> [Rect; 2] {
    let (a, b) = (&u.area, &l.area);
    let x = facing([a.min_x, a.max_x], [b.min_x, b.max_x]);
    let y = facing([a.min_y, a.max_y], [b.min_y, b.max_y]);
    let half = |a: [f64; 2], b: [f64; 2]| (a[1] - a[0]).min(b[1] - b[0]) / 2.0;
    let wide = [
        half([a.min_x, a.max_x], [b.min_x, b.max_x]),
        half([a.min_y, a.max_y], [b.min_y, b.max_y]),
    ];
    // across the way it leaves the pad: along the longer one first
    let main = usize::from((y[1] - y[0]).abs() > (x[1] - x[0]).abs());
    let bent = (x[1] - x[0]).abs().min((y[1] - y[0]).abs()) > LEAST_LEG_M * NM;
    [(0, main), (1, if bent { 1 - main } else { main })].map(|(end, along)| {
        let grow = |k: usize| if k == along { 0.0 } else { wide[k] };
        Rect {
            min_x: x[end] - grow(0),
            max_x: x[end] + grow(0),
            min_y: y[end] - grow(1),
            max_y: y[end] + grow(1),
        }
    })
}

/// The strip between two pads of one slice: a leg along the longer way, then
/// one across it.
fn strip(region: &Region, [u, l]: &[Land<'_>; 2]) -> Vec<Leg> {
    let Some(slice) = region.model.conductor(u.slice) else {
        return Vec::new();
    };
    let half = slice.thickness_m.unwrap_or(0.0) / 2.0;
    let first = region.model.conductors.first();
    let top = first.is_some_and(|c| c.key == slice.key);
    let z = -(slice.mid_depth_m + if top { -half } else { half });
    let span = |r: &Rect| [[r.min_x / NM, r.max_x / NM], [r.min_y / NM, r.max_y / NM]];
    let (a, b) = (span(&u.area), span(&l.area));
    let ways = [facing(a[0], b[0]), facing(a[1], b[1])];
    let width = |k: usize| (a[k][1] - a[k][0]).min(b[k][1] - b[k][0]);
    let far = |k: usize| (ways[k][1] - ways[k][0]).abs();
    let main = usize::from(far(1) > far(0));
    let cross = 1 - main;
    [
        leg(main, ways[main], (ways[cross][0], width(cross)), z),
        leg(cross, ways[cross], (ways[main][1], width(main)), z),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The stage's network before it is solved.
struct Assembly {
    net: Network,
    origins: Vec<Origin>,
    skins: Vec<Option<Skin>>,
    device_ports: Vec<Range<usize>>,
    site_port: Vec<Option<usize>>,
}

impl Assembly {
    /// A port between `upper` and `lower` through a strip.
    fn port(&mut self, [upper, lower]: [usize; 2], strip: Vec<Leg>) {
        let mut from = upper;
        for (bar, against) in strip {
            let to = self.net.nodes;
            self.net.nodes += 1;
            self.net.branches.push(Branch {
                element: Some(bar.into()),
                nodes: if against { [to, from] } else { [from, to] },
                r: 0.0,
            });
            self.origins.push(Origin::Part);
            self.skins.push(None);
            from = to;
        }
        self.net.ports.push([from, lower]);
    }
}

/// A device's ports to be: the nodes each joins and the strip in between.
type Joins = Vec<([usize; 2], Vec<Leg>)>;

fn joins(region: &Region, ties: &mut Ties, d: &Device, ideal: bool) -> Result<Joins, StageError> {
    let sides = [&d.upper, &d.lower].map(|keys| lands(region, keys));
    for (pads, keys) in sides.iter().zip([&d.upper, &d.lower]) {
        if pads.is_empty() {
            return Err(StageError::Pad {
                part: d.part.clone(),
                pads: keys.join(", "),
            });
        }
    }
    let pairs = pairs(&sides[0], &sides[1]);
    if ideal || pairs.is_empty() {
        let all = |pads: &Vec<Land<'_>>| -> Vec<usize> {
            pads.iter().flat_map(|p| whole(region, p)).collect()
        };
        let ends = [ties.join(all(&sides[0])), ties.join(all(&sides[1]))];
        let [Some(upper), Some(lower)] = ends else {
            return Ok(Vec::new());
        };
        return Ok(vec![([upper, lower], Vec::new())]);
    }
    let mut out = Vec::new();
    for pair in &pairs {
        let at = edges(pair);
        let ends = [
            ties.join(foot(region, &pair[0], &at[0])),
            ties.join(foot(region, &pair[1], &at[1])),
        ];
        if let [Some(upper), Some(lower)] = ends {
            out.push(([upper, lower], strip(region, pair)));
        }
    }
    Ok(out)
}

fn assemble(region: &Region, devices: &Devices, sites: usize) -> Result<Assembly, StageError> {
    let source = &region.extracted;
    let mut ties = Ties((0..source.net.nodes).collect());
    let mut out = Assembly {
        net: Network {
            nodes: source.net.nodes,
            ..Network::default()
        },
        origins: Vec::new(),
        skins: Vec::new(),
        device_ports: Vec::new(),
        site_port: vec![None; sites],
    };
    let mut joined = Vec::new();
    for d in devices.all() {
        joined.push((&d.part, joins(region, &mut ties, d, devices.ideal)?));
    }
    for (part, joins) in joined {
        let first = out.net.ports.len();
        for (ends, strip) in joins {
            let ends = ends.map(|n| ties.find(n));
            if ends[0] == ends[1] {
                return Err(StageError::Shorted(part.clone()));
            }
            out.port(ends, strip);
        }
        out.device_ports.push(first..out.net.ports.len());
    }
    for (k, branch) in source.net.branches.iter().enumerate() {
        // a hanging face's correction has no inductance: at high frequency
        // it would short the fine cells it joins. Without it the DC
        // resistance changes by a fraction of a percent.
        if source.origins[k] == Origin::Correction {
            continue;
        }
        let mut branch = *branch;
        branch.nodes = branch.nodes.map(|n| ties.find(n));
        if branch.nodes[0] == branch.nodes[1] {
            continue;
        }
        if let Origin::Barrel { hole } = source.origins[k]
            && let Some(site) = hole.checked_sub(FIRST_SITE)
        {
            // the site's upper end opens onto a port: closed, the via exists
            let node = out.net.nodes;
            out.net.nodes += 1;
            if let Some(slot) = out.site_port.get_mut(site as usize) {
                *slot = Some(out.net.ports.len());
            }
            out.net.ports.push([branch.nodes[1], node]);
            branch.nodes[1] = node;
        }
        out.net.branches.push(branch);
        out.origins.push(source.origins[k]);
        out.skins.push(source.skins[k]);
    }
    Ok(out)
}

impl Stage {
    /// Solves `devices` on `region` at every frequency of `f_hz`.
    ///
    /// # Errors
    /// A device with no pad on the copper, or a solve that fails.
    pub fn solve(
        region: Region,
        devices: Devices,
        sites: usize,
        f_hz: &[f64],
    ) -> Result<Self, StageError> {
        use rayon::prelude::*;
        let a = assemble(&region, &devices, sites)?;
        let multiport = Multiport::prepare(&a.net, &a.skins)?;
        let solved: Result<Vec<Solved>, NetworkError> =
            f_hz.par_iter().map(|&f| multiport.solve(f)).collect();
        Ok(Self {
            region,
            devices,
            net: a.net,
            origins: a.origins,
            device_ports: a.device_ports,
            site_port: a.site_port,
            multiport,
            solved: solved?,
        })
    }

    /// The ports of the high-side switches, by switch.
    #[must_use]
    pub fn high_ports(&self) -> &[Range<usize>] {
        &self.device_ports[..self.devices.high.len()]
    }

    /// Whether site `k` met copper on both its slices.
    #[must_use]
    pub fn has_site(&self, k: usize) -> bool {
        self.site_port.get(k).is_some_and(Option::is_some)
    }

    /// The loop at frequency index `k` with `capacitors` as given (`None`:
    /// not fitted) and vias at `sites`. `None` when nothing closes the loop.
    #[must_use]
    pub fn answer(
        &self,
        k: usize,
        capacitors: &[Option<Complex64>],
        sites: &[usize],
    ) -> Option<Answer> {
        if !capacitors.iter().any(Option::is_some) {
            return None;
        }
        let (h, l) = (self.devices.high.len(), self.devices.low.len());
        let mut on = vec![Termination::Open; self.net.ports.len()];
        for (d, ports) in self.device_ports.iter().enumerate() {
            let each = match d.checked_sub(h + l) {
                None if d < h => Termination::Source(Complex64::new(1.0, 0.0)),
                None => Termination::Load(SHORT),
                Some(c) => match capacitors.get(c).copied().flatten() {
                    // its ports in parallel are the part
                    Some(z) => Termination::Load(z * ports.len() as f64),
                    None => Termination::Open,
                },
            };
            on[ports.clone()].fill(each);
        }
        for port in sites
            .iter()
            .filter_map(|&s| self.site_port.get(s).copied().flatten())
        {
            on[port] = Termination::Load(SHORT);
        }
        let solved = self.solved.get(k)?;
        let t = solved.terminate(&on)?;
        let current = |d: &Range<usize>| -> Complex64 { t.i[d.clone()].iter().sum() };
        let total: Complex64 = self.high_ports().iter().map(current).sum();
        if total.norm() <= f64::MIN_POSITIVE {
            return None;
        }
        let z = total.inv();
        let share = |devices: Range<usize>, sign: f64| {
            let each = self.device_ports[devices].iter();
            each.map(|d| current(d) * z * sign).collect()
        };
        Some(Answer {
            z,
            inductance_h: z.im / solved.w(),
            high: share(0..h, 1.0),
            low: share(h..h + l, -1.0),
            capacitors: share(h + l..h + l + self.devices.capacitors.len(), -1.0),
            ports: Terminated {
                v: t.v.iter().map(|v| v * z).collect(),
                i: t.i.iter().map(|i| i * z).collect(),
            },
        })
    }

    /// Current of every branch of [`Stage::net`] in `answer`, which must be
    /// of frequency index `k`, for one ampere of loop current.
    #[must_use]
    pub fn branch_currents(&self, k: usize, answer: &Answer) -> Vec<Complex64> {
        self.solved.get(k).map_or_else(Vec::new, |s| {
            self.multiport.branch_currents(s, &answer.ports.v)
        })
    }
}
