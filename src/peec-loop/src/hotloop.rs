//! Which parts carry a switching converter's commutation loop, from the
//! board's pads and nets alone.
//!
//! The loop is the path the current jumps into at every switching edge:
//! capacitor, high-side switch, low-side switch, return, capacitor. Its
//! capacitors stand on the *hot* net, the rail the switch node is chopped
//! from: the input of a buck, the output of a boost. The switch node itself
//! is the net an inductor shares with a switching part.
//!
//! What a part is comes from the setup's model kind when it has one, else
//! from the letters of its reference designator. Anything not found is
//! named in [`NotFound`]; nothing is guessed.

use std::collections::{BTreeMap, BTreeSet};

/// Pads of a part: pad number to net.
pub type Pads = BTreeMap<String, String>;

/// What a part does in a power stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartClass {
    Capacitor,
    Inductor,
    /// Resistor, bead, jumper, fuse or net tie: joins two nets at DC.
    Series,
    /// Anything that can switch: an IC, a transistor or a diode.
    Active,
    /// Connectors, test points and the like.
    Other,
}

impl PartClass {
    /// The class of a setup's device model kind (`DeviceModelKind`).
    #[must_use]
    pub fn of_model(kind: &str) -> Option<Self> {
        Some(match kind {
            "capacitor" => Self::Capacitor,
            "inductor" => Self::Inductor,
            "resistor" | "jumper" | "shunt" | "ferrite-bead" => Self::Series,
            "regulator" | "load" => Self::Active,
            "connector-pin" => Self::Other,
            _ => return None,
        })
    }

    /// The class the letters of a reference designator stand for.
    #[must_use]
    pub fn of_refdes(refdes: &str) -> Self {
        let letters: String = refdes
            .chars()
            .take_while(char::is_ascii_alphabetic)
            .collect();
        match letters.to_ascii_uppercase().as_str() {
            "C" => Self::Capacitor,
            "L" => Self::Inductor,
            "R" | "RS" | "FB" | "F" | "JP" | "NT" => Self::Series,
            "U" | "IC" | "Q" | "D" | "T" | "M" | "V" => Self::Active,
            _ => Self::Other,
        }
    }
}

/// A part as the finder sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub class: PartClass,
    pub pads: Pads,
}

impl Part {
    fn on(&self, net: &str) -> bool {
        self.pads.values().any(|n| n == net)
    }

    /// The part's pads on `net`, in order.
    #[must_use]
    pub fn pads_on(&self, net: &str) -> Vec<String> {
        let on = self.pads.iter().filter(|(_, n)| *n == net);
        on.map(|(p, _)| p.clone()).collect()
    }

    /// The nets of a part with exactly two.
    fn two_nets(&self) -> Option<[&str; 2]> {
        let nets: BTreeSet<&str> = self.pads.values().map(String::as_str).collect();
        let mut nets = nets.into_iter();
        match (nets.next(), nets.next(), nets.next()) {
            (Some(a), Some(b), None) => Some([a, b]),
            _ => None,
        }
    }
}

/// The board's parts by reference designator.
pub type Parts = BTreeMap<String, Part>;

/// A converter as the power tree states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Converter<'a> {
    pub part: &'a str,
    pub input_net: &'a str,
    pub output_net: &'a str,
    pub return_net: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    Buck,
    Boost,
}

/// A switch, or a pair of switches in one package, between two pad sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switch {
    pub part: String,
    /// Pad numbers towards the hot net, and towards the return.
    pub upper: Vec<String>,
    pub lower: Vec<String>,
}

/// The switches of one loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cell {
    /// Both switches in one part, from its hot pads to its return pads: the
    /// switch-node copper is outside the loop.
    Integrated(Switch),
    /// Separate switches; the switch-node copper joins them.
    Discrete { high: Vec<Switch>, low: Vec<Switch> },
}

/// One commutation loop: one per switch node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotLoop {
    pub topology: Topology,
    pub hot_net: String,
    pub switch_net: String,
    pub return_net: String,
    pub inductors: Vec<String>,
    pub cell: Cell,
    /// Two-net capacitors between the hot net and the return, board-wide.
    pub capacitors: Vec<String>,
}

/// What stopped the search, in words a layout engineer can act on.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NotFound {
    #[error("{0} is not on the board")]
    Converter(String),
    #[error(
        "no switch node: no inductor joins {part} or its switches to {output} (buck) or {input} (boost)"
    )]
    SwitchNode {
        part: String,
        input: String,
        output: String,
    },
    #[error("{inductor} joins two switch nodes, {nets}: a buck-boost stage is not supported")]
    BuckBoost { inductor: String, nets: String },
    #[error("no high-side switch between {hot} and the switch node {switch}")]
    HighSide { hot: String, switch: String },
    #[error("no low-side switch between the switch node {switch} and {ret}")]
    LowSide { switch: String, ret: String },
}

/// `net` and the nets one series part away from it, without `not`.
fn reach<'a>(parts: &'a Parts, net: &'a str, not: &str) -> BTreeSet<&'a str> {
    let mut out = BTreeSet::from([net]);
    for part in parts.values().filter(|p| p.class == PartClass::Series) {
        match part.two_nets() {
            Some([a, b]) if a == net && b != not => out.insert(b),
            Some([a, b]) if b == net && a != not => out.insert(a),
            _ => false,
        };
    }
    out
}

/// A search for one converter's loops.
struct Search<'a> {
    parts: &'a Parts,
    c: Converter<'a>,
    /// The converter's own part.
    own: &'a Part,
    input: BTreeSet<&'a str>,
    output: BTreeSet<&'a str>,
}

/// A switch node with the inductors on it.
struct Node<'a> {
    net: &'a str,
    topology: Topology,
    inductors: Vec<String>,
}

impl<'a> Search<'a> {
    fn new(parts: &'a Parts, c: Converter<'a>) -> Result<Self, NotFound> {
        let own = parts
            .get(c.part)
            .ok_or_else(|| NotFound::Converter(c.part.to_owned()))?;
        Ok(Self {
            parts,
            c,
            own,
            input: reach(parts, c.input_net, c.return_net),
            output: reach(parts, c.output_net, c.return_net),
        })
    }

    fn supply(&self, net: &str) -> bool {
        self.input.contains(net) || self.output.contains(net) || net == self.c.return_net
    }

    /// Whether a capacitor holds `net` to the return.
    fn smoothed(&self, net: &str) -> bool {
        let holds = |p: &Part| {
            let nets = p.two_nets();
            nets.is_some_and(|n| n.contains(&net) && n.contains(&self.c.return_net))
        };
        let mut all = self.parts.values();
        all.any(|p| p.class == PartClass::Capacitor && holds(p))
    }

    /// Whether `net` is switched by the converter: it has a pad there, or
    /// an active part there shares a control net with it. A part on a
    /// smoothed net may share an enable or power-good net, but is no switch.
    fn switched(&self, net: &str) -> bool {
        if self.supply(net) {
            return false;
        }
        let driven = |p: &Part| {
            let mut nets = p.pads.values();
            p.class == PartClass::Active
                && p.on(net)
                && nets.any(|n| n != net && !self.supply(n) && self.own.on(n))
        };
        self.own.on(net) || (!self.smoothed(net) && self.parts.values().any(driven))
    }

    /// The stage an inductor from a switch node to `far` makes.
    fn topology(&self, far: &str) -> Option<Topology> {
        if self.output.contains(far) {
            Some(Topology::Buck)
        } else {
            self.input.contains(far).then_some(Topology::Boost)
        }
    }

    /// Every switch node, with its inductors.
    fn nodes(&self) -> Result<Vec<Node<'a>>, NotFound> {
        let mut out: Vec<Node<'a>> = Vec::new();
        let inductors = self
            .parts
            .iter()
            .filter(|(_, p)| p.class == PartClass::Inductor);
        for (name, part) in inductors {
            let Some([a, b]) = part.two_nets() else {
                continue;
            };
            if self.switched(a) && self.switched(b) {
                return Err(NotFound::BuckBoost {
                    inductor: name.clone(),
                    nets: format!("{a} and {b}"),
                });
            }
            for (net, far) in [(a, b), (b, a)] {
                let Some(topology) = self.topology(far).filter(|_| self.switched(net)) else {
                    continue;
                };
                match out.iter_mut().find(|n| n.net == net) {
                    Some(node) => node.inductors.push(name.clone()),
                    None => out.push(Node {
                        net,
                        topology,
                        inductors: vec![name.clone()],
                    }),
                }
            }
        }
        // a converter with switch pins drives no switch nodes of others
        if out.iter().any(|n| self.own.on(n.net)) {
            out.retain(|n| self.own.on(n.net));
        }
        if out.is_empty() {
            return Err(NotFound::SwitchNode {
                part: self.c.part.to_owned(),
                input: self.c.input_net.to_owned(),
                output: self.c.output_net.to_owned(),
            });
        }
        Ok(out)
    }

    /// The hot net of `node`: the supply net the switches stand on, the
    /// rail itself before one behind a bead or shunt.
    fn hot(&self, node: &Node<'_>) -> &'a str {
        let (rail, nets) = match node.topology {
            Topology::Buck => (self.c.input_net, &self.input),
            Topology::Boost => (self.c.output_net, &self.output),
        };
        let stands = |net: &str| {
            let on = |p: &Part| p.class == PartClass::Active && p.on(net) && p.on(node.net);
            self.parts.values().any(on)
        };
        if stands(rail) {
            return rail;
        }
        nets.iter().copied().find(|n| stands(n)).unwrap_or(rail)
    }

    /// Active parts other than the converter on `a` and `b`, off `not`.
    fn between(&self, a: &str, b: &str, not: &str) -> Vec<Switch> {
        let external = |(name, p): &(&String, &Part)| {
            name.as_str() != self.c.part
                && p.class == PartClass::Active
                && p.on(a)
                && p.on(b)
                && !p.on(not)
        };
        let all = self.parts.iter().filter(external);
        all.map(|(name, p)| switch(name, p, a, b)).collect()
    }

    /// The part with both switches of `net`: a power stage, else the
    /// converter itself.
    fn pair(&self, hot: &str, net: &str) -> Option<Switch> {
        let ret = self.c.return_net;
        let whole = |p: &Part| [hot, net, ret].iter().all(|n| p.on(n));
        let stage = self.parts.iter().find(|(name, p)| {
            name.as_str() != self.c.part && p.class == PartClass::Active && whole(p)
        });
        if let Some((name, p)) = stage {
            return Some(switch(name, p, hot, ret));
        }
        whole(self.own).then(|| switch(self.c.part, self.own, hot, ret))
    }

    /// The switches of the loop at `net`: separate transistors first, then
    /// a power stage, then the converter's own.
    fn cell(&self, hot: &str, net: &str) -> Result<Cell, NotFound> {
        let ret = self.c.return_net;
        let own = |a: &str, b: &str| {
            (self.own.on(a) && self.own.on(b)).then(|| switch(self.c.part, self.own, a, b))
        };
        let (high, low) = (self.between(hot, net, ret), self.between(net, ret, hot));
        if high.is_empty()
            && low.is_empty()
            && let Some(pair) = self.pair(hot, net)
        {
            return Ok(Cell::Integrated(pair));
        }
        let or_own = |found: Vec<Switch>, a: &str, b: &str| {
            if found.is_empty() {
                own(a, b).into_iter().collect()
            } else {
                found
            }
        };
        let (high, low) = (or_own(high, hot, net), or_own(low, net, ret));
        if high.is_empty() {
            return Err(NotFound::HighSide {
                hot: hot.to_owned(),
                switch: net.to_owned(),
            });
        }
        if low.is_empty() {
            return Err(NotFound::LowSide {
                switch: net.to_owned(),
                ret: ret.to_owned(),
            });
        }
        Ok(Cell::Discrete { high, low })
    }

    fn capacitors(&self, hot: &str) -> Vec<String> {
        let joins = |p: &Part| {
            p.class == PartClass::Capacitor
                && p.two_nets()
                    .is_some_and(|n| n.contains(&hot) && n.contains(&self.c.return_net))
        };
        let all = self.parts.iter().filter(|(_, p)| joins(p));
        all.map(|(name, _)| name.clone()).collect()
    }
}

fn switch(name: &str, part: &Part, upper: &str, lower: &str) -> Switch {
    Switch {
        part: name.to_owned(),
        upper: part.pads_on(upper),
        lower: part.pads_on(lower),
    }
}

/// The commutation loops of `converter`, one per switch node (phase).
///
/// # Errors
/// The first thing the loop needs that the board does not show.
pub fn find(parts: &Parts, converter: Converter<'_>) -> Result<Vec<HotLoop>, NotFound> {
    let s = Search::new(parts, converter)?;
    s.nodes()?
        .into_iter()
        .map(|node| {
            let hot = s.hot(&node);
            Ok(HotLoop {
                topology: node.topology,
                hot_net: hot.to_owned(),
                switch_net: node.net.to_owned(),
                return_net: converter.return_net.to_owned(),
                cell: s.cell(hot, node.net)?,
                inductors: node.inductors,
                capacitors: s.capacitors(hot),
            })
        })
        .collect()
}

/// The nets of `part` an inductor also stands on, besides supplies: each of
/// a multi-output part's switch nodes. Its hot pads are shared out between
/// them by distance.
#[must_use]
pub fn switch_nets(parts: &Parts, part: &str, supplies: &[&str]) -> BTreeSet<String> {
    let Some(own) = parts.get(part) else {
        return BTreeSet::new();
    };
    let inductive = |net: &str| {
        let mut all = parts.values();
        all.any(|p| p.class == PartClass::Inductor && p.on(net))
    };
    own.pads
        .values()
        .filter(|n| !supplies.contains(&n.as_str()) && inductive(n))
        .cloned()
        .collect()
}
