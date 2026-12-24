//! The board as the loop finder and the solver see it: parts with their
//! pads and nets, the converters the power tree names, the copper of the
//! loops' nets and its resistance.

use super::Request;
use crate::output::Failure;
use board_model::model::{BoardModel, ContactKind};
use board_model::planes;
use board_model::poly::Rect;
use dc_grid::circuit::Plating;
use dc_grid::material::{self, SetupMaterials, SliceInput};
use dc_grid::settings;
use peec_loop::hotloop::{self, Cell, HotLoop, Part, PartClass, Parts};
use peec_loop::region::{Copper, Site, Window};
use peec_loop::stage::{Device, Devices};
use prism_geometry::Geometry;
use prism_geometry::gaps::Assumptions;
use sim_contracts::{Defaults, SimSetup, split_pin_ref, split_ref};
use std::collections::{BTreeMap, BTreeSet};

/// A pad's copper on one slice.
#[derive(Clone, Debug)]
pub struct Pad {
    pub slice: String,
    pub area: Rect,
}

pub struct Board {
    /// Board id, the prefix of every reference.
    pub id: String,
    pub parts: Parts,
    /// Parts the setup leaves unpopulated.
    free: BTreeSet<String>,
    /// Copper of the loops' nets.
    pub model: BoardModel,
    /// By `REFDES.PAD`.
    pads: BTreeMap<String, Vec<Pad>>,
}

/// A converter as the tree states it, on the board's nets.
#[derive(Clone, Debug)]
pub struct Ask {
    pub id: String,
    pub part: String,
    pub input_net: String,
    pub output_net: String,
    pub return_net: String,
    pub input_v: f64,
    pub output_v: f64,
    pub switching_hz: Option<f64>,
    /// Highest inductance the tree allows the loop's copper.
    pub limit_h: Option<f64>,
}

impl Ask {
    pub fn converter(&self) -> hotloop::Converter<'_> {
        hotloop::Converter {
            part: &self.part,
            input_net: &self.input_net,
            output_net: &self.output_net,
            return_net: &self.return_net,
        }
    }
}

fn bare(reference: &str) -> &str {
    split_ref(reference).map_or(reference, |r| r.1)
}

/// The key of the net the setup names, by key or by name.
fn net_key(geometry: &Geometry<'_>, reference: &str) -> Result<String, Failure> {
    let name = bare(reference);
    let nets = geometry.nets();
    let by_key = nets.iter().find(|n| n.key == name);
    by_key
        .or_else(|| nets.iter().find(|n| n.name == name))
        .map(|n| n.key.clone())
        .ok_or_else(|| Failure::new("net-not-found", format!("{name} is not on the board")))
}

impl Board {
    pub fn new(setup: &SimSetup, geometry: &Geometry<'_>) -> Result<Self, Failure> {
        let components = setup
            .components()
            .map_err(|e| Failure::new("setup-unreadable", e))?;
        let mut free = BTreeSet::new();
        let mut kinds = BTreeMap::new();
        for (reference, c) in &components {
            let part = bare(reference).to_owned();
            if c.source == "ignored" {
                free.insert(part.clone());
            }
            if let Some(m) = &c.model {
                kinds.insert(part, m.kind.clone());
            }
        }
        let mut parts = Parts::new();
        for entry in geometry.binding() {
            let (Some(part), Some(pad), Some(net)) =
                (&entry.refdes, &entry.pad_number, &entry.net_key)
            else {
                continue;
            };
            let known = kinds.get(part).and_then(|k| PartClass::of_model(k));
            let on = parts.entry(part.clone()).or_insert_with(|| Part {
                class: known.unwrap_or_else(|| PartClass::of_refdes(part)),
                pads: hotloop::Pads::new(),
            });
            on.pads.entry(pad.clone()).or_insert_with(|| net.clone());
        }
        Ok(Self {
            id: setup.bundle.board_id.clone(),
            parts,
            free,
            model: BoardModel::default(),
            pads: BTreeMap::new(),
        })
    }

    /// A board `main` of `parts` without copper, those named `free` not
    /// populated.
    #[cfg(test)]
    pub fn of(parts: Parts, free: &[&str]) -> Self {
        Self {
            id: "main".into(),
            parts,
            free: free.iter().map(|p| (*p).to_owned()).collect(),
            model: BoardModel::default(),
            pads: BTreeMap::new(),
        }
    }

    /// `board_id:thing`.
    pub fn reference(&self, thing: &str) -> String {
        format!("{}:{thing}", self.id)
    }

    pub fn fitted(&self, part: &str) -> bool {
        !self.free.contains(part)
    }

    pub fn pad(&self, pad: &str) -> &[Pad] {
        self.pads.get(pad).map_or(&[], Vec::as_slice)
    }

    /// Every pad of `part` on the copper lowered.
    pub fn part_pads(&self, part: &str) -> Vec<&Pad> {
        let numbers = self.parts.get(part).map(|p| p.pads.keys());
        let keys = numbers.into_iter().flatten();
        keys.flat_map(|n| self.pad(&format!("{part}.{n}")))
            .collect()
    }

    /// The converter `id` of the tree.
    ///
    /// # Errors
    /// No such switching converter, or a fact of it that is missing.
    pub fn ask(&self, setup: &SimSetup, geometry: &Geometry<'_>, id: &str) -> Result<Ask, Failure> {
        let missing = |what: &str| Failure::new("setup-incomplete", format!("{id}: {what}"));
        let found = setup.converters.iter().find(|c| c.id == id);
        let c = found.ok_or_else(|| Failure::new("no-converter", format!("no converter {id}")))?;
        if c.kind.as_deref().is_some_and(|k| k != "switching") {
            let text = format!("{id} is a linear converter: it has no switched loop");
            return Err(Failure::new("not-switching", text));
        }
        let input = setup
            .rail(&c.input_rail)
            .ok_or_else(|| missing("its input rail is not in the setup"))?;
        let source = setup.sources.iter().find(|s| s.id == c.output_source);
        let output = source
            .and_then(|s| setup.rail(&s.rail))
            .ok_or_else(|| missing("its output source has no rail in the setup"))?;
        let terminal = setup
            .terminal(&c.input_terminal)
            .ok_or_else(|| missing("its input terminal is not in the setup"))?;
        Ok(Ask {
            id: id.to_owned(),
            part: bare(&c.component).to_owned(),
            input_net: net_key(geometry, &input.net)?,
            output_net: net_key(geometry, &output.net)?,
            return_net: self.return_net(id, &terminal.reference)?,
            input_v: input.voltage_v.abs(),
            output_v: output.voltage_v.abs(),
            switching_hz: c.switching_hz,
            limit_h: c.max_loop_inductance_h,
        })
    }

    /// The one net the return pins `pins` are on.
    pub fn return_net(&self, id: &str, pins: &[String]) -> Result<String, Failure> {
        let net = |pin: &String| {
            let (_, part, pad) = split_pin_ref(pin)?;
            self.parts.get(part)?.pads.get(pad).cloned()
        };
        let nets: Option<BTreeSet<String>> = pins.iter().map(net).collect();
        let nets = nets.ok_or_else(|| {
            let text = format!("{id}: a return pin of its input terminal is not on the board");
            Failure::new("no-return", text)
        })?;
        let mut each = nets.into_iter();
        match (each.next(), each.next()) {
            (Some(net), None) => Ok(net),
            (None, _) => Err(Failure::new(
                "no-return",
                format!(
                    "{id}: its input terminal has no return pins, so the loop's return net is unknown"
                ),
            )),
            (Some(a), Some(b)) => Err(Failure::new(
                "no-return",
                format!("{id}: its input terminal returns to both {a} and {b}"),
            )),
        }
    }

    /// Switch nodes of `part` between `hot` and the return: nets with an
    /// inductor and no capacitor to the return (outputs it senses have one).
    fn switch_nodes(&self, part: &str, hot: &HotLoop) -> BTreeSet<String> {
        let ret = hot.return_net.as_str();
        let smoothed: Vec<&str> = self
            .parts
            .values()
            .filter(|p| p.class == PartClass::Capacitor && p.pads.values().any(|n| n == ret))
            .flat_map(|p| p.pads.values().map(String::as_str))
            .chain([hot.hot_net.as_str(), ret])
            .collect();
        hotloop::switch_nets(&self.parts, part, &smoothed)
    }

    /// Lowers the copper of the loops' nets and of `more`.
    pub fn lower<'h>(
        &mut self,
        geometry: &Geometry<'_>,
        loops: impl Iterator<Item = &'h HotLoop>,
        more: &[String],
    ) -> Result<(), Failure> {
        let mut nets = BTreeSet::new();
        for hot in loops {
            nets.extend([&hot.hot_net, &hot.switch_net, &hot.return_net].map(Clone::clone));
            if let Cell::Integrated(s) = &hot.cell {
                nets.extend(self.switch_nodes(&s.part, hot));
            }
        }
        if nets.is_empty() {
            return Ok(());
        }
        for net in more {
            nets.insert(net_key(geometry, net)?);
        }
        self.place(lowered(geometry, &nets)?);
        Ok(())
    }

    /// Takes `model` as the loops' copper.
    pub fn place(&mut self, model: BoardModel) {
        self.model = model;
        self.pads.clear();
        for plane in &self.model.planes {
            for contact in &plane.contacts {
                if let ContactKind::Pad(key) = &contact.kind {
                    self.pads.entry(key.clone()).or_default().push(Pad {
                        slice: plane.slice_key.clone(),
                        area: contact.bounds,
                    });
                }
            }
        }
    }

    /// `d` with only the pads of its own phase, when the package holds the
    /// switches of several: each pad belongs to the nearest switch node.
    pub fn own_pads(&self, hot: &HotLoop, d: Device) -> Device {
        let nodes = self.switch_nodes(&d.part, hot);
        let Some(part) = self.parts.get(&d.part).filter(|_| nodes.len() > 1) else {
            return d;
        };
        let to = |pad: &str, node: &str| {
            let of = part.pads_on(node);
            let there = of.iter().map(|n| format!("{}.{n}", d.part));
            let areas: Vec<_> = there.flat_map(|p| self.pad(&p).to_vec()).collect();
            let here = self.pad(pad).iter();
            here.flat_map(|a| areas.iter().map(|b| centres(&a.area, &b.area)))
                .fold(f64::INFINITY, f64::min)
        };
        let own = |pad: &&String| {
            let here = to(pad, &hot.switch_net);
            nodes.iter().all(|n| here <= to(pad, n) * (1.0 + 1e-6))
        };
        let keep = |pads: Vec<String>| {
            let kept: Vec<String> = pads.iter().filter(own).cloned().collect();
            if kept.is_empty() { pads } else { kept }
        };
        Device {
            upper: keep(d.upper),
            lower: keep(d.lower),
            part: d.part,
        }
    }

    pub fn capacitor(&self, part: &str, hot: &HotLoop) -> Device {
        let on = |net: &str| {
            let numbers = self.parts.get(part).map(|p| p.pads_on(net));
            let each = numbers.into_iter().flatten();
            each.map(|n| format!("{part}.{n}")).collect()
        };
        Device {
            part: part.to_owned(),
            upper: on(&hot.hot_net),
            lower: on(&hot.return_net),
        }
    }
}

fn centres(a: &Rect, b: &Rect) -> f64 {
    let x = (a.min_x + a.max_x - b.min_x - b.max_x) / 2.0;
    let y = (a.min_y + a.max_y - b.min_y - b.max_y) / 2.0;
    x.hypot(y)
}

/// The copper of `nets`.
pub fn lowered(geometry: &Geometry<'_>, nets: &BTreeSet<String>) -> Result<BoardModel, Failure> {
    let tolerance_nm = settings::DEFAULT_CHORD_TOLERANCE_UM * 1e3;
    planes::build(geometry, nets, tolerance_nm)
        .map(|built| built.0)
        .map_err(|e| Failure::new("copper-unreadable", e))
}

/// Where a loop stands on the board.
pub struct Frame {
    pub area: Rect,
    /// Box around the switches and the nearest capacitor.
    pub core: Rect,
    boxes: Vec<Rect>,
    pub slices: BTreeSet<String>,
    more: Vec<String>,
}

fn around<'a>(pads: impl IntoIterator<Item = &'a Pad>) -> Option<Rect> {
    let areas = pads.into_iter().map(|p| p.area);
    areas.reduce(|a, b| a.union(&b))
}

impl Frame {
    pub fn new(board: &Board, d: &Devices, request: &Request) -> Self {
        let of = |x: &Device| -> Vec<Pad> {
            let each = x.upper.iter().chain(&x.lower);
            each.flat_map(|p| board.pad(p).to_vec()).collect()
        };
        let mut pads: Vec<Pad> = d.high.iter().chain(&d.low).flat_map(of).collect();
        let nearest = d.capacitors.first().map(of).unwrap_or_default();
        let empty = Rect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
        };
        let core = around(pads.iter().chain(&nearest)).unwrap_or(empty);
        let mut boxes = vec![core];
        for capacitor in &d.capacitors {
            let each = of(capacitor);
            boxes.extend(around(&each));
            pads.extend(each);
        }
        let all = around(&pads).unwrap_or(core);
        let region = request.a.region.as_ref();
        let more = region.and_then(|r| r.nets.clone()).unwrap_or_default();
        Self {
            area: all.grown(request.margin_nm),
            core,
            boxes,
            slices: pads.into_iter().map(|p| p.slice).collect(),
            more: more.iter().map(|n| bare(n).to_owned()).collect(),
        }
    }

    pub fn window<'a>(
        &'a self,
        hot: &'a HotLoop,
        sites: &'a [Site],
        request: &Request,
    ) -> Window<'a> {
        let mut nets = vec![hot.hot_net.as_str(), hot.return_net.as_str()];
        // both switches in one package: its switch node is outside the loop
        if matches!(hot.cell, Cell::Discrete { .. }) {
            nets.push(&hot.switch_net);
        }
        for net in &self.more {
            if !nets.contains(&net.as_str()) {
                nets.push(net);
            }
        }
        Window {
            nets,
            area: self.area,
            core: self.boxes.clone(),
            pad_slices: self.slices.iter().map(String::as_str).collect(),
            sites,
            budget: request.budget,
        }
    }
}

/// The copper's resistances.
pub struct Electrics {
    sheet: BTreeMap<String, f64>,
    plating: Plating,
    pub board_c: f64,
}

impl Electrics {
    pub fn new(
        setup: &SimSetup,
        geometry: &Geometry<'_>,
        model: &BoardModel,
        defaults: &mut Defaults,
    ) -> Result<Self, Failure> {
        let fail = |e: String| Failure::new("materials", e);
        let materials = setup.other.get("materials").cloned();
        let parsed: SetupMaterials = materials
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| Failure::new("setup-unreadable", e))?
            .unwrap_or_default();
        let board_c = material::DEFAULT_REFERENCE_TEMPERATURE_C;
        defaults.note("/temperature/board_c", board_c);
        let mut assumptions = Assumptions::of(&geometry.missing());
        let used: BTreeSet<&str> = model.planes.iter().map(|p| p.slice_key.as_str()).collect();
        let mut sheet = BTreeMap::new();
        for slice in model.conductors.iter().filter(|c| used.contains(&*c.key)) {
            let of = parsed.slices.iter().find(|(k, _)| bare(k) == slice.key);
            let input = SliceInput {
                slice_key: &slice.key,
                stack_thickness_m: slice.thickness_m,
                setup: of.map(|x| x.1),
                board_temperature_c: board_c,
            };
            let conductor =
                material::resolve(&input, &mut assumptions).map_err(|e| fail(e.to_string()))?;
            sheet.insert(slice.key.clone(), conductor.sheet_resistance_ohm_per_sq());
        }
        let copper = material::default_copper(&mut assumptions).map_err(|e| fail(e.to_string()))?;
        let factor = material::temperature_factor(copper.1, board_c, copper.2);
        defaults.note("/vias/plating_um", settings::DEFAULT_PLATING_UM);
        for assumed in assumptions.made() {
            defaults.note(assumed.path(), assumed.value);
        }
        Ok(Self {
            sheet,
            plating: Plating {
                default_thickness_m: settings::DEFAULT_PLATING_UM * 1e-6,
                override_thickness_m: None,
                resistivity_ohm_m: factor / copper.0,
            },
            board_c,
        })
    }

    /// Copper of the given sheet resistances (ohm per square).
    #[cfg(test)]
    pub fn of(sheet: BTreeMap<String, f64>) -> Self {
        Self {
            sheet,
            plating: Plating {
                default_thickness_m: 25e-6,
                override_thickness_m: None,
                resistivity_ohm_m: 1.72e-8,
            },
            board_c: 20.0,
        }
    }

    pub fn copper<'a>(&'a self, model: &'a BoardModel) -> Copper<'a> {
        Copper {
            model,
            sheet: &self.sheet,
            plating: self.plating,
        }
    }
}
