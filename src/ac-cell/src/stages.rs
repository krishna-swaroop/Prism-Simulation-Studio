//! The stages of a run: the board model (rails against their reference,
//! ports at the parts' pads, stitching barrels, the dielectric in every
//! gap), the layers with their stacks and posts, the cells, the ports at the
//! pads, the parts and the circuit.

use crate::api::Setup;
use crate::board::rail::{RailModel, RailNets};
use crate::board::source::Board;
use crate::components::{Fitted, Loads};
use crate::material::Stack;
use crate::solve::{Chains, Circuit, Post};
use std::collections::HashMap;

/// The board model of `setup`'s rails and ports, with the wideband
/// dielectric law applied.
///
/// # Errors
/// The ports, or the board stage.
pub fn model(setup: &Setup, board: &Board<'_>) -> Result<RailModel, String> {
    let nets = RailNets {
        rails: &setup.rails,
        reference: &setup.reference,
    };
    let groups = crate::setup_ports::port_groups(setup)?;
    let min_hole = crate::policy::MIN_HOLE;
    let mut m = crate::board::padports::rail_model(board, &nets, &groups, min_hole)?;
    let formed: Vec<&str> = m.pad_ports.iter().map(|p| p.name.as_str()).collect();
    crate::setup_ports::check_pin_ports(setup, board.pads.as_ref(), &nets, &formed)?;
    let f_ref = prism_geometry::gaps::DEFAULT_DIELECTRIC_REFERENCE_FREQUENCY_HZ;
    crate::board::layers::debye(&mut m.gaps, f_ref)?;
    Ok(m)
}

/// The ports as circuit posts.
pub(crate) struct Ports {
    pub(crate) posts: Vec<Post>,
    /// Per port, its posts in series and their weight.
    pub(crate) chains: Chains,
    /// Per port, its name.
    pub(crate) names: Vec<String>,
}

/// Ports at the pads ([`crate::padport`]): their posts, chains and named
/// nodes replace the model's, their group connections join the
/// structure.
pub(crate) fn pad_ports(
    m: &RailModel,
    (cells, s, layers): (
        &crate::cells::Cells,
        &mut crate::structure::Structure,
        &[crate::copper::Layer],
    ),
    lookup: &crate::solve::StackFn<'_>,
    barrels: &[Post],
    threads: usize,
) -> Result<Ports, String> {
    let shift = usize::from(
        layers
            .first()
            .is_some_and(|l| l.slice == crate::distant::ABOVE),
    );
    let pads = crate::padport::shifted(&m.pad_ports, shift);
    let nets: Vec<&str> = layers.iter().map(|l| l.net.as_str()).collect();
    let slices: Vec<&str> = layers.iter().map(|l| l.slice.as_str()).collect();
    let built = crate::padport::build(
        (cells, s),
        &pads,
        (&nets, &slices),
        lookup,
        barrels,
        threads,
    );
    if !built.shorted.is_empty() {
        return Err(format!(
            "a port between shorted contacts (no cavity between its sides): {}",
            built.shorted.join(", ")
        ));
    }
    if built.names.is_empty() {
        return Err(format!(
            "no port at the pads joins its rail to the reference: {}",
            built.missing.join(", ")
        ));
    }
    s.fixed.extend(built.groups);
    s.tie_steps.extend(built.tie_steps);
    Ok(Ports {
        posts: built.posts,
        chains: built.chains,
        names: built.names,
    })
}

/// The stitching barrels as circuit posts.
fn barrels_of(m: &RailModel, stacks: &HashMap<(usize, usize), Stack>, depth: &[f64]) -> Vec<Post> {
    let at = |a: usize| depth.get(a).copied().unwrap_or(0.0);
    m.stitches
        .iter()
        .map(|s| {
            let sigma = stacks
                .get(&(s.upper, s.lower))
                .map_or(crate::policy::COPPER_SIGMA, |st| st.sigma);
            Post {
                centre: s.centre,
                r: s.r,
                layers: [s.upper, s.lower],
                wall: Some((s.length, sigma)),
                span: [at(s.upper), at(s.lower)],
                planes: Some(s.planes),
            }
        })
        .collect()
}

/// The analysed layers, the stacks between pairs of them and the stitching
/// barrels.
pub(crate) type Layout = (
    Vec<crate::copper::Layer>,
    HashMap<(usize, usize), Stack>,
    Vec<Post>,
);

/// The analysed layers with the distant reference planes, the stacks
/// between them and the posts; the copper's booleans on up to `threads`
/// threads, sized with the distant planes' to `budget` bytes.
pub(crate) fn layout(
    m: &RailModel,
    board: &Board<'_>,
    (threads, budget): (usize, u64),
) -> Result<Layout, String> {
    let mut layers = crate::copper::layers(
        &m.layers,
        &m.conductors,
        &m.pins,
        &m.drills,
        (threads, budget),
    )
    .map_err(|e| e.to_string())?;
    let mut stacks: HashMap<(usize, usize), Stack> = m
        .gaps
        .iter()
        .map(|g| ((g.upper, g.lower), g.stack.clone()))
        .collect();
    let depth = crate::board::distant::depths_in(&board.stack, &m.layers)?;
    let mut barrels = barrels_of(m, &stacks, &depth);
    let ds = crate::board::distant::stacks(board, &m.layers)?;
    crate::distant::add(
        &mut layers,
        &mut stacks,
        &mut barrels,
        &ds,
        (threads, budget),
    )?;
    Ok((layers, stacks, barrels))
}

/// The root grid's window: the board outline's box (nm).
pub(crate) fn root_window(board: &Board<'_>) -> Option<board_model::poly::Rect> {
    crate::board::outline::bounds(&board.geometry).map(|b| board_model::poly::Rect {
        min_x: b[0],
        min_y: b[1],
        max_x: b[2],
        max_y: b[3],
    })
}

/// The cells (with their conductances) and the structure of `layers`.
///
/// # Errors
/// A polygon boolean fails.
pub(crate) fn grid(
    (layers, barrels): (&[crate::copper::Layer], &[Post]),
    window: Option<board_model::poly::Rect>,
    threads: usize,
) -> Result<(crate::cells::Cells, crate::structure::Structure), String> {
    let mut cells = crate::cells::build(layers, threads, window).map_err(|e| e.to_string())?;
    crate::cells::conductances(&mut cells, threads).map_err(|e| e.to_string())?;
    let s = crate::structure::build(
        &cells,
        layers,
        &crate::adapter::barrels_of(layers, barrels),
        threads,
    )
    .map_err(|e| e.to_string())?;
    Ok((cells, s))
}

/// The circuit, its joins' shorts judged at `short_at` (Hz).
///
/// # Errors
/// The circuit.
pub(crate) fn circuit<'a>(
    (cells, s): (&crate::cells::Cells, &crate::structure::Structure),
    (ports, barrels): (&[Post], &[Post]),
    chains: Chains,
    lookup: &'a crate::solve::StackFn<'a>,
    (short_at, stamped): (Option<f64>, &[usize]),
) -> Result<Circuit<'a>, String> {
    Circuit::new(
        cells,
        s,
        (ports, barrels),
        (chains, stamped),
        lookup,
        short_at,
    )
    .map_err(|e| e.to_string())
}

/// The parts of `fitted` as loads on `ports`: pin counts checked against
/// the board (when the bundle carries its pads), parts with no port left
/// out.
///
/// # Errors
/// A part that is not on the board or has the wrong pins.
pub(crate) fn loads_of(
    fitted: Fitted<'_>,
    board: &Board<'_>,
    ports: &[String],
    warn: &mut Vec<String>,
) -> Result<Loads, String> {
    let parts = fitted.listed()?;
    if let Some(pads) = &board.pads {
        crate::components::check_counts(&parts, &|p| pads.pin_count(p))?;
    } else if !fitted.components.is_empty() {
        warn.push("components: pin counts not checked: the bundle has no footprint pads".into());
    }
    let loads = Loads::new(&parts, fitted.sampled()?, ports);
    for p in &loads.dropped {
        warn.push(format!(
            "components: {p} left out: no port on the analysed nets"
        ));
    }
    Ok(loads)
}
