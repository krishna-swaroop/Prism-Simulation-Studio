//! Complete analytic materialization of the board, its pack, and the
//! saved-versus-refilled zone-fill comparison.

use crate::error::BundleError;
use kicad_monkey_contracts::generated::materialization_document::{
    BindingSourceKind, MaterialOperation, MaterializationDocumentA0,
};
use kicad_monkey_contracts::generated::materialization_request::MaterializationRequestA0;
use kicad_monkey_contracts::materialization_contract::validate_materialization_document;
use kicad_monkey_core::board_materialization::materialize_project;
use kicad_monkey_materialization_pack::{PackLimits, PackReader, encode_pack};
use std::collections::{BTreeMap, HashSet};

/// Default tile edge: 10 mm, in nanometres.
pub const DEFAULT_TILE_SIZE_NM: i64 = 10_000_000;

/// Every product the materializer knows; a bundle always holds all of them.
const ALL_PRODUCTS: [&str; 7] = [
    "components",
    "copper",
    "dielectric",
    "holes",
    "paste",
    "silkscreen",
    "solder_mask",
];

fn request(products: &[&str], tile_size_nm: i64) -> Result<MaterializationRequestA0, BundleError> {
    let value = serde_json::json!({
        "type": "kicad_monkey.materialization.request",
        "version": "a0",
        "products": products,
        "tile_size_nm": tile_size_nm,
        "max_source_bytes": "4294967296",
        "max_operations": u32::MAX,
        "max_points": u32::MAX,
    });
    Ok(serde_json::from_value(value)?)
}

fn materialize(
    board: &str,
    project: &str,
    products: &[&str],
    tile_size_nm: i64,
) -> Result<MaterializationDocumentA0, BundleError> {
    let request = request(products, tile_size_nm)?;
    let document = materialize_project(board, Some(project), &request)
        .map_err(|error| BundleError::Materialization(error.to_string()))?;
    validate_materialization_document(&document)
        .map_err(|error| BundleError::Materialization(error.to_string()))?;
    Ok(document)
}

/// The complete materialization and its bundle member.
#[derive(Debug)]
pub struct Materialized {
    /// Header document as re-read from the pack: stack, nets, net classes,
    /// diff pairs, components, binding, and chunk directory; no operations.
    pub header: MaterializationDocumentA0,
    /// Canonical packed encoding (`materialization/board.kmpack`).
    pub pack: Vec<u8>,
    /// Number of operations.
    pub operation_count: usize,
}

/// Materialize every product of `board`, encode the pack, and re-open it
/// so the bundle carries exactly what readers will see.
pub fn materialize_complete(
    board: &str,
    project: &str,
    tile_size_nm: i64,
) -> Result<Materialized, BundleError> {
    let document = materialize(board, project, &ALL_PRODUCTS, tile_size_nm)?;
    let operation_count = document.operations.len();
    let pack = encode_pack(&document).map_err(|error| BundleError::Pack(error.to_string()))?;
    drop(document);
    let header = PackReader::open(&pack, PackLimits::default())
        .map_err(|error| BundleError::Pack(error.to_string()))?
        .header()
        .clone();
    Ok(Materialized {
        header,
        pack,
        operation_count,
    })
}

/// How the saved fills compare with a fresh refill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillComparison {
    /// Zone-fill operations materialized from the saved board.
    pub saved_operations: usize,
    /// Zone-fill operations materialized from the refilled board.
    pub refilled_operations: usize,
    /// Operations present in one and not the other (multiset difference).
    pub differing_operations: usize,
}

impl FillComparison {
    /// True when the saved fills equal the refilled ones.
    #[must_use]
    pub fn matches(&self) -> bool {
        self.differing_operations == 0
    }
}

/// Canonical text of each copper zone-fill operation, counted.
fn fill_signatures(
    document: &MaterializationDocumentA0,
) -> Result<BTreeMap<String, usize>, BundleError> {
    let fills: HashSet<u32> = document
        .binding
        .iter()
        .filter(|entry| entry.source_kind == BindingSourceKind::ZoneFill)
        .map(|entry| entry.operation_index)
        .collect();
    let mut signatures = BTreeMap::new();
    for operation in &document.operations {
        if let MaterialOperation::SurfaceOperation(surface) = operation
            && fills.contains(&surface.index)
        {
            let key = serde_json::to_string(&(
                &surface.slice_key,
                &surface.net_key,
                &surface.action,
                &surface.affine,
                &surface.shape,
            ))?;
            *signatures.entry(key).or_insert(0) += 1;
        }
    }
    Ok(signatures)
}

/// Compare the copper zone fills of the saved and refilled boards, after
/// materialization, so file formatting and format upgrades do not count.
pub fn compare_fills(
    saved: &str,
    refilled: &str,
    project: &str,
) -> Result<FillComparison, BundleError> {
    let tile = DEFAULT_TILE_SIZE_NM;
    let saved = fill_signatures(&materialize(saved, project, &["copper"], tile)?)?;
    let refilled = fill_signatures(&materialize(refilled, project, &["copper"], tile)?)?;
    let differing = saved
        .iter()
        .map(|(key, count)| count.abs_diff(refilled.get(key).copied().unwrap_or(0)))
        .chain(
            refilled
                .iter()
                .filter(|(key, _)| !saved.contains_key(*key))
                .map(|(_, count)| *count),
        )
        .sum();
    Ok(FillComparison {
        saved_operations: saved.values().sum(),
        refilled_operations: refilled.values().sum(),
        differing_operations: differing,
    })
}
