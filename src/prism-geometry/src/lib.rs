//! The engine-side reader of a bundle's analytic materialization
//! (sim-adr-0008, sim-adr-0009).
//!
//! Engines open the materialization pack once, check that its version is one
//! this crate accepts, read its header tolerantly ([`header`]), and then
//! read what they need: the header (stack, nets, components, binding
//! table), the chunk directory, and the operations of single (slice, tile)
//! chunks, decoded on demand.
//!
//! Geometry stays in integer nanometres in KiCad's board frame (X right,
//! Y down) exactly as stored; [`units`] converts it to `f64` SI metres
//! once, on load, as engines need it. Analytic shapes are lowered to
//! polygons or meshes by each engine at its own tolerance; this crate does
//! not lower them.

pub mod gaps;
pub mod header;
mod strip;
pub mod units;

pub use header::{FootprintPad, FootprintPads};
pub use kicad_monkey_contracts::generated::materialization_document as model;

use header::{Projection, project};
use kicad_monkey_materialization_pack::{PackError, PackLimits, PackReader};
use model::{
    BindingEntry, ChunkEntry, Component, MaterialOperation, MaterializationDocumentA0, Net,
    NetClass, Stack,
};
use std::sync::OnceLock;

/// Failure to open or read a materialization.
#[derive(Debug, thiserror::Error)]
pub enum GeometryError {
    /// The bundle has no materialization member.
    #[error("the bundle has no materialization")]
    MissingMaterialization,
    /// The pack's format version is not accepted.
    #[error("unsupported materialization pack format version {0}")]
    UnsupportedPackFormat(u16),
    /// The schema or version in the header is not accepted.
    #[error(
        "unsupported materialization {schema:?} version {version:?}; accepted: {:?}",
        header::ACCEPTED_VERSIONS
    )]
    UnsupportedSchema {
        /// Schema id found.
        schema: String,
        /// Version found.
        version: String,
    },
    /// The pack is malformed or breaks the materialization contract.
    #[error("materialization pack: {0}")]
    Pack(#[source] PackError),
    /// A body slice has no thickness, so Z cannot be derived.
    #[error("slice {0} has no thickness; Z cannot be derived")]
    UnknownThickness(String),
}

/// An opened, version-checked materialization.
pub struct Geometry<'a> {
    reader: PackReader<'a>,
    footprint_pads: &'a [FootprintPads],
}

impl std::fmt::Debug for Geometry<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Geometry")
            .field("chunks", &self.chunks().len())
            .finish_non_exhaustive()
    }
}

/// Reads one pack's header once and opens [`Geometry`] over it, rewritten
/// when needed. Holds owned data only, so a bundle reader can keep it
/// beside the pack bytes it was made for; use it with those bytes only.
#[derive(Debug, Default)]
pub struct PackCache(OnceLock<Projection>);

impl PackCache {
    /// The geometry of `pack`, its header read on first use.
    ///
    /// # Errors
    /// When the pack is malformed or of a version this crate does not read.
    pub fn geometry<'a>(&'a self, pack: &'a [u8]) -> Result<Geometry<'a>, GeometryError> {
        let projection = match self.0.get() {
            Some(projection) => projection,
            None => {
                let projection = project(pack)?;
                self.0.get_or_init(|| projection)
            }
        };
        let bytes = projection.bytes.as_deref().unwrap_or(pack);
        Ok(Geometry {
            reader: PackReader::open(bytes, PackLimits::default()).map_err(GeometryError::Pack)?,
            footprint_pads: &projection.footprint_pads,
        })
    }
}

impl Geometry<'_> {
    /// Every footprint's pads in board file order; empty when the producer
    /// predates them.
    #[must_use]
    pub fn footprint_pads(&self) -> &[FootprintPads] {
        self.footprint_pads
    }

    /// Every datum the materialization does not state, sorted (see
    /// [`gaps`]): the board data no bundle carries, and slice thicknesses
    /// and dielectric constants.
    #[must_use]
    pub fn missing(&self) -> Vec<gaps::MissingDatum> {
        gaps::of_stack(self.stack())
    }

    /// Header document: everything except operations.
    #[must_use]
    pub fn header(&self) -> &MaterializationDocumentA0 {
        self.reader.header()
    }

    /// Ordered material stack.
    #[must_use]
    pub fn stack(&self) -> &Stack {
        &self.header().stack
    }

    /// Net table.
    #[must_use]
    pub fn nets(&self) -> &[Net] {
        &self.header().nets
    }

    /// Net classes.
    #[must_use]
    pub fn net_classes(&self) -> &[NetClass] {
        &self.header().net_classes
    }

    /// Placed components.
    #[must_use]
    pub fn components(&self) -> &[Component] {
        &self.header().components
    }

    /// Binding table, sorted by operation index.
    #[must_use]
    pub fn binding(&self) -> &[BindingEntry] {
        &self.header().binding
    }

    /// Chunk directory, ordered by slice order, tile row, tile column.
    #[must_use]
    pub fn chunks(&self) -> &[ChunkEntry] {
        &self.header().chunks
    }

    /// Total number of operations.
    #[must_use]
    pub fn operation_count(&self) -> u64 {
        self.chunks()
            .iter()
            .map(|c| u64::from(c.operation_count))
            .sum()
    }

    /// Chunks holding at least one operation on `net_key`.
    pub fn chunks_with_net<'s>(
        &'s self,
        net_key: &'s str,
    ) -> impl Iterator<Item = (usize, &'s ChunkEntry)> + 's {
        self.chunks()
            .iter()
            .enumerate()
            .filter(move |(_, c)| c.net_keys.iter().any(|key| key == net_key))
    }

    /// Decode the operations of the chunk at directory `position`.
    pub fn operations_at(&self, position: usize) -> Result<Vec<MaterialOperation>, GeometryError> {
        self.reader.chunk(position).map_err(GeometryError::Pack)
    }

    /// Binding entries of one operation.
    #[must_use]
    pub fn binding_of(&self, operation_index: u32) -> &[BindingEntry] {
        let binding = self.binding();
        let start = binding.partition_point(|entry| entry.operation_index < operation_index);
        let end = binding.partition_point(|entry| entry.operation_index <= operation_index);
        &binding[start..end]
    }

    /// Decode every chunk and validate the complete document.
    pub fn document(&self) -> Result<MaterializationDocumentA0, GeometryError> {
        self.reader.document().map_err(GeometryError::Pack)
    }
}
