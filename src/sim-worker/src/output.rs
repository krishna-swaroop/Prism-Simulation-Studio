//! Writing result files next to the job.

use prism_bundle::manifest::sha256_hex;
use sha2::{Digest, Sha256};
use sim_contracts::quantity_pack;
use sim_contracts::{
    Axis, GeometryKey, PackGrid, PackItems, PackNet, PackRaster, PackSpans, Quantity, QuantityPack,
    ResultArtifact, ValueRange,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

#[derive(Debug)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
}

impl Failure {
    pub fn new(code: &'static str, message: impl ToString) -> Self {
        Self {
            code,
            message: message.to_string(),
        }
    }
}

pub fn write_bytes(
    root: &Path,
    relative: &str,
    bytes: &[u8],
    media_type: &str,
) -> Result<ResultArtifact, Failure> {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| Failure::new("write-failed", error))?;
    }
    std::fs::write(&path, bytes).map_err(|error| Failure::new("write-failed", error))?;
    Ok(ResultArtifact {
        kind: String::new(),
        path: relative.into(),
        media_type: media_type.into(),
        sha256: sha256_hex(bytes),
        quantity: None,
    })
}

pub fn write_json(
    root: &Path,
    relative: &str,
    value: &impl serde::Serialize,
) -> Result<ResultArtifact, Failure> {
    let bytes =
        serde_json::to_vec_pretty(value).map_err(|error| Failure::new("write-failed", error))?;
    write_bytes(root, relative, &bytes, "application/json")
}

pub fn write_text(
    root: &Path,
    relative: &str,
    text: &str,
    media_type: &str,
    kind: &str,
) -> Result<ResultArtifact, Failure> {
    let mut artifact = write_bytes(root, relative, text.as_bytes(), media_type)?;
    artifact.kind = kind.into();
    Ok(artifact)
}

/// A file on its way to disk, hashed as it is written.
struct Hashed {
    file: std::fs::File,
    hash: Sha256,
}

impl Write for Hashed {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Writes an artifact too large to hold in memory: `fill` writes its bytes.
pub fn write_stream(
    root: &Path,
    relative: &str,
    (media_type, kind): (&str, &str),
    fill: impl FnOnce(&mut dyn Write) -> Result<(), Failure>,
) -> Result<ResultArtifact, Failure> {
    let failed = |error: std::io::Error| Failure::new("write-failed", error);
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(failed)?;
    }
    let file = std::fs::File::create(&path).map_err(failed)?;
    let hash = Sha256::new();
    let mut out = std::io::BufWriter::with_capacity(1 << 20, Hashed { file, hash });
    fill(&mut out)?;
    let hashed = out
        .into_inner()
        .map_err(|error| failed(error.into_error()))?;
    let digest = hashed.hash.finalize();
    Ok(ResultArtifact {
        kind: kind.into(),
        path: relative.into(),
        media_type: media_type.into(),
        sha256: digest.iter().map(|byte| format!("{byte:02x}")).collect(),
        quantity: None,
    })
}

fn range_of(values: impl Iterator<Item = f64>) -> Option<ValueRange> {
    let (min, max) = values
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    (min <= max).then_some(ValueRange { min, max })
}

fn widen(a: Option<ValueRange>, b: Option<&ValueRange>) -> Option<ValueRange> {
    match (a, b) {
        (Some(a), Some(b)) => Some(ValueRange {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        }),
        (a, b) => a.or_else(|| b.cloned()),
    }
}

/// The grid the rasters sit on: origin and pitch, metres.
pub struct GridFrame {
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub dx_m: f64,
    pub dy_m: f64,
}

/// One slice raster to write: `nx * ny` values per axis index, axis
/// index major.
pub struct RasterOut<'a> {
    pub slice_key: &'a str,
    pub ix0: i64,
    pub iy0: i64,
    pub nx: i64,
    pub ny: i64,
    pub values: &'a [f32],
}

/// zlib level of a pack: rasters are mostly NaN outside the net's copper,
/// which the fastest level already folds to a tenth.
const PACK_LEVEL: u8 = 1;

/// One quantity's fields as they are assembled (`prism.sim.quantity-pack`):
/// every block starts at a multiple of 8 bytes of the data, so a viewer
/// views it in place.
pub struct Pack {
    header: QuantityPack,
    data: Vec<u8>,
}

fn int(v: i64) -> Result<i32, Failure> {
    i32::try_from(v).map_err(|_| Failure::new("write-failed", "grid index exceeds int32"))
}

impl Pack {
    pub fn new(geometry: GeometryKey, (name, unit): (&str, &str)) -> Self {
        Self {
            header: QuantityPack {
                schema: "prism.sim.quantity-pack".into(),
                version: quantity_pack::VERSION_A0.into(),
                geometry,
                quantity: Quantity {
                    name: name.into(),
                    unit: unit.into(),
                },
                value_range: None,
                grid: None,
                items: None,
                axis: None,
            },
            data: Vec::new(),
        }
    }

    fn append(&mut self, bytes: impl Iterator<Item = u8>) -> u64 {
        self.data.resize(self.data.len().next_multiple_of(8), 0);
        let offset = self.data.len() as u64;
        self.data.extend(bytes);
        offset
    }

    /// Gives the pack an axis (version a1): every raster and the items then
    /// carry one value per axis value. Set it before adding fields.
    pub fn axis(&mut self, axis: Axis) {
        self.header.version = quantity_pack::version_for(Some(&axis)).into();
        self.header.axis = Some(axis);
    }

    /// Adds `net`'s rasters on the grid `frame` describes; `None` for a
    /// field that does not follow nets.
    ///
    /// # Errors
    /// When a raster's indices exceed int32 or its value count is not
    /// `nx * ny` per axis index.
    pub fn net(
        &mut self,
        frame: &GridFrame,
        net: Option<&str>,
        rasters: &[RasterOut<'_>],
    ) -> Result<(), Failure> {
        let mut out = Vec::new();
        let planes = quantity_pack::planes(&self.header);
        for raster in rasters {
            let cells = usize::try_from(raster.nx * raster.ny).unwrap_or(usize::MAX);
            if cells.checked_mul(planes) != Some(raster.values.len()) {
                return Err(Failure::new(
                    "write-failed",
                    format!("raster on {} has the wrong value count", raster.slice_key),
                ));
            }
            let offset = self.append(raster.values.iter().flat_map(|v| v.to_le_bytes()));
            out.push(PackRaster {
                slice_key: raster.slice_key.into(),
                ix0: int(raster.ix0)?,
                iy0: int(raster.iy0)?,
                nx: int(raster.nx)?,
                ny: int(raster.ny)?,
                offset,
                value_range: range_of(raster.values.iter().map(|&v| f64::from(v))),
            });
        }
        let value_range = out
            .iter()
            .fold(None, |r, raster| widen(r, raster.value_range.as_ref()));
        let grid = self.header.grid.get_or_insert_with(|| PackGrid {
            origin_x_m: frame.origin_x_m,
            origin_y_m: frame.origin_y_m,
            dx_m: frame.dx_m,
            dy_m: frame.dy_m,
            nets: Vec::new(),
        });
        grid.nets.push(PackNet {
            net: net.map(str::to_owned),
            value_range,
            rasters: out,
        });
        Ok(())
    }

    /// Adds one value per operation index; `spans`, when given, names for
    /// each value the slice pair of its via's busiest segment.
    pub fn items(&mut self, values: &BTreeMap<u32, f64>, spans: Option<(&[String], &[[u8; 2]])>) {
        let indices: Vec<u32> = values.keys().copied().collect();
        let plane: Vec<f64> = values.values().copied().collect();
        self.items_planes(&indices, &[plane], spans);
    }

    /// Adds item values on the pack's axis: `planes[k][i]` is the value of
    /// operation `indices[i]` at axis index `k`. Indices strictly increase.
    pub fn items_planes(
        &mut self,
        indices: &[u32],
        planes: &[Vec<f64>],
        spans: Option<(&[String], &[[u8; 2]])>,
    ) {
        let indices_offset = self.append(indices.iter().flat_map(|i| i.to_le_bytes()));
        let values_offset = self.append(
            planes
                .iter()
                .flatten()
                .flat_map(|&v| (v as f32).to_le_bytes()),
        );
        let spans = spans.map(|(slices, pairs)| PackSpans {
            slices: slices.to_vec(),
            offset: self.append(pairs.iter().flatten().copied()),
        });
        self.header.items = Some(PackItems {
            count: indices.len() as u64,
            indices_offset,
            values_offset,
            value_range: range_of(planes.iter().flatten().copied()),
            spans,
        });
    }

    /// The inflated bytes: magic, header length, header, padding, data.
    ///
    /// # Errors
    /// When the header does not serialize.
    pub fn bytes(mut self) -> Result<Vec<u8>, Failure> {
        let mut range = self
            .header
            .items
            .as_ref()
            .and_then(|i| i.value_range.clone());
        for net in self.header.grid.iter().flat_map(|g| &g.nets) {
            range = widen(range, net.value_range.as_ref());
        }
        self.header.value_range = range;
        quantity_pack::encode(&self.header, &self.data)
            .map_err(|error| Failure::new("write-failed", error))
    }

    /// Writes the pack, compressed, as `out/<quantity>.qpack`.
    ///
    /// # Errors
    /// When it cannot be written.
    pub fn write(self, root: &Path) -> Result<ResultArtifact, Failure> {
        self.write_in(root, "out")
    }

    /// Writes the pack, compressed, as `<dir>/<quantity>.qpack`: for a
    /// result with several packs of one quantity.
    ///
    /// # Errors
    /// When it cannot be written.
    pub fn write_in(self, root: &Path, dir: &str) -> Result<ResultArtifact, Failure> {
        let name = self.header.quantity.name.clone();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&self.bytes()?, PACK_LEVEL);
        let path = format!("{dir}/{name}.qpack");
        let mut artifact = write_bytes(root, &path, &packed, "application/zlib")?;
        artifact.kind = "quantity-pack".into();
        artifact.quantity = Some(name);
        Ok(artifact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> GeometryKey {
        GeometryKey {
            bundle_sha256: "a".repeat(64),
            board_id: "main".into(),
            materialization_schema: "kicad_monkey.materialization.a0".into(),
        }
    }

    /// The header and the data of an inflated pack, as a viewer reads them.
    fn read(bytes: &[u8]) -> (QuantityPack, &[u8]) {
        assert_eq!(&bytes[..8], quantity_pack::MAGIC);
        quantity_pack::decode(bytes).expect("pack")
    }

    fn f32s(data: &[u8], offset: u64, count: usize) -> Vec<f32> {
        let at = usize::try_from(offset).expect("offset");
        assert_eq!(at % 8, 0, "block at {at} is not 8-aligned");
        data[at..at + 4 * count]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn a_pack_holds_each_nets_rasters_and_the_operation_values_at_aligned_offsets() {
        let frame = GridFrame {
            origin_x_m: 0.1,
            origin_y_m: 0.2,
            dx_m: 1e-3,
            dy_m: 2e-3,
        };
        let (front, back) = ([1.0, f32::NAN, 3.0], [-2.0, 5.0]);
        let raster = |slice_key, ix0, nx, values| RasterOut {
            slice_key,
            ix0,
            iy0: 4,
            nx,
            ny: 1,
            values,
        };
        let mut pack = Pack::new(key(), ("voltage_v", "V"));
        pack.net(&frame, Some("GND"), &[raster("copper.front", 0, 3, &front)])
            .expect("net");
        pack.net(&frame, Some("+3V3"), &[raster("copper.back", 7, 2, &back)])
            .expect("net");
        let values = BTreeMap::from([(4_u32, 0.5), (9, 7.0)]);
        let slices = ["copper.front".to_owned(), "copper.back".to_owned()];
        pack.items(&values, Some((&slices, &[[0, 1], [1, 0]])));
        let inflated = pack.bytes().expect("bytes");
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&inflated, PACK_LEVEL);
        let bytes = miniz_oxide::inflate::decompress_to_vec_zlib(&compressed).expect("inflate");
        let (header, data) = read(&bytes);

        assert_eq!(header.schema, "prism.sim.quantity-pack");
        assert_eq!(
            header.value_range,
            Some(ValueRange {
                min: -2.0,
                max: 7.0
            })
        );
        let grid = header.grid.expect("grid");
        assert_eq!((grid.dx_m, grid.dy_m), (1e-3, 2e-3));
        let [gnd, rail] = grid.nets.as_slice() else {
            panic!("two nets");
        };
        assert_eq!(
            (gnd.net.as_deref(), rail.net.as_deref()),
            (Some("GND"), Some("+3V3"))
        );
        assert_eq!(
            rail.value_range,
            Some(ValueRange {
                min: -2.0,
                max: 5.0
            })
        );
        let got = f32s(data, gnd.rasters[0].offset, 3);
        assert!(got[0] == 1.0 && got[1].is_nan() && got[2] == 3.0);
        assert_eq!(f32s(data, rail.rasters[0].offset, 2), back);
        assert_eq!(rail.rasters[0].ix0, 7);

        let items = header.items.expect("items");
        assert_eq!(items.count, 2);
        let at = usize::try_from(items.indices_offset).expect("offset");
        assert_eq!(at % 8, 0);
        let indices: Vec<u32> = data[at..at + 8]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(indices, [4, 9]);
        assert_eq!(f32s(data, items.values_offset, 2), [0.5, 7.0]);
        let spans = items.spans.expect("spans");
        let at = usize::try_from(spans.offset).expect("offset");
        assert_eq!(&data[at..at + 4], &[0, 1, 1, 0]);
        assert_eq!(spans.slices, slices);
    }

    #[test]
    fn a_pack_with_an_axis_is_a1_and_holds_one_plane_per_axis_value() {
        let frame = GridFrame {
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            dx_m: 1e-3,
            dy_m: 1e-3,
        };
        let mut pack = Pack::new(key(), ("gap_voltage_v", "V"));
        pack.axis(Axis {
            name: "frequency".into(),
            unit: "Hz".into(),
            values: vec![1e6, 1e8],
        });
        let values = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let raster = RasterOut {
            slice_key: "copper.in1",
            ix0: 0,
            iy0: 0,
            nx: 3,
            ny: 1,
            values: &values,
        };
        pack.net(&frame, None, &[raster]).expect("net");
        pack.items_planes(&[2, 5], &[vec![0.5, 0.25], vec![4.0, 8.0]], None);
        let bytes = pack.bytes().expect("bytes");
        let (header, data) = read(&bytes);
        assert_eq!(header.version, "a1");
        assert_eq!(header.axis.as_ref().map(|a| a.values.len()), Some(2));
        let raster = &header.grid.as_ref().expect("grid").nets[0].rasters[0];
        assert_eq!(f32s(data, raster.offset, 6), values);
        let items = header.items.as_ref().expect("items");
        assert_eq!(f32s(data, items.values_offset, 4), [0.5, 0.25, 4.0, 8.0]);
        assert_eq!(
            header.value_range,
            Some(ValueRange {
                min: 0.25,
                max: 30.0
            })
        );
    }

    #[test]
    fn a_raster_with_the_wrong_value_count_for_the_axis_is_refused() {
        let frame = GridFrame {
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            dx_m: 1e-3,
            dy_m: 1e-3,
        };
        let mut pack = Pack::new(key(), ("gap_voltage_v", "V"));
        pack.axis(Axis {
            name: "frequency".into(),
            unit: "Hz".into(),
            values: vec![1e6, 1e8],
        });
        let raster = RasterOut {
            slice_key: "copper.in1",
            ix0: 0,
            iy0: 0,
            nx: 3,
            ny: 1,
            values: &[1.0, 2.0, 3.0],
        };
        assert!(pack.net(&frame, None, &[raster]).is_err());
    }
}
