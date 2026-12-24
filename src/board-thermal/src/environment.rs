//! The setup's thermal environment on this board: face boundaries with the
//! plate lengths its shape gives. What holds it at fixed temperatures is in
//! [`crate::mounts`].

use crate::board::ThermalBoard;
use crate::boundary::{Convection, FaceBoundary, Orientation};
use crate::error::ThermalError;
use crate::network::Face;
use crate::steady::Environment;
use board_model::NM_PER_M;
use board_model::poly;
use sim_contracts::{self as contract, ResultWarning, ThermalEnvironment};

/// The board as a plate, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plate {
    width: f64,
    height: f64,
    thickness: f64,
    area: f64,
    perimeter: f64,
}

impl Plate {
    fn of(board: &ThermalBoard) -> Result<Self, ThermalError> {
        let b = poly::region_bounds(&board.outline).ok_or(ThermalError::NoOutline)?;
        let edge = |ring: &Vec<[f64; 2]>| -> f64 {
            let next = ring.iter().cycle().skip(1);
            ring.iter()
                .zip(next)
                .map(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]))
                .sum()
        };
        Ok(Self {
            width: (b.max_x - b.min_x) / NM_PER_M,
            height: (b.max_y - b.min_y) / NM_PER_M,
            thickness: board.rows.iter().map(|r| r.thickness_m).sum(),
            area: board.outline.iter().map(poly::polygon_area).sum::<f64>() / (NM_PER_M * NM_PER_M),
            perimeter: board
                .outline
                .iter()
                .filter_map(|p| p.first())
                .map(edge)
                .sum::<f64>()
                / NM_PER_M,
        })
    }

    /// The board's length along a contract `BoardAxis`.
    fn along(&self, axis: &str) -> f64 {
        if axis.ends_with('x') {
            self.width
        } else {
            self.height
        }
    }
}

fn convection(
    given: &contract::Convection,
    plate: &Plate,
    face: Face,
) -> Result<Convection, ThermalError> {
    Ok(match given {
        contract::Convection::None(_) => Convection::None,
        contract::Convection::Fixed(f) => Convection::Fixed {
            h_w_per_m2_k: f.h_w_per_m2k,
        },
        contract::Convection::Forced(f) => Convection::Forced {
            speed_m_per_s: f.air_speed_m_per_s,
            length_m: plate.along(&f.direction),
        },
        contract::Convection::Natural(n) if n.orientation == "vertical" => {
            let up = n.up.as_deref().ok_or_else(|| {
                ThermalError::Input(
                    "thermal_environment: natural convection on a vertical board needs `up`, the \
                     board axis that points up"
                        .into(),
                )
            })?;
            Convection::Natural {
                orientation: Orientation::Vertical,
                length_m: plate.along(up),
            }
        }
        // A board lying flat: its edges are short vertical plates.
        contract::Convection::Natural(_) => match face {
            Face::Edge => Convection::Natural {
                orientation: Orientation::Vertical,
                length_m: plate.thickness,
            },
            Face::Bottom | Face::CaseBottom => Convection::Natural {
                orientation: Orientation::FacingDown,
                length_m: plate.area / plate.perimeter,
            },
            Face::Top | Face::Case => Convection::Natural {
                orientation: Orientation::FacingUp,
                length_m: plate.area / plate.perimeter,
            },
        },
    })
}

/// The run's environment for `board`, whose outer slices have
/// `emissivity`.
///
/// # Errors
/// A face with no emissivity of its own or its slice's, a vertical board
/// without `up`.
pub fn resolve(
    given: &ThermalEnvironment,
    board: &ThermalBoard,
    emissivity: [Option<f64>; 2],
    warnings: &mut Vec<ResultWarning>,
) -> Result<Environment, ThermalError> {
    let plate = Plate::of(board)?;
    let vacuum = given.medium == "vacuum";
    let mut dropped = false;
    let mut face = |name: &str, b: &contract::FaceBoundary, slice: Option<f64>, which: Face| {
        let mut convection = convection(&b.convection, &plate, which)?;
        if vacuum && convection != Convection::None {
            convection = Convection::None;
            dropped = true;
        }
        let emissivity = b.emissivity.or(slice).ok_or_else(|| {
            ThermalError::Input(format!(
                "thermal_environment.{name} has no emissivity, and neither has the board's outer \
                 slice there (materials.slices); 0 turns radiation off"
            ))
        })?;
        Ok::<_, ThermalError>(FaceBoundary {
            convection,
            emissivity,
        })
    };
    let top = face("top", &given.top, emissivity[0], Face::Top)?;
    let bottom = face("bottom", &given.bottom, emissivity[1], Face::Bottom)?;
    let edges = match &given.edges {
        Some(e) => face("edges", e, None, Face::Edge)?,
        // As the top face, on the edges' own height.
        None => face("edges", &given.top, emissivity[0], Face::Edge)?,
    };
    if dropped {
        warnings.push(ResultWarning {
            code: "no-convection-in-vacuum".into(),
            message: "the medium is vacuum, so the convection given for the faces was left out"
                .into(),
            refs: None,
        });
    }
    Ok(Environment {
        ambient_c: given.ambient_c,
        surroundings_c: given.surroundings_c.unwrap_or(given.ambient_c),
        top,
        bottom,
        edges,
    })
}
