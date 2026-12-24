//! Synthetic materialization shapes and operations for the unit tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use prism_geometry::model::{
    Affine2D, ArcSegment, BindingEntry, BindingSourceKind, Contour, Disk2d, HoleOperation,
    HolePlating, LineSegment, MaterialAction, MaterialOperation, Nm, NmBounds, NmPoint,
    NonNegativeNm, PathCap, PathJoin, PathSegment, PlanarRegion2d, Shape2d, SurfaceMaterial,
    SurfaceOperation, SweptPath2d,
};

pub fn at(x: i32, y: i32) -> NmPoint {
    NmPoint([Nm(x), Nm(y)])
}

pub fn nn(value: i64) -> NonNegativeNm {
    NonNegativeNm(value)
}

pub fn identity() -> Affine2D {
    placed(0.0, 0, 0)
}

/// A rotation by `degrees` and a translation.
pub fn placed(degrees: f64, tx: i32, ty: i32) -> Affine2D {
    let (s, c) = degrees.to_radians().sin_cos();
    Affine2D {
        m11: c,
        m12: -s,
        m21: s,
        m22: c,
        tx_nm: Nm(tx),
        ty_nm: Nm(ty),
    }
}

pub fn disk(x: i32, y: i32, r: i64) -> Shape2d {
    Shape2d::Disk2d(Disk2d {
        center_nm: at(x, y),
        kind: "disk_2d".into(),
        radius_nm: nn(r),
    })
}

pub fn line(x: i32, y: i32) -> PathSegment {
    PathSegment::LineSegment(LineSegment {
        end_nm: at(x, y),
        kind: "line".into(),
    })
}

pub fn arc(mid: (i32, i32), end: (i32, i32)) -> PathSegment {
    PathSegment::ArcSegment(ArcSegment {
        end_nm: at(end.0, end.1),
        kind: "arc".into(),
        mid_nm: at(mid.0, mid.1),
    })
}

pub fn path(start: (i32, i32), segments: Vec<PathSegment>, width: i64, join: PathJoin) -> Shape2d {
    Shape2d::SweptPath2d(SweptPath2d {
        cap: PathCap::Round,
        join,
        kind: "swept_path_2d".into(),
        segments,
        start_nm: at(start.0, start.1),
        width_nm: nn(width),
    })
}

pub fn contour(start: (i32, i32), segments: Vec<PathSegment>) -> Contour {
    Contour {
        segments,
        start_nm: at(start.0, start.1),
    }
}

/// A closed straight-segment contour through `points`.
pub fn polyline(points: &[(i32, i32)]) -> Contour {
    contour(
        points[0],
        points[1..].iter().map(|&(x, y)| line(x, y)).collect(),
    )
}

pub fn region(outer: Contour, holes: Vec<Contour>) -> Shape2d {
    Shape2d::PlanarRegion2d(PlanarRegion2d {
        holes,
        kind: "planar_region_2d".into(),
        outer,
    })
}

fn bounds() -> NmBounds {
    NmBounds {
        max_x_nm: Nm(0),
        max_y_nm: Nm(0),
        min_x_nm: Nm(0),
        min_y_nm: Nm(0),
    }
}

pub fn surface(index: u32, shape: Shape2d, material: SurfaceMaterial) -> MaterialOperation {
    MaterialOperation::SurfaceOperation(SurfaceOperation {
        action: MaterialAction::Add,
        affine: identity(),
        bounds: bounds(),
        group_key: None,
        index,
        kind: "surface".into(),
        material,
        net_key: Some("main:GND".into()),
        offset_nm: None,
        shape,
        slice_key: "F.Cu".into(),
    })
}

pub fn hole(index: u32, radius: i64) -> MaterialOperation {
    MaterialOperation::HoleOperation(HoleOperation {
        affine: identity(),
        backdrills: Vec::new(),
        bounds: bounds(),
        castellated: None,
        end_slice_key: "B.Cu".into(),
        index,
        kind: "hole".into(),
        net_key: Some("main:GND".into()),
        plating: HolePlating::Plated,
        plating_thickness_nm: None,
        post_machining: Vec::new(),
        protection: None,
        shape: disk(0, 0, radius),
        start_slice_key: "F.Cu".into(),
    })
}

pub fn binding(index: u32, kind: BindingSourceKind) -> BindingEntry {
    BindingEntry {
        die_delay_ps: None,
        die_length_nm: None,
        net_key: Some("main:GND".into()),
        operation_index: index,
        pad_number: None,
        refdes: None,
        source_kind: kind,
        source_uid: format!("uid-{index}"),
        tied_net_keys: Vec::new(),
    }
}
