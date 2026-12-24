//! Element geometry and the moments the far-field expansion needs.

use super::KernelError;

/// Coordinate axis; every element carries current along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Axis {
    /// x
    X,
    /// y
    Y,
    /// z (vertical: via barrels)
    Z,
}

impl Axis {
    /// Index of the axis in a coordinate triple.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// The two transverse axes, in cyclic order after this one.
    #[must_use]
    pub const fn transverse(self) -> [usize; 2] {
        match self {
            Self::X => [1, 2],
            Self::Y => [2, 0],
            Self::Z => [0, 1],
        }
    }
}

/// Axis-aligned box with uniform current density along `axis`.
///
/// Transverse extents may be zero: one zero extent is a zero-thickness sheet
/// cell (surface current), two are a filament (line current). The extent
/// along the current must be positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    min: [f64; 3],
    max: [f64; 3],
    axis: Axis,
}

impl Bar {
    /// Box from its corners; `min[k] <= max[k]` and a positive length along `axis`.
    ///
    /// # Errors
    /// [`KernelError::InvalidElement`] for non-finite coordinates, inverted
    /// extents or zero length along the current.
    pub fn new(min: [f64; 3], max: [f64; 3], axis: Axis) -> Result<Self, KernelError> {
        for k in 0..3 {
            if !(min[k].is_finite() && max[k].is_finite()) {
                return Err(KernelError::InvalidElement("non-finite coordinate"));
            }
            if max[k] < min[k] {
                return Err(KernelError::InvalidElement("max below min"));
            }
        }
        if max[axis.index()] <= min[axis.index()] {
            return Err(KernelError::InvalidElement("zero length along the current"));
        }
        Ok(Self { min, max, axis })
    }

    /// Filament (line current) from `start`, `length` along `axis`.
    ///
    /// # Errors
    /// As [`Bar::new`].
    pub fn filament(start: [f64; 3], length: f64, axis: Axis) -> Result<Self, KernelError> {
        let mut max = start;
        max[axis.index()] += length;
        Self::new(start, max, axis)
    }

    /// Lower corner.
    #[must_use]
    pub const fn min(&self) -> [f64; 3] {
        self.min
    }

    /// Upper corner.
    #[must_use]
    pub const fn max(&self) -> [f64; 3] {
        self.max
    }

    /// Current direction.
    #[must_use]
    pub const fn axis(&self) -> Axis {
        self.axis
    }

    /// Extent along coordinate `k`.
    #[must_use]
    pub fn extent(&self, k: usize) -> f64 {
        self.max[k] - self.min[k]
    }

    /// Length along the current.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.extent(self.axis.index())
    }

    /// Centre of the box.
    #[must_use]
    pub fn centre(&self) -> [f64; 3] {
        [0, 1, 2].map(|k| 0.5 * (self.min[k] + self.max[k]))
    }

    /// True when both transverse extents are zero.
    #[must_use]
    pub fn is_filament(&self) -> bool {
        self.axis
            .transverse()
            .iter()
            .all(|&k| self.extent(k) == 0.0)
    }
}

/// Vertical via barrel: an annulus `r_inner <= r <= r_outer` around
/// `centre` (x, y), spanning `z[0]..z[1]`, uniform axial current density.
///
/// `r_inner == r_outer` is a thin-wall tube (current on the cylinder surface,
/// no internal inductance); `r_inner == 0` is a solid round wire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Barrel {
    centre: [f64; 2],
    z: [f64; 2],
    r_inner: f64,
    r_outer: f64,
}

impl Barrel {
    /// Barrel from its axis position, span and radii.
    ///
    /// # Errors
    /// [`KernelError::InvalidElement`] for non-finite values, `z[1] <= z[0]`,
    /// `r_outer <= 0` or `r_inner` outside `0..=r_outer`.
    pub fn new(
        centre: [f64; 2],
        z: [f64; 2],
        r_inner: f64,
        r_outer: f64,
    ) -> Result<Self, KernelError> {
        let all = [centre[0], centre[1], z[0], z[1], r_inner, r_outer];
        if !all.iter().all(|v| v.is_finite()) {
            return Err(KernelError::InvalidElement("non-finite barrel value"));
        }
        if z[1] <= z[0] {
            return Err(KernelError::InvalidElement("zero barrel length"));
        }
        if r_outer <= 0.0 || r_inner < 0.0 || r_inner > r_outer {
            return Err(KernelError::InvalidElement(
                "barrel radii must satisfy 0 <= r_inner <= r_outer, r_outer > 0",
            ));
        }
        Ok(Self {
            centre,
            z,
            r_inner,
            r_outer,
        })
    }

    /// Axis position (x, y).
    #[must_use]
    pub const fn centre(&self) -> [f64; 2] {
        self.centre
    }

    /// Axial span.
    #[must_use]
    pub const fn z(&self) -> [f64; 2] {
        self.z
    }

    /// Inner radius.
    #[must_use]
    pub const fn r_inner(&self) -> f64 {
        self.r_inner
    }

    /// Outer radius.
    #[must_use]
    pub const fn r_outer(&self) -> f64 {
        self.r_outer
    }

    /// Length.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.z[1] - self.z[0]
    }

    pub(crate) fn cylinder(&self) -> Cylinder {
        Cylinder {
            centre: self.centre,
            z: self.z,
            r_inner: self.r_inner,
            r_outer: self.r_outer,
        }
    }
}

/// A partial-inductance element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Element {
    /// Bar, sheet cell or filament.
    Bar(Bar),
    /// Via barrel.
    Barrel(Barrel),
}

impl From<Bar> for Element {
    fn from(bar: Bar) -> Self {
        Self::Bar(bar)
    }
}

impl From<Barrel> for Element {
    fn from(barrel: Barrel) -> Self {
        Self::Barrel(barrel)
    }
}

impl Element {
    /// Current direction (barrels: `Z`).
    #[must_use]
    pub const fn axis(&self) -> Axis {
        match self {
            Self::Bar(b) => b.axis,
            Self::Barrel(_) => Axis::Z,
        }
    }

    /// Total-order key on the raw values, so a pair is always evaluated in the
    /// same order and `L_ij == L_ji` holds bit for bit.
    pub(crate) fn order_key(&self) -> [u64; 8] {
        match self {
            Self::Bar(b) => {
                let [a, c, d] = b.min.map(f64::to_bits);
                let [e, f, g] = b.max.map(f64::to_bits);
                [0, a, c, d, e, f, g, b.axis.index() as u64]
            }
            Self::Barrel(r) => {
                let v = [
                    r.centre[0],
                    r.centre[1],
                    r.z[0],
                    r.z[1],
                    r.r_inner,
                    r.r_outer,
                ]
                .map(f64::to_bits);
                [1, v[0], v[1], v[2], v[3], v[4], v[5], 0]
            }
        }
    }

    /// Second and fourth moments of the uniform current distribution about
    /// its centroid, and the bounding radius.
    pub(crate) fn moments(&self) -> Moments {
        match self {
            Self::Bar(b) => bar_moments(b),
            Self::Barrel(r) => barrel_moments(r),
        }
    }
}

/// Axisymmetric vertical element used by the barrel kernels; a vertical
/// filament is the case `r_inner == r_outer == 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cylinder {
    pub centre: [f64; 2],
    pub z: [f64; 2],
    pub r_inner: f64,
    pub r_outer: f64,
}

impl Cylinder {
    /// The vertical filament `bar` as a cylinder of radius zero.
    pub fn from_filament(bar: &Bar) -> Self {
        Self {
            centre: [bar.min[0], bar.min[1]],
            z: [bar.min[2], bar.max[2]],
            r_inner: 0.0,
            r_outer: 0.0,
        }
    }

    pub fn is_shell(&self) -> bool {
        self.r_inner == self.r_outer
    }
}

/// Number of moment orders kept (`0..MOMENT_ORDERS`).
pub(crate) const MOMENT_ORDERS: usize = 19;

/// Moments of a uniform current distribution about its centroid: enough to
/// form `E[x^a y^b z^c]` for even `a + b + c < MOMENT_ORDERS`. Every odd
/// moment is zero (the distributions are symmetric about the centroid).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moments {
    pub centroid: [f64; 3],
    pub length: f64,
    pub radius: f64,
    shape: Shape,
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Independent axes: `axis[k][n] = E[x_k^n]`.
    Box { axis: [[f64; MOMENT_ORDERS]; 3] },
    /// `radial[j] = E[r^(2j)]`, `axial[n] = E[z^n]`.
    Barrel {
        radial: [f64; MOMENT_ORDERS],
        axial: [f64; MOMENT_ORDERS],
    },
}

/// `E[x^n]` for `x` uniform on `[-e/2, e/2]`: `(e/2)^n / (n + 1)` for even `n`.
fn uniform_moments(e: f64) -> [f64; MOMENT_ORDERS] {
    let mut out = [0.0; MOMENT_ORDERS];
    let half = 0.5 * e;
    for (n, v) in out.iter_mut().enumerate().step_by(2) {
        *v = half.powi(n as i32) / (n as f64 + 1.0);
    }
    out
}

/// `(n - 1)!!` for even `n` (1 for `n = 0`).
fn odd_double_factorial(n: usize) -> f64 {
    (1..n).step_by(2).map(|k| k as f64).product()
}

/// `E[cos^a t sin^b t]` over a uniform angle, `(a-1)!! (b-1)!! / (a+b)!!`,
/// indexed by `a/2`, `b/2`.
fn trig_moments() -> &'static [[f64; MOMENT_ORDERS]; MOMENT_ORDERS] {
    static TABLE: std::sync::OnceLock<[[f64; MOMENT_ORDERS]; MOMENT_ORDERS]> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let (a, b) = (2 * i, 2 * j);
                odd_double_factorial(a) * odd_double_factorial(b)
                    / (1..=i + j).map(|k| 2.0 * k as f64).product::<f64>()
            })
        })
    })
}

impl Moments {
    /// `E[x^a y^b z^c]` about the centroid, for even `a`, `b`, `c`.
    pub fn joint(&self, a: usize, b: usize, c: usize) -> f64 {
        match &self.shape {
            Shape::Box { axis } => axis[0][a] * axis[1][b] * axis[2][c],
            Shape::Barrel { radial, axial } => {
                radial[(a + b) / 2] * trig_moments()[a / 2][b / 2] * axial[c]
            }
        }
    }

    /// Per-axis moments when the axes are independent (boxes).
    pub fn axis_moments(&self) -> Option<&[[f64; MOMENT_ORDERS]; 3]> {
        match &self.shape {
            Shape::Box { axis } => Some(axis),
            Shape::Barrel { .. } => None,
        }
    }
}

fn bar_moments(b: &Bar) -> Moments {
    let e = [0, 1, 2].map(|k| b.extent(k));
    Moments {
        centroid: b.centre(),
        length: b.length(),
        radius: 0.5 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt(),
        shape: Shape::Box {
            axis: e.map(uniform_moments),
        },
    }
}

fn barrel_moments(r: &Barrel) -> Moments {
    // Area-uniform annulus: E[r^(2j)] = ro^(2j) (1 + t + ... + t^j) / (j + 1),
    // t = (ri/ro)^2.
    let (ri, ro, len) = (r.r_inner, r.r_outer, r.length());
    let t = (ri / ro).powi(2);
    let mut radial = [0.0; MOMENT_ORDERS];
    let (mut geo, mut pow) = (0.0, 1.0);
    for (j, v) in radial.iter_mut().enumerate() {
        geo += pow;
        pow *= t;
        *v = ro.powi(2 * j as i32) * geo / (j as f64 + 1.0);
    }
    Moments {
        centroid: [r.centre[0], r.centre[1], 0.5 * (r.z[0] + r.z[1])],
        length: len,
        radius: (ro * ro + 0.25 * len * len).sqrt(),
        shape: Shape::Barrel {
            radial,
            axial: uniform_moments(len),
        },
    }
}
