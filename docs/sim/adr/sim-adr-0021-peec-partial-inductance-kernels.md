+++
type = "adr"
id = "sim-adr-0021"
domain = "sim"
status = "accepted"
title = "Partial Inductances Are Closed Forms, Ring Means And A Bounded Multipole"
created = "2026-11-10"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0019"]
+++

# Partial Inductances Are Closed Forms, Ring Means And A Bounded Multipole

`src/peec-loop` finds loop inductance from partial inductances. Its `kernel`
module returns the self and mutual partial inductance of the elements the mesh
is made of, with the method used and a relative error for every value.

## Elements

- `Bar`: an axis-aligned box with uniform current along one axis. Without one
  transverse extent it is a sheet cell, without both a filament.
- `Barrel`: a vertical annulus with uniform axial current. Equal radii make a
  thin tube, a zero inner radius a solid wire.

## Methods

| Pair | Method | Error |
|---|---|---|
| perpendicular currents | zero | exact |
| bars, sheets, filaments in any mix | closed-form corner sums of six antiderivatives | rounding estimate `16 eps sum|terms| / |M|` |
| coaxial barrels | exact ring means of `ln d` and `d` (elliptic `E`), graded Gauss panels for the rest | stated `1e-12`; measured at most `6e-14` |
| disjoint barrels | transverse ring-mean (Pizzetti) series, exact along the axis | truncation tail plus rounding estimate |
| far apart: `q = (a1 + a2)/R <= 0.5` and a bound `<= 1e-12` | Cartesian multipole, lowest even order up to 16 that meets the bound | `E[|u|^(P+2)] / (R^(P+2) (1 - q))`, rigorous |
| between the two | both; the value with the smaller bound | that bound |

The box form is Hoer and Love's, the filament form Grover's. The mixed and
tape antiderivatives, the coaxial decomposition, the series for disjoint
barrels and the multipole bound were derived for this engine. Each
antiderivative was checked symbolically at random points to 50 digits.

The corner sums lose digits roughly as `(R/s)^6` with distance, so the
multipole takes over where both are still accurate.

## Touching and overlapping elements

- Boxes may touch, overlap or coincide. Two filaments on one line that
  overlap diverge and are an error, and so is a filament's self term.
- Coaxial barrels may overlap in any way. Barrels that overlap off their axis
  are an error; the engine merges such holes.
- A vertical bar next to a barrel is an error; the mesh has none.

## Evidence

The fixtures in `fixtures/oracles/peec-loop` come from
`tests/pi_oracles/peec_cases.py`, whose adaptive quadrature of Neumann's
integral shares nothing with the kernels.

- The 1 mm cube agrees to `4e-16`, parallel filaments with Grover's formula to
  `1e-12`.
- A plated barrel's self inductance, and the mutual of two stacked end to end,
  agree with the quadrature to `3e-14`.
- All 27 pairs of boxes agree to `3e-11` or better, where the quadrature is the
  limit, and all 11 pairs of barrels to `6e-14`.
- The jump where the methods change is about `1e-12`, and `2e-9` for a 35 um
  track, within both stated bounds.

## Unproven

- The rounding estimate of the corner sums is an estimate, not a bound.
- The coaxial `1e-12` comes from the fixtures, not from analysis.
- The series' tail bound assumes a decay that holds asymptotically.
