+++
type = "adr"
id = "sim-adr-0019"
domain = "sim"
status = "accepted"
title = "DC Drop Is Solved On A Rectilinear Cut-Cell Grid"
created = "2026-10-14"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0018"]
+++

# DC Drop Is Solved On A Rectilinear Cut-Cell Grid

`dc-drop-grid` (crate `src/dc-grid`) finds the voltage, current and loss in
the copper of a board's rails. Values below are choices of this engine unless
a source is named.

## Mesh

- Every plane (one net on one conductor slice) shares one rectilinear
  background grid. The pitch is `sqrt(A / B)`, `A` the planes' summed
  bounding-box area and `B` the cell budget: 200,000 at accuracy level 1,
  2,000,000 above. It is not made finer than `25.4 um * 2^-max(a-1, 0)` at
  level `a`. The level sets resolution; it does not promise an accuracy.
- Copper is cut exactly by the cells. Each separate piece in a cell is a
  fragment with its area, centroid and the stretches of copper on its four
  sides. Pieces under `1e-12 m^2` or narrower than `0.1 um` are dropped and
  counted.
- Two fragments are linked where they share at least `0.1 um` of copper edge.
  The geometry factor of each end is the distance from its centroid to the
  edge line over the length of the shared edge.
- Booleans run on `i_overlay`.

## Contacts

- A pad is one node, on every slice it is on: a soldered pin is an
  equipotential (`terminals.contact: ideal-pad`). `distributed` spreads the
  current evenly over the pad's copper instead.
- A plated hole meets the copper through a 1 um ring outside its drill wall,
  so the land's spreading resistance is part of the mesh. Merging the whole
  land instead stays about 6 % low at any pitch on a case with a closed form.
- A barrel is a resistor `rho L / (2 pi r t + pi t^2)` between neighbouring
  slices, `L` between their mid-planes and `t` the plating. Via classes set
  the plating, its conductivity and the fill. A back-drill removes the
  segments it bores out.

## Refinement

`mesh.adaptive` starts at 1/64 of the budget and splits cells where they
matter. Prism turns it on; it is off by default in the contract.

- Cells form quadtrees, at most one level apart across a side, down to 2 um.
- Across a side with one coarse and two fine cells the coarse one is coupled to
  the weighted mean of the fine voltages. Separate two-point links there leave
  an error that refinement never removes.
- The indicator is in watts: the energy error of the recovered gradient, the
  copper a contact treats as a perfect conductor, and the loss of cut cells by
  the share they do not resolve. It is judged per net against that net's own
  loss, so a small rail beside a large one is still refined.
- Each pass splits the fewest cells that carry half of the indicator. Cells at
  a via wall or pad are split until half the drill or pad wide.
- It stops when no load's drop has moved by more than 3 % of the largest for
  two passes, at the budget, or after 40 passes.

## Circuit

- The nodal matrix is the negative of a symmetric positive definite one and is
  factored by sparse Cholesky. Where rounding makes a pivot non-positive it is
  factored by LU, with a warning. A solution whose current balance is off by
  more than `1e-6` is solved again with weaker corrections across refined sides.
- A source is a voltage behind 1 uohm. With reference pads it floats, and its
  current returns through the return copper; the first one also holds its
  reference at 0 V.
- A converter couples its input rail to its output rail, by power for a
  switching one and by current for a linear one. A fixed point on the input
  currents settles it, on one factorization.
- Remote sense: every source with a `sense_terminal` is held at the rail
  voltage there. The settings of all of them follow from one small system.
- A load's drop is split into its supply side and its return side.
- Copper that no source reaches is left out and reported. A load on it is an
  error. No node is pinned.

## Results

- The gradient is a weighted least-squares fit over a fragment's neighbours;
  current density is its area-weighted RMS over the ring around the fragment.
- A run that changes only values (voltages, currents, efficiencies) reuses the
  stored mesh and solves once. The cache key covers everything else, the
  engine's own source included.
- Everything runs in a fixed order, so results do not depend on the number of
  threads.

## Evidence

- Closed forms: a strip, an L-corner, radial and via spreading, a two-layer
  barrel. Adaptive runs reach about 0.1 % at 20,000 to 30,000 unknowns.
- Hand-worked boards with a converter, a linear regulator, shared returns and
  remote sense (`fixtures/handcalc`).
- On a 10-layer board the adaptive answer reaches 1 % of its settled value at
  about 5,000 unknowns. A uniform grid is still 0.5 % off at 4 million.

## Not modelled

Copper at more than one temperature within DC alone (sim-adr-0013 couples it),
contact and package resistance that the setup does not give, back-drills
without an end layer (full length, with a warning), and filled holes whose via
class gives no fill (with a warning).
