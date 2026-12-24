+++
type = "adr"
id = "sim-adr-0025"
domain = "sim"
status = "accepted"
title = "A Converter's Hot Loop Is Found From The Tree And The Board, Solved Once, And Asked Often"
created = "2026-12-23"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0018", "sim-adr-0019", "sim-adr-0021", "sim-adr-0023"]
+++

# A Converter's Hot Loop Is Found From The Tree And The Board, Solved Once, And Asked Often

The engine `peec-loop` answers how good a switching converter's layout is.
It takes a converter from the power tree, finds the loop its current jumps
into at every switching edge, and solves the copper of that loop with
partial inductances (sim-adr-0021).

## Finding the loop

- Facts come from the tree only (sim-adr-0023): the converter's part, its
  input and output rails, the return pins of its input terminal and its
  switching frequency. Without return pins the run fails with `no-return`;
  the return net is never assumed to be ground.
- The switch node is a net that an inductor shares with the converter or
  with a transistor whose control pin the converter drives. An inductor
  that leads to the output rail makes a buck, one that leads to the input
  rail a boost. One loop is made per switch node, so each phase has its own.
- Rails are followed through one series part (bead, shunt, jumper).
- What a part is comes from the setup's model kind, else from the letters of
  its reference designator.
- A buck-boost stage, a missing switch or a missing capacitor is a finding
  that names what is missing. The other converters are still answered.

## Solving it

- The mesh is the DC engine's cut-cell mesh (sim-adr-0019) of the loop's
  nets, cropped to the loop's parts and a margin. It is fine around the
  switches and capacitors, on their layer and the next, and coarser outwards
  and further down. The cell size never changes at a pad: a change bends the
  current's path, and moved results by 20 % where the current is densest. The
  cell is the smallest the branch budget allows. When the coarsest allowed cell is still too
  many, the layers furthest from the parts are left out and named.
- The network is solved in a loop basis with a dense factorisation per
  frequency. The switches, capacitors and candidate vias are ports of one
  admittance matrix. A capacitor removed, moved or swapped, or a via added,
  is a change of what stands on the ports. It needs no new field solve and
  is exact on the network.
- With both switches in one package the loop runs from the package's input
  pads to its return pads, and the switch node is outside it. With separate
  transistors the switch-node copper between them is part of the loop.
- Each sheet stands at the face its current runs on: the outermost layers'
  inner face, the other layers' face towards the loop's parts. Its own
  impedance per square is that of a plate carrying current on one face.
  Two facing plates then have the textbook inductance at DC and at high
  frequency. A first version kept the sheets at mid-thickness and took half
  a thickness off as a correction. That nearly cancelled the inductance of
  small cells, and the resistance rose 13 times per decade on a real board
  instead of about 3 times.
- The DC engine's corrections at hanging faces are left out. They are plain
  resistances and would short fine cells at high frequency. The DC
  resistance moves by a fraction of a percent.

## What is reported

- Loop inductances are of the board's copper, with each part standing as
  flat shorts on the surface: one from each of its pads to the nearest pad of
  the other side, all switched together. A strip meets the copper along the
  pad's facing edge. The current crosses the rest of the pad, which counts. An
  earlier version made each pad one node and lost what the pad adds: 23 % of
  the loop on `cmp-u4-a`. What a part's own
  body adds to a flat short is its own inductance and is not included.
  Leaving the strip out would let plane current pass under a part with
  nothing above it to cancel, and understate what a plane brings.
- The current shares include the capacitors' own impedance when every
  capacitor of the loop has a model. Otherwise the copper alone divides the
  current, and the result says so.
- A converter may carry a limit for its loop's inductance
  (`max_loop_inductance_h`). The copper at the highest frequency solved is
  judged against it. There is no default: without a limit the loop is
  `unjudged`, never a pass. Findings compare the board with a changed board that was solved
  too. A prediction is marked an estimate only when the changed board leaves
  something out: a plane that is assumed solid, or a pour that a via would
  cut back.

## How close it is

- Twelve loops on eleven board files (a port part, a shorting part, and the
  planes, vias or strips between them) are compared with FastHenry on the
  same copper. With the default mesh the engine reads 2.8 % low to 10.6 %
  high. The test is `sim-worker`'s `pi_loop::oracle`.
- The error is mostly one-sided: eleven of the twelve read high. It does not
  vanish with a finer mesh.
- Those runs make each pad one node and put the ports between the pads, as
  the filament solver's models do. They check the copper between the parts,
  not how the parts meet it.
- Five loops with their parts on their pads are compared with Palace, a 3D
  finite-element solver, at 60 MHz: four converters of a real eight-layer
  board and `cmp-u4-a`. The copper is solid with a surface impedance and the
  elements are of second order; a finer mesh moved its answer by 0.3 %. With
  default settings the engine reads from 9 % low to 9 % high. `cmp-u4-a` is
  part of the test above.
- Take a loop inductance as good to about 10 %. Results still move by a few
  per cent with the cell size.
- The impedance engine (`ac-cell`) is no reference here. Its own bands on
  these loops reach 24 %, and on real converters it reads from 27 % below to
  almost three times an earlier version of this engine without strips. Use
  this engine for a converter's loop.

## Sources

- A. E. Ruehli, "Inductance calculations in a complex integrated circuit
  environment", IBM J. Res. Dev. 16 (1972): partial inductances.
- M. Kamon, M. J. Tsuk and J. K. White, "FASTHENRY: a multipole-accelerated
  3-D inductance extraction program", IEEE Trans. MTT 42 (1994): the mesh
  (loop) formulation. The solve here is direct; no code was used.
- C. Hoer and C. Love (1965) and F. W. Grover (1946): the element formulas,
  as recorded in sim-adr-0021.
- The surface impedance of a finite plate, `Rs x coth x`, is the standard
  solution of the diffusion equation in a slab; see S. Ramo, J. R. Whinnery
  and T. Van Duzer, "Fields and Waves in Communication Electronics".
- E. Hammerstad and O. Jensen, "Accurate models for microstrip
  computer-aided design" (1980), and the wide-strip formula in Hammerstad
  (1975): the closed form the strip-over-plane test is checked against.

## Limits

- Quasi-static: no displacement current, so no ringing against the switch
  node's capacitance and no resonance of the planes.
- Current crowding at the edges of copper is resolved only down to the cell
  size, so resistance at high frequency is a lower bound.
- Copper of nets outside the loop is left out, including planes that would
  carry eddy currents. A loop over another net's plane is reported larger
  than it is. `region.nets` adds such nets.
- The inside of a package is not modelled: its pads on one net are one node.
- Loops given by port in the setup are refused with `loops-unsupported`.
- The switch node's copper area is reported. Whether it is large enough for
  cooling is not judged.
