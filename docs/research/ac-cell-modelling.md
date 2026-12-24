# The AC cell model: physics, sources and measurements

Measured 2026-12-24. This note explains what each modelling step of the AC cell engine (`src/ac-cell`) stands for physically, and how far it is from an independent answer. Many of the steps and their constants
are empirical: they were first set by comparison with another solver, not derived. Where no derivation was found, the
note says so.

**In short:** keep the recipes and the cell size together. They balance each other at the default 1.5 mm root cell;
finer cells, or one better recipe on its own, make boards worse (section 6).

Independent answers used here:

- the closed-form field of a rectangular plane pair (Neumann Green function) and of an open plane pair;
- our own two-dimensional charge solve for strips, and a three-dimensional magnetostatic solve of one repeated cell of a
  perforated plane pair;
- FastHenry values at 1 MHz already held by the fixture boards (13 loop terms).

The study's options (an exact port adapter, an overlap solve) are not in the engine.

## 1. Plates

A half-cell between two layers has one inductance per square, so its value is set by the conductance `g` (in squares) of
the copper overlap. The engine takes the width as `A_eff / l`, with `A_eff = min(A, g_top l², g_bot l²)`.

Each entry is an upper bound on the overlap's true conductance:

- `A / l²`: a potential that falls linearly along the cell is a valid trial field, and by Dirichlet's principle any trial
  field gives at least the true conductance;
- `g_top` and `g_bot`: the overlap is part of each layer, and removing copper can only lower conductance.

The smallest of three upper bounds is the best of the three. It is close when one layer decides the shape, and too
conducting when the holes of the two layers do not line up.

Total inductance of a perforated pair against the three-dimensional solve (pitch 0.8 to 2 mm, holes 0.55 to 1 mm, edge
terms on), rms error:

| Holes | Gap 0.1 and 0.2 mm | Gap 0.05 and 0.5 mm |
|---|---|---|
| Lined up in both planes | 7.3 % | 19.3 % |
| One plane only | 5.5 % | 16.6 % |
| Offset between planes | 21.7 % | 35.3 % |
| Offset, overlap itself solved | 11.0 % | 30.2 % |

Solving the overlap itself changes nothing for the first two rows. On boards it gains nothing and doubles the run time.

**Width floor.** The width is held to at least 0.1 of the cell's transverse side. We found no derivation. Physically, a
neck of almost no copper still carries flux through the space around it, so a floor above zero is reasonable, but it
should follow the dielectric height, not the cell. It acts as a stabiliser. It is wrong for lone narrow tracks: a
0.05 mm track in 1.5 mm cells reads 28 to 31 % low in inductance and 65 % low in resistance. From 0.15 mm it has no
real effect.

## 2. Port and via adapter

A barrel of radius `r1` in a cell of side `a` is smaller than the grid. The network's node behaves like a disc of some
equivalent radius `r0`, and `ln(r0/r1)/2π` squares must be added. The engine writes this as
`ln(r2/r1)/2π − s`, with `r2 = a/2`, so `s = ln((a/2)/r0)/2π`.

| Reading | `r0 / a` | `s` |
|---|---|---|
| Four half-square arms in parallel (in use) | 0.2280 | 0.1250 |
| `e^(−π/2)`, the usual approximate well formula | 0.2079 | 0.1397 |
| Infinite square lattice, `e^(−γ)/√8` | 0.1985 | 0.1470 |

The lattice value was checked by summing the lattice's own resistance (0.198506). This is the same problem as the well in
a reservoir grid block. [An open paper on well models](https://arxiv.org/pdf/1812.03055) gives Peaceman's equivalent
radius for square blocks as 0.2 h. Peaceman's 1978 paper itself was not opened.

Error of the loop between two ports on a solid pair, in squares, against the closed form:

| Adapter | Error |
|---|---|
| In use, drill small for the cell | +0.04 to +0.05 |
| In use, drill large for the cell (term dropped below 0.01) | +0.09 to +0.83 |
| Lattice value, negative terms kept | within ±0.01 |
| No adapter, 1.5 mm cells, small drills | −0.06 to −0.36 |

Tested for cells of 0.19 to 1.5 mm and radii of 0.1 to 0.5 mm. Placing the via at the cell's centre adds a scatter of
0.01 to 0.07 to every row. On the boards the lattice adapter moves the FastHenry error from 11.6 to 9.2 %
rms, and nine tenths of one port's points by up to 6.4 dB. When the term is dropped, the port shrinks with the cell, and the inductance grows by
`ln 2 / 2π = 0.11` squares per port each time the cell is halved. The answer then has no limit.

## 3. Plane edges and distant planes

**Edge capacitance** `(ε/π) ln(eπd/H)`: at `d = H` this is the edge field of a wide strip over ground, the Kirchhoff and
Love form (recalled, not opened). **Edge inductance** is the same edge field in air, half the excess of a strip as wide
as the gap: 1.02 gaps of extra width per edge for thin copper, 1.25 for copper 0.35 of the gap thick.

Published precedent: [K. Bharath's dissertation](https://epsilon.ece.gatech.edu/Members/Graduated_students/Dissertations/krishna_b.pdf)
adds edge inductance and capacitance elements, taken from a two-dimensional solve, to a multilayer finite-difference
plane model. The formula is not the same.

Error per length against our charge solve, strip width 1 to 10 mm, gap 0.1 to 0.5 mm:

| Case | L with edge | L without | C with edge | C without |
|---|---|---|---|---|
| Strip over wide ground | 0 to +7 % | +3 to +116 % | −3 to +2 % | −2 to −39 % |
| Two equal strips | −1 to −19 % | +1 to +68 % | 0 to +24 % | −1 to −26 % |

The term is too strong when both edges line up and the strip is not wide compared with the gap.

**Distant planes** (1.8 mm above and below, loss tangent 0.1) give copper with no plane beside it a return path. They
stand in for open space, where no plane exists. For two coplanar strips the best single distance is flat from 1.2 to
1.8 mm (rms error 44 to 45 % over eight shapes, single cases −52 to +84 %). No single distance can be right: the
effective one grows with strip width and gap. The planes are also added over a strip that already has a ground, which
makes it 2 to 33 % low (gaps up to 0.5 mm). Cutting them out there leaves slits and is no better for narrow strips.
The loss tangent only damps: 0 against 0.1 moves nine tenths of the frequency points by at most 0.65 dB on
the worst fixture port, and a single point by up to 2.8 dB.

## 4. Vias

Coupled barrels share flux, so close vias in parallel do not halve their inductance. A solid plane carries the return
current on both faces, so the fields in the cavities above and below do not meet: coupling can be cut there.

Between solid planes the cavity's own field already holds the whole `(μ h/2π) ln` inductance of the via. A partial
inductance added for the rod counts part of it twice. Clusters of 1 to 16 vias against the exact cavity, rms error:

| Gap | In use | No coupling | All coupled | No rod | No rod, lattice adapter |
|---|---|---|---|---|---|
| 0.1 mm | 12.7 % | 12.6 % | 12.9 % | 11.7 % | 10.5 % |
| 0.2 mm | 14.7 % | 14.5 % | 15.3 % | 12.3 % | 10.4 % |
| 0.5 mm | 18.0 % | 16.7 % | 18.7 % | 12.3 % | 10.8 % |
| 1.5 mm | 25.4 % | 21.3 % | 27.1 % | 11.9 % | 10.2 % |

On boards the rod also stands in for the loops through pads and antipads, which the cavity does not hold.

## 5. Ports

The voltage along two paths between the same terminals differs by `jω` times the flux between them. A port should
therefore follow its closest return, which a shortest path weighted by dielectric height finds. The weights (0.9 for
missing cover, 0.1 for a via step, 1e-4 to order ties) are choices, not derived values.

A pad that covers several cells feeds them in equal shares. Against the exact disc, equal shares read +0.06 to +0.21
squares and one cell reads +0.06 to +0.64. With the lattice adapter these become 0 to +0.055 and ±0.02.

## 6. Has the answer converged?

No. Mean error against FastHenry for three plane-pair boards, averaged over 16 grid positions (1.5 and 0.75 mm), 4
positions (0.375 and 0.19 mm) or one (0.09 mm):

| Root cell | In use | Lattice adapter | Lattice adapter, no rod |
|---|---|---|---|
| 1.5 mm (default) | −2 % | −8 % | −21 % |
| 0.75 mm | +16 % | +10 % | −3 % |
| 0.375 mm | +42 % | +33 % | +20 % |
| 0.19 mm | +67 % | +26 % | +14 % |
| 0.09 mm | +93 % | +33 % | +20 % |

- The model in use keeps rising. With the lattice adapter it levels off, but above FastHenry. The rest of the gap is not
  explained.
- The good result at 1.5 mm is a balance: coarse cells read low, the adapter and the rod read high.
- Where the grid falls matters. Moving it under the ten-layer board `cmp-u4-b` changes the error from −26 % to +120 %. A
  solid pair with the same two ports scatters by only 6 %.
- Layer syncing and coarsening are not the cause: without coarsening, the error at 0.375 mm changes by about 1 point or less.

Differences between modelling choices smaller than this scatter cannot be judged from one run of a board.

## Does turning a board change the answer?

It should not, and off resonance it hardly does: the grid falls elsewhere on the copper, which costs the scatter
described above. Edge lengths follow the true arcs for this reason; lengths taken on a grid would favour one
orientation. Two answers that differ by less than about half a decibel for nine tenths of the points say nothing about
which is better.

## Not settled

- the width floor's physical value, and necks narrower than the gap;
- why ten-layer via clusters stay 30 to 53 % above FastHenry at 0.19 mm even with the lattice adapter and no rod;
- the path weights, which these boards cannot decide.
