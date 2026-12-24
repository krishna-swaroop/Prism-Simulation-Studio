+++
type = "adr"
id = "sim-adr-0026"
domain = "sim"
status = "accepted"
title = "Board Temperature Is Solved From The Power Tree's Heat On The Board's Own Copper"
created = "2026-12-24"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0010", "sim-adr-0013", "sim-adr-0016", "sim-adr-0018", "sim-adr-0019", "sim-adr-0023"]
+++

# Board Temperature Is Solved From The Power Tree's Heat On The Board's Own Copper

The engine `board-thermal` answers how hot each part and the board get, and
which part's heat is behind it, settled and over time. It solves conduction
in the board with convection and radiation at its faces, on a layered
finite-volume grid.

## Heat

- Heat comes from the tree only (sim-adr-0023): a load's voltage times its
  current, a converter's loss, or the heat the user states for a part. An
  analysis may override a part's heat.
- With a DC analysis named, its copper loss is added and the two are solved
  to and fro: the copper's resistance follows its temperature, and a
  converter's loss follows the solved currents.
- A part whose heat nobody gave is solved with none and is never passed. A
  part stated to give off nothing is no source and is left out, unless a
  limit, a model or a strap names it.
- Without a compact model the heat enters over the part's pads. It does not
  enter the bare laminate between them, which would read as a hot spot no
  part makes.

- A compact model's resistance to the board goes to the soldered pads by
  their area, or to the groups of pads it names.

## What cools the board

- Both faces and the edges lose heat to the air and by radiation. Edges are
  treated as the top face unless given: on a small board they are a tenth of
  the loss.
- A model with a resistance to the case has a case, as large as the part's
  body. Free air sees it by its own size, not the board's, and its sides
  lose heat too. Without a body size the case is the box round the pads and
  has no sides, and a warning says so. Forced air keeps the board's length,
  since the part sits in the board's flow.
- A case has the emissivity of its face unless the part gives its own.

## What holds the board

- A mount ties each cell it presses on to its temperature, sharing its
  resistance out by area. A screw or standoff presses on a ring from the edge
  of the hole to its own width, on both faces unless one is named: on bare
  copper where the hole's own pad is, on the solder mask elsewhere. An
  unplated hole conducts this way too; it has no copper of its own to be held
  by.
- Holes of 1.6 mm and wider are cut out of the board. Narrower ones hold a
  pin or are vias, and count as filled.
- What a mount or a part's case covers does not face the air.
- A heatsink given by its resistance to ambient air is refused in a vacuum:
  there it does nothing unless it is held at a temperature, which an
  attachment says.
- The result gives the heat through each mount and heatsink, and how much of
  the whole leaves by air, radiation and conduction.

## Over time

- An analysis may give phases: stretches of time, each with its own load
  currents, part heat, surroundings and mount temperatures. What a phase
  leaves out is as in the setup. Phases may repeat.
- The start is a board at ambient, the settled board, or, for a cycle, the
  settled board at the cycle's mean heat. From there a short cycle is nearly
  periodic at once; how far one repeat still is from the one before is
  reported, and is a finding above 1 K.
- The settled answer at the setup's own currents is always solved as well.
  Copper loss is solved with DC for each phase that changes a current, and
  follows the copper's temperature within the phase.
- The result gives the peak of the board and of each part and when it comes,
  the time a limit is first passed, and the state at each phase's end.
- A part's own heat capacity is a fact of the part. Without one it is worked
  out from the size of its body at 2.2 MJ/(m³K), and a warning says so. Half is
  on the case and half on the metal the chip is mounted on, which a tab or an
  exposed pad joins to the board. With no size either there is none, which is
  on the safe side.
- A phase under 0.1 s is solved with a warning: what a chip does in that time
  depends on what is inside the part.
- Time steps are TR-BDF2, of second order, with an error bound per step.
  A phase uses few step sizes, because factoring a matrix costs as much as
  tens of solves. The shortest step is about 0.01 s, taken whatever its
  error: the first few hundredths of a second after a jump are not resolved.

## Who heats whom

- For each part the result says how much of its rise each part's heat, the
  copper loss and held surfaces are behind, and how much a watt in each part
  warms it. That is one solve per part on the settled board's coefficients.
- It answers what to cool or move first, and what a small change of heat does
  without another run. It is exact where the cooling is fixed; free air and
  radiation cool better as a board gets hotter, so for much more heat the
  rise is overstated.

## Verdicts

- A junction or case is judged only between bounds that are known. Without a
  thermal model the board under the part is a lower bound: over the limit it
  fails, otherwise the part is unjudged.
- A converter asked for more than its rated output current is a failure, and
  the first thing said: past its rating a real one may limit its current or
  shut down, which nothing here models, so the temperatures may not be ones
  the board reaches. The DC analysis says the same.
- A board past 217 °C, where lead-free solder melts, gets a warning that names
  the hottest part and its heat. It is mostly the sign of a wrong load or
  thermal model.
- Slice materials come from the setup. Typical values stand in for missing
  ones; each is recorded with the result, and a warning names the slices.
- No environment, or one that lets no heat out, is a failure and not a guess.

## The grid

- Each conductor slice is a row; a thick dielectric is split into rows that
  grow away from the copper. One row for the core read the peak rise 16 to
  17 % off.
- Cells refine in the plane where heat enters and where the temperature
  bends. A via stays joined to its pads when the cells are smaller than its
  drill, and two pieces of copper with a gap between them are joined through
  the laminate only.

## How close it is

A brute-force voxel solution of the same board, written apart from the
engine (`src/board-thermal/tests/support/voxel.rs`), with the parts' heat alone
and a fixed coefficient on both faces:

| Case | Engine | Voxels | Difference |
|---|---|---|---|
| Whole two-layer board | 27.0 K | 27.8 ± 0.5 K | −3.0 % |
| Part on vias | 53.4 K | 52.4 K | +1.9 % |
| Part in a copper pour | 35.5 K | 34.3 K | +3.3 % |

`tests/convergence.rs` holds the last two. No factor was fitted.

The same comparison while a board warms up (1 W on a part, held by its
screws), with voxels of 0.2, 0.15 and 0.1 mm:

| Time | Engine | 0.2 mm | 0.15 mm | 0.1 mm | Difference |
|---|---|---|---|---|---|
| 0.1 s | 27.8 K | 31.2 K | 30.3 K | 29.4 K | −5.2 % |
| 1 s | 80.4 K | 87.1 K | 84.0 K | 81.3 K | −1.2 % |
| 10 s | 139.1 K | 148.9 K | 144.2 K | 140.7 K | −1.1 % |
| 60 s | 159.9 K | 170.3 K | 165.2 K | 161.6 K | −1.1 % |

The voxels still fall as they get finer; the engine's own mesh is settled to
1 % at every time.

That checks conduction, not the cooling. For the cooling there are 22 boards
that others built and measured in still air (`fixtures/measured`,
`tests/measured.rs`): five packages on one to four layers and on insulated
metal. Junction to ambient, per watt:

| Boards | Against the bench | Finite elements, same cooling |
|---|---|---|
| HTSSOP-28 with exposed pad, 6 boards | −17 to +17 % | +4 to +8 % |
| TO-252, 4 boards | −11 to +29 % | +5 to +12 % |
| LFPAK33, 56 and 88, 12 boards | +6 to +15 % | 0 to +7 % |
| All, mean of the absolute difference | 12.6 % | 4.0 % |

The finite elements model the package as well. Nothing was fitted. What the
bench boards leave open is their finish, the clearance round their vias and
the inside of their packages, and small boards read hot more often than cold.
A fixed coefficient from a measurement replaces the correlations.

The HTSSOP boards were also measured with less heat and in a fan's air:

| HTSSOP-28 boards | Against the bench | Mean |
|---|---|---|
| Still air, 0.5 to 1.5 W | −16 to +18 % | 11.8 % |
| Moving air, 1 and 2 m/s, 1 W | −10 to +4 % | 4.7 % |

So the board and its copper are right to about 5 %, and most of what is left
in still air is the still air itself: how freely it rises round a board on a
bench.

## Left out

The iterative solver is refused. Filled vias conduct
through their plating only. Parts shade no air and do not radiate to each
other.
