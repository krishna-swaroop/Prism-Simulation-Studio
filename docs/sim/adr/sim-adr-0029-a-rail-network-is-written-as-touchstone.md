+++
type = "adr"
id = "sim-adr-0029"
domain = "sim"
status = "accepted"
title = "A Rail's Network Is Written As A Touchstone File"
created = "2027-01-02"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0018", "sim-adr-0024", "sim-adr-0027"]
+++

# A Rail's Network Is Written As A Touchstone File

A `pi-ac` analysis with a `network` member also writes the multi-port network
of its rails, for use in another simulator. Without the member nothing
changes: no file, no extra solve, the same result.

## Which network

- `bare`, the default: the board alone, with a port at every load, regulator,
  probe and two-pin site, populated or not. The receiver fits its own parts.
  It is the extraction droop and decoupling start from (sim-adr-0024), so it
  costs a second solve in a run whose cache does not hold it, and they then
  reuse it. The check itself solves with the parts in the board's matrix and
  has ports only at its loads and probes.
- `fitted`: the board with its modelled parts, seen from the loads and probes.
  It is the check's own matrix and costs nothing. A part without a model is
  open.
- A part that joins two rails is in both networks, as it is in every answer.
- `parts` keeps only the ports of the parts it names. The others are open, as
  they are in the whole matrix. Parts cannot be put on them afterwards.

## The file

- Touchstone version 1, `out/pi-ac/<analysis>.s<N>p`, artifact kind
  `touchstone`. IBIS calls an option line with one reference 1.0, and one with
  a reference per port 1.1. Version 2.0 adds a reference per port and a triangular matrix. One reference
  serves every port here, and readers of 1.x are more common.
- S by default, or Z or Y. The name stays `.s<N>p` and the option line says
  what the file holds. Version 1 normalises Z and Y to the reference, `Z / R`
  and `Y R`, and a comment repeats it. scikit-rf 2.3.0 multiplies Y by R
  again where it should divide, so it reads our Y right only at 1 ohm.
- Real and imaginary parts in hertz. Two ports are ordered 11 21 12 22. From
  three ports on, each row starts a line and wraps after four values.
- The format has no keyword for port names. Comments `! Port[k] = name` carry
  them, a form several tools write and read, and further comments give each
  port's part, rail and role. The result's `summary.network` lists the same
  ports in the same order.
- The points are the sweep's own, rising: the set ones for `bare`, and for
  `fitted` also those the check added at its peaks. There is none at DC. The
  sweep has no DC solve, and the file does not invent one; a receiver that
  needs DC extrapolates it. `dc-drop` has the rails' resistance.

## Reference and digits

Values have 15 significant digits and the default reference is 50 ohm.

A bare rail floats. At 1 kHz its ports share the 0.04 to 14 megohm of the
plane's capacitance, and the milliohms between them stand in the last digits
of Z. S separates the two. A low reference, which suits a rail with its parts
on, makes a bare one worse. Ten extractions of five public boards, 8 to 132
ports, as the largest error over all entries and sampled frequencies:

| Digits | Z from S, 50 ohm | Z from S, 1 ohm | Z from S, 0.1 ohm | Parts put on S, 50 ohm |
|---|---|---|---|---|
| 15 | 4e-10 | 4e-8 | 3e-7 | 2e-10 |
| 12 | 5e-7 | 1e-5 | 2e-4 | 1e-9 |
| 9 | 5e-4 | 3e-2 | 0.3 | 4e-6 |
| 6 | 0.6 | 1 | 1 | 3e-3 |

The last column puts a 1 uF part on every port but two and compares what those
two see with the same sum in 200-bit arithmetic. Put parts on the S-parameters
as read: a receiver that first turns a bare board into Z in single precision
loses the milliohms.

## Passivity and reciprocity

The result states the largest singular value of S over the sweep, where it is,
and the largest `|S_ij - S_ji|`. Nothing is corrected. The bare board is
symmetric by construction. A regulator that senses at another port makes the
fitted board not reciprocal, and a regulator's control loop can make it not
passive.

Files written by the command line for rails of public boards and read with
scikit-rf 2.3.0, at 160 points and 50 ohm. The error is the largest over every
entry and point, of Z from the read S against the stored matrix:

| Ports | Smallest and largest abs(Z), ohm | Error of Z | Largest gain - 1 | Asymmetry |
|---|---|---|---|---|
| 22 | 0.17, 2.1e6 | 1.2e-10 | -1.3e-8 | 2e-11 |
| 31 | 9.8e-3, 6.1e5 | 3.9e-11 | -3.5e-8 | 6e-12 |
| 54 | 9.7e-4, 7.5e4 | 5e-12 | -8.6e-8 | 8e-13 |
| 69 | 8.0e-3, 4.1e5 | 3.6e-11 | -2.4e-8 | 4e-12 |
| 100 | 5.4e-4, 4.4e4 | 6e-12 | -1.4e-7 | 4e-13 |

All are passive, by little: a bare board at 1 kHz hardly loses power. The
asymmetry is the rounding of the conversion. Two fitted boards, with 6 and 28
loads, gave their own curves back within 4e-12, down to a transfer impedance
of 4 microohm, and were passive by 8e-5 and 3e-5. Written as Y at 1 ohm, the
22-port board gives Z back within 7e-6: a floating rail's Y is nearly singular.

On `cmp-rail-link`, the parts put on the S-parameters of the bare file give
the load's impedance of the fitted solve within 2e-5.

## Limits

- A file grows with the square of its ports, about 41 bytes per entry and
  point: 66 MB for 100 ports and 160 points, 1.1 GB for 412. `parts` is the
  way to a smaller one.
- Every port is against the same reference net, at the part's own pads. The
  network says nothing of the voltage between two places of the reference.
- The file is as good as the extraction. Above `validity_limit_hz`, which a
  comment repeats, the plane model does not hold.
- The file is not made causal, and no rational model is fitted to it.
