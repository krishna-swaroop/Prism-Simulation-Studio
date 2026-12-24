+++
type = "adr"
id = "sim-adr-0024"
domain = "sim"
status = "accepted"
title = "Droop and Decoupling Are Answered From One Impedance Extraction"
created = "2026-12-23"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0018", "sim-adr-0023", "sim-adr-0027"]
+++

# Droop and Decoupling Are Answered From One Impedance Extraction

A `pi-ac` run solves the board's copper once and stores the port matrix. The
impedance check, `pdn-transient` and `decoupling` all start from that matrix
and attach the parts by algebra, so the second and third question cost
seconds.

## Ports

- A port is matched by its part and its rail. One part may sit on several
  rails.
- The regulators are the power tree's sources. A `pi-ac` analysis names one
  only to override the tree. A rail whose regulator has no model is solved
  and the finding says so.
- Not covered: a regulator with two output ports that share their ground
  pads. The extraction refuses it.

- The impedance check adds points to its sweep. A plane's mode is narrower
  than the step of 210 points over six decades: its height was up to 1.9 times
  too low, some modes were missed, and moving the grid changed the answer.
  Local rational fits through the solved points say where the curve is not
  known yet, bends off the line drawn between its points by more than 0.5 dB,
  or peaks. Two to four rounds add 15 to 40 points, and peaks then agree with
  a dense sweep within 1 %.
- Decoupling and droop share a sweep without added points. On five rails of
  three boards its curves read at most 0.9 dB low below 300 MHz, and the droop
  is fitted through the points, so it does not depend on where they fall.

## Droop

- The impedance is fitted with a passive, stable rational model, and the
  model is stepped exactly on its modes.
- A capacitor's loss is the same part of its energy at every frequency, and
  its capacitance falls with frequency as that loss requires. A constant loss
  with a constant capacitance is not causal: no model in time follows it, and
  the fits stayed near 0.5 % or failed.
- The sweep starts at 1 kHz, below the regulators' and bulk capacitors'
  corners, so the settled droop is seen rather than guessed.
- A load switches in jumps, and the jumps reach the board through a fourth
  order Bessel low-pass: a smooth edge that takes as long from 10 to 90 % as a
  straight ramp of the given rise time. A straight ramp has corners. The path's
  inductance turned them into a voltage that appeared and vanished in no time,
  and they rang the package-side resonances of a bare board, at 1.5 GHz on one
  rail, which no chip's current reaches. The low-pass multiplies the impedance,
  so the answers stay exact sums of modes.
- The fit ends at two over the fastest edge of the loads, at least 3 MHz: a
  hundredth of a smooth edge lies above. A waveform given point by point keeps
  its corners and is fitted to five over its fastest edge.
- Parts are attached on the differences between ports. A rail off its parts
  floats at megohms, and the milliohms between its ports were lost in rounding
  below 30 kHz: some fits failed and others grew sharp resonances no board has.
- Every load's step is also played backwards from the settled level. Both ways
  count from the voltage before the step, so one pair of limits holds for the
  whole pulse.
- The worst case is the pattern of the loads' own steps, on their own edges and
  at any times, that does the most harm. It is found in closed form: the load
  is high where the impulse response behind its edge is positive. On a rail
  with a converter the pattern and its mirror image are played again with the
  converter's limits, since a rise is then no longer a dip turned over, and the
  largest of all counts.

## Regulators

- A switching step-down converter with its inductor and switching frequency in
  the power tree is an averaged model: over a period its switches are a voltage
  between 0 and the input, behind the inductor. A current-mode loop sets the
  inductor's current from the output's error, with an integral part and half a
  switching period of lag. It is an impedance, zero at DC, so the impedance
  check, decoupling, field and droop share it. A measured output impedance of
  the part goes before it, a plain R-L model does not.
- A datasheet states no gains. The loop is laid out as its designer would have:
  to cross over at `control_bandwidth_hz`, or a tenth of the switching
  frequency, with the capacitors on the rail, and an integral part from a fifth
  of that. The droop reports where it crosses over on the board and the phase
  margin left.
- The inductor's current changes no faster than the input and output voltage
  allow. Where the loop asks for more, the difference between what it asks for
  and what the inductor gives is marched in steps of a hundredth of a period
  and put into the closed form as one more current. A converter that keeps up
  adds nothing. This replaced a bound on the release from the inductor's charge.
- Checked against a converter that switches, with a peak-current loop, marched
  in nanoseconds: a 5 A release rises 161 mV against 164 mV, the mean over the
  moments in the switching period the load can go at. Those alone spread it
  from 151 to 174 mV. A 5 A step dips 104 against 102 mV.
- Not modelled: ripple, light-load modes, phases switched off, a limit on the
  current, and a converter that cannot sink current.
- A regulator answers the voltage at its `sense_terminal`: the row of its site
  in the loaded matrix is that port's, and nothing else changes. The current
  still enters at its output. On one board sensing at the feedback divider
  rather than at the inductor takes a load's settled drop from 1.6 to 0.7
  milliohm. A loop that senses beyond a resonance can oscillate; that is judged
  by Nyquist's criterion and is an error, not an answer.

## Rails joined by a part

- A shunt, a 0 ohm resistor, a net tie or a fuse with a series model joins two
  rails of one check into one supply. The part is always in the board's
  matrix, so the joined copper has one voltage at low frequency as it has on
  the bench, and its resistance and inductance are in every answer behind it.
- The regulator and the capacitors of either side count for both.
- A rail behind a part without a model is on its own: a regulator it does not
  have is reported, not assumed.
- DC drop takes the same part as a resistor between the rails. The rail behind
  it has no voltage of its own; its drop is counted from the nominal voltage.

## Decoupling

- Targets come from the tree. A load without one is `unjudged`; a check with
  none at all fails with `no-target`.
- Sites are the fitted capacitors and the unpopulated footprints on the
  rail. Regulators and other modelled parts stay as they are.
- Parts come from the tree's library, on the footprints they list and below
  their rated voltage. Without a library the parts already on the board are
  proposed, each on footprints it already uses.
- A proposal is worth showing when it takes off at least 1 % of the
  violation or, with every target met, when it saves a part or cost.
- The search is a heuristic. `no-set-found` means it found none.
- `out-of-reach` is stronger: it scores the board with a short at every site.
  Where that still misses, the connection from the sites to the load is the
  limit, and no choice of parts helps.

## Via groups in the extraction

Vias near a port are grouped before their mutual inductance is added. A
grouping that takes the vias in the order the board file lists them moves a
port's inductance by some percent when the file is only reordered. This engine
uses the value the grouping converges to, which does not depend on the order.
