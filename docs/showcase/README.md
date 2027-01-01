# What the engines do on real boards

![Four public KiCad boards: ground current on three, temperature on one](images/overview.png)

These are public, open-hardware KiCad boards, solved by the engines in this
repository. The pictures are drawn by the 3D viewer of
[KiCAD Prism](https://github.com/krishna-swaroop/KiCAD-Prism).

**The load currents are our assumptions, not the designers' figures.** The
pictures show what the engines can do. They say nothing about whether a board
is good or bad.

Except where noted, results are from `main` on 31 December 2026 (`1cf1efd`),
which is newer than release v0.5.0.

## Current and voltage

| | |
|---|---|
| ![Ground current, Artix DC-SCM](images/artix-dc-scm-ground-current.png) | ![3.3 V rail, Artix DC-SCM](images/artix-dc-scm-3v3-voltage.png) |
| ![Ground current, Nova AX16](images/nova-ax16-ground-current.png) | ![Ground current, Cynthion](images/cynthion-ground-current.png) |

## Current and heat on one board

| | |
|---|---|
| ![Ground current, HackRF Pro](images/hackrf-pro-ground-current.png) | ![Temperature, HackRF Pro](images/hackrf-pro-temperature.png) |

## Impedance

![Impedance of three rails at an FPGA](images/impedance-artix-dc-scm.png)

Impedance has not been compared with a measured board yet. What each step of
the model stands for is in [the modelling notes](../research/ac-cell-modelling.md).
[Data](data/impedance-artix-dc-scm.csv)

## How close is it?

**Temperature, against the bench.** 22 published test boards in still air: the
simulated thermal resistance is 12.6 % off on average, and 29 % in the worst
case. 18 of the 22 are within 15 %. Given the same cooling as a finite element
model, the two differ by 3.9 % on average. [Data](data/thermal-bench.csv)

![Simulated against measured thermal resistance](images/thermal-bench.png)

**Warm-up, against the bench.** Six boards with two transistors, one of them
heated. Settled, the heated part is 17 % and 12 % too hot on boards B1 and B2
and within 3 % on the other four; its neighbour is within 13 % on all six.
[Data](data/thermal-warm-up.csv)

![Simulated and measured warm-up of six boards](images/thermal-warm-up.png)

Both comparisons run as tests:

```sh
cargo test --release -p board-thermal --test measured --test measured_warm_up -- --nocapture
```

**DC drop, against a finer mesh.** v0.5.0 stopped refining too early. On `main`
the median error at a load is 0.6 %, down from 8.0 %. This is the error of the
mesh alone, because both answers come from the same engine. The engine is also
tested against closed forms. [Data](data/dc-mesh-error.csv)

![Mesh error of the DC drop, before and now](images/dc-mesh-error.png)

## How long does it take?

![Solve times of DC drop, impedance and temperature](images/solve-times.png)

Most runs that did not finish were refused with a reason: for example, a load
on copper that no source reaches. Very large rails can still take over 30
minutes. [Data](data/solve-times.csv)

## Boards

| Board | Layers | Revision | Licence |
|---|---|---|---|
| [Artix DC-SCM](https://github.com/antmicro/artix-dc-scm), Antmicro | 8 | `b9856f7` | Apache-2.0 |
| [Nova AX16](https://github.com/seteiro/nova-ax16-20l-pcb), seteiro | 20 | `16dbcc8` | CERN-OHL-S-2.0 |
| [HackRF Pro](https://github.com/greatscottgadgets/hackrf-pro), Great Scott Gadgets | 6 | `d81df76` | CERN-OHL-P-2.0 |
| [Cynthion](https://github.com/greatscottgadgets/cynthion-hardware), Great Scott Gadgets | 6 | `40cbd9d` | CERN-OHL-P-2.0 |

The designers of these boards are not involved in this project. The sources of
the measured boards are in [`fixtures/measured`](../../fixtures/measured/README.md).
