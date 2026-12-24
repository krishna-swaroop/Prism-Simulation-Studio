# Boards measured on the bench

## Settled temperatures

22 published test boards with their measured junction-to-ambient resistance in
still air, for `src/board-thermal/tests/measured.rs`.

| Boards | Measured by | Part |
|---|---|---|
| `an1520_*` | TI application report AN-1520 | LM2652 in HTSSOP-28, exposed pad |
| `lm1117_*` | TI LM1117 datasheet, layouts 1, 3, 6 and 9 | TO-252 |
| `an50019_*` | Nexperia application note AN50019 | LFPAK33, 56 and 88 |

The KiCad boards and the numbers in `boards.json` come from
[KiTherm](https://github.com/samerps/KiTherm) (`case_studies/`), licensed
GPL-3.0-or-later; they stay under that licence here. Changed from the
originals: the holes of the copper fills are wound the other way, as KiCad
winds them, the embedded package models are left out, and each board is a
`.prism` bundle built without refilling.

`boards.json` holds, per board:

- the part, its power, its thermal model and the size of its body. The LFPAK
  resistances are datasheet values. Those of the other two follow from the
  construction KiTherm gives for them: 3.9 K/W for the HTSSOP's die attach and
  pad, 1.7 K/W for the TO-252. Neither is fitted to the measurements;
- the laminate's conductivity and the board's emissivity;
- `measured_k_per_w`;
- `also_measured`: the same board with less heat, and in moving air (AN-1520,
  table 2; 200 and 400 feet a minute);
- `given_cooling`: the fixed coefficients of one of KiTherm's runs and what
  its finite elements gave with them.

## Warm-up

`d2pak_b1` to `d2pak_b6` and `warm_up.json`, for
`src/board-thermal/tests/measured_warm_up.rs`: two TO-263 transistors on a
30 x 41 mm board, one given 2 W, both measured through their junctions.

Boards B1 to B6 of K. Górecki, K. Posobkiewicz, *Influence of a PCB Layout
Design on the Efficiency of Heat Dissipation and Mutual Thermal Couplings
between Transistors*, Electronics 2023, 12, 4116
(https://www.mdpi.com/2079-9292/12/19/4116), CC BY 4.0. They were drawn anew
from its figures 2 to 7 and the sizes in its text. The numbers are read off the
curves of its figures 13 and 14, which are drawn as vectors.

The paper gives the copper as "35 um (2 oz)", which contradict each other. The
boards here have 2 oz, 70 um: with that the settled temperatures are 6 % off on
average, with 35 um 10 %. It states no ambient; 25 C is assumed.
