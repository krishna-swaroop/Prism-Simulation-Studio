# Third-party notices

Prism Simulation Studio is licensed AGPL-3.0-or-later. What it takes from
elsewhere, and under which licence:

## In this repository

| What | Where | From | Licence |
|---|---|---|---|
| 22 test boards with measured temperatures, and `boards.json` | `fixtures/measured/{an1520,an50019,lm1117}_*` | [KiTherm](https://github.com/samerps/KiTherm), `case_studies/`; changed as `fixtures/measured/README.md` says | GPL-3.0-or-later |
| Six test boards and their warm-up curves | `fixtures/measured/d2pak_*`, `warm_up.json` | K. Górecki, K. Posobkiewicz, Electronics 2023, 12, 4116, <https://www.mdpi.com/2079-9292/12/19/4116>; drawn anew from its figures | CC BY 4.0 |
| Pictures of four open-hardware boards with simulation results drawn on their copper | `docs/showcase/images/` | [artix-dc-scm](https://github.com/antmicro/artix-dc-scm) (Antmicro), [nova-ax16-20l-pcb](https://github.com/seteiro/nova-ax16-20l-pcb) (seteiro), [hackrf-pro](https://github.com/greatscottgadgets/hackrf-pro) and [cynthion-hardware](https://github.com/greatscottgadgets/cynthion-hardware) (Great Scott Gadgets) | Apache-2.0; CERN-OHL-S-2.0; CERN-OHL-P-2.0 |
| Rust standard | `docs/design/rust-standard.html` | wn-dev-std 2026.10.8, Copyright (c) 2026 Wavenumber | MIT |

## Linked into the engines

The crates in `Cargo.lock` keep their own licences: MIT, Apache-2.0, BSD,
Zlib, BSL-1.0, Unlicense and Unicode-3.0, all usable under the AGPL. List
them with

```sh
cargo metadata --format-version 1 | jq -r '.packages[] | [.name, .version, .license] | @tsv'
```

faer's fill-reducing orderings derive from SuiteSparse AMD and COLAMD
(BSD-3-Clause). [rslab](https://github.com/milanofthe/rslab),
the sparse solver of the impedance and thermal engines, is a fork of
[feral](https://github.com/jkitchin/feral), Copyright (c) 2026 John Kitchin
(MIT), and its scaling derives from SPRAL, Copyright (c) 2014-2025 The Science
and Technology Facilities Council (BSD-3-Clause). The board materializer is
[kicad_monkey](https://github.com/krishna-swaroop/kicad_monkey) (MIT).

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
