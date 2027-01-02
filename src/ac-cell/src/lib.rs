//! `ac-cell`: the AC power-distribution network as a circuit on cells.
//!
//! The engine behind every `pi-ac` analysis (sim-adr-0027): the multilayer
//! unit-cell plane model (Kim and Swaminathan; Na et al.) on the planar
//! circuit segmentation of plane pairs (Okoshi and Miyoshi; Lei, Techentin
//! and Gilbert): each conductor layer is cut into quadtree cells, refined
//! only where the copper asks for it (`cells`); a cell's own copper shape
//! sets its effective conductance through a local boundary-element solve;
//! overlapping cells of two layers form cavity elements (series inductance
//! and resistance through the cavity, shunt capacitance across it); vias,
//! ports and parts are circuit elements; one sparse direct solve per
//! frequency. Board, stack, ports and parts come from `board` and
//! `material`, read from the design bundle.
//!
//! `docs/research/ac-cell-modelling.md` gives the physics of each modelling
//! step and its measured error, and why the cell size must not change on
//! its own.

mod adapter;
pub mod api;
mod assembly;
mod assumed;
mod bem;
mod board;
mod cavity;
mod cells;
mod circuit;
mod components;
mod contact;
mod copper;
mod distant;
pub mod field;
mod field_run;
mod floating;
mod gpu_sweep;
mod grouptie;
mod material;
mod memory;
mod network;
mod offsets;
mod pack;
mod padport;
mod pathgraph;
mod paths;
mod pipeline;
#[cfg(test)]
mod plane_pair_tests;
mod policy;
mod pool;
mod prep;
mod refine;
mod resolve;
mod series;
mod setup_ports;
mod solve;
mod stages;
mod structure;
mod sweep;
mod system;
mod tidy;
mod vias;
mod woodbury;
