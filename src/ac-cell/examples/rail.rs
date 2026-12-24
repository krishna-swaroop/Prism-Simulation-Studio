//! Runs one rail of a design bundle and writes its port impedance as JSON:
//! `cargo run --release -p ac-cell --example rail -- BUNDLE SETUP.json OUT.json`.
//! The setup is an [`ac_cell::api::Setup`]; `z` is per frequency, row-major,
//! each entry `[re, im]` in ohms. `stages` is each stage's start in seconds.

use ac_cell::api::{self, Observer, Options, Stage};
use serde_json::json;
use std::sync::Mutex;
use std::time::Instant;

/// The worker's allocator, so that timings here hold for it.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// When each stage started.
struct Clock(Instant, Mutex<Vec<(Stage, f64)>>);

impl Observer for Clock {
    fn stage(&self, stage: Stage) {
        if let Ok(mut s) = self.1.lock() {
            s.push((stage, self.0.elapsed().as_secs_f64()));
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [bundle, setup, out] = args.as_slice() else {
        return Err("usage: rail BUNDLE SETUP.json OUT.json".into());
    };
    let setup = serde_json::from_slice(&std::fs::read(setup)?)?;
    let clock = Clock(Instant::now(), Mutex::default());
    let o = api::run(&std::fs::read(bundle)?, &setup, &Options::default(), &clock)?;
    for w in &o.warnings {
        eprintln!("{w}");
    }
    let z: Vec<Vec<[f64; 2]>> =
        o.z.iter()
            .map(|m| m.iter().map(|c| [c.re, c.im]).collect())
            .collect();
    let doc = json!({"ports": o.names, "freqs_hz": o.freqs, "z": z,
        "counts": o.counts, "seconds": o.seconds, "validity_hz": o.validity_hz,
        "stages": clock.1.into_inner().unwrap_or_default()});
    std::fs::write(out, doc.to_string())?;
    Ok(())
}
