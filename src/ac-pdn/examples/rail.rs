//! `rail BUNDLE RAIL REFERENCE PARTS H_MM NEAR_MM FREQS_HZ [OUT]`: prints the part
//! matrix; `FREQS_HZ` is a list or `from:to:count` (log), `thick` before the
//! bundle takes every plane as thick.
#![allow(clippy::print_stdout, reason = "a command line tool")]

use std::io::Write;

fn main() -> Result<(), String> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let thick = a.first().is_some_and(|x| x == "thick");
    if thick {
        a.remove(0);
    }
    let [bundle, rail, reference, parts, h, near, freqs, rest @ ..] = a.as_slice() else {
        return Err("BUNDLE RAIL REFERENCE PARTS H_MM NEAR_MM FREQS_HZ [OUT]".into());
    };
    let span: Vec<f64> = freqs.split([':', ',']).map(num).collect::<Result<_, _>>()?;
    let freqs = if freqs.contains(':') {
        ac_pdn::solve::geomspace(span[0], span[1], span[2] as usize)
    } else {
        span
    };
    let bytes = std::fs::read(bundle).map_err(|e| e.to_string())?;
    let parts: Vec<String> = parts.split(',').map(str::to_string).collect();
    // SHEET=edge,margin,reach,steps,away (mm): closed planes and what they lack
    let sheet = std::env::var("SHEET").ok();
    let mut m = if sheet.is_some() {
        ac_pdn::board::plain(&bytes, (rail, reference), &parts)?
    } else {
        ac_pdn::board::model(&bytes, (rail, reference), &parts)?
    };
    if thick {
        m.gaps
            .iter_mut()
            .for_each(|g| g.stack.thickness = [None; 2]);
    }
    adjust(&mut m)?;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let t0 = std::time::Instant::now();
    let s = ac_pdn::rail::Settings {
        h: num(h)? * 1e-3,
        h_near: num(near)? * 1e-3,
        threads: threads.min(6),
    };
    let r = if let Some(v) = sheet {
        let v: Vec<f64> = v.split(',').map(num).collect::<Result<_, _>>()?;
        let sizes = ac_pdn::sheet::plan::Sizes {
            focus: Vec::new(),
            largest: s.h,
            edge: v[0] * 1e-3,
            margin: v[1] * 1e-3,
            steps: v[3] as i64,
            away: v[4],
            across: v.get(5).copied().unwrap_or(3.0),
        };
        let settings = (sizes, v[2] * 1e-3, s.threads);
        // from direct current up
        if std::env::var_os("STEADY").is_some() {
            let area = std::env::var("WINDOW_MM").ok().map(|w| {
                let w: Vec<f64> = w
                    .split(',')
                    .filter_map(|x| num(x).ok())
                    .map(|x| x * 1e-3)
                    .collect();
                [[w[0], w[1]], [w[2], w[3]]]
            });
            let t = std::time::Instant::now();
            let copper = ac_pdn::steady::circuit(&bytes, (rail, reference), &parts, area)?;
            let copper = copper.ok_or("no direct current between the parts")?;
            let top = std::f64::consts::TAU * ac_pdn::rail::meeting(&m)?[1];
            let slow = ac_pdn::slow::Slow::new(&copper, top, threads)?;
            println!(
                "low frequency on {} branches in {:.2} s",
                slow.branches,
                t.elapsed().as_secs_f64()
            );
            if let Ok(at) = std::env::var("SLOW_ONLY") {
                return alone(&slow, &at);
            }
            ac_pdn::rail::run_from_dc(&m, settings, (&slow, &freqs))?
        } else {
            ac_pdn::rail::run_sheet(&m, settings, &freqs)?
        }
    } else {
        ac_pdn::rail::run(&m, s, &freqs)?
    };
    println!(
        "{:?} planes {:?} posts {} unknowns {} elements {} circle {:.4} {:.2} s",
        r.parts,
        m.planes,
        m.posts.len(),
        r.unknowns,
        r.elements,
        r.worst_circle,
        t0.elapsed().as_secs_f64()
    );
    if let Some(gap) = r.gap {
        println!("the halves differ by {:.1} %", 100.0 * gap);
    }
    if r.left_open > 0 {
        println!("left open: {} openings", r.left_open);
    }
    if let Some(out) = rest.first() {
        write(out, &r, &freqs)?;
    }
    Ok(())
}

/// The circuit's own loop between two parts at the frequencies `at`.
fn alone(slow: &ac_pdn::slow::Slow, at: &str) -> Result<(), String> {
    for f in at.split(',') {
        let f: f64 = f.parse().map_err(|_| format!("{f} is not a number"))?;
        let z = slow.at(std::f64::consts::TAU * f)?;
        let loops = z.get(0, 0) + z.get(1, 1) - 2.0 * z.get(0, 1);
        let l = loops.im / std::f64::consts::TAU / f * 1e12;
        println!("only {f:.2e} Hz R {:.3} mOhm L {l:.1} pH", loops.re * 1e3);
    }
    Ok(())
}

/// The answers as bytes: counts, then each frequency and its matrix.
fn write(out: &str, r: &ac_pdn::rail::Outcome, freqs: &[f64]) -> Result<(), String> {
    let mut f = std::fs::File::create(out).map_err(|e| e.to_string())?;
    let n = r.parts.len();
    let mut b: Vec<u8> = Vec::new();
    b.extend((freqs.len() as u32).to_le_bytes());
    b.extend((n as u32).to_le_bytes());
    for (fr, z) in freqs.iter().zip(&r.z) {
        b.extend(fr.to_le_bytes());
        for v in z.as_slice() {
            b.extend(v.re.to_le_bytes());
            b.extend(v.im.to_le_bytes());
        }
    }
    f.write_all(&b).map_err(|e| e.to_string())?;
    Ok(())
}

/// Cuts every plane at the edges of `w` and drops the barrels outside.
fn crop(m: &mut ac_pdn::board::Model, w: [[f64; 2]; 2]) {
    use ac_pdn::kernel::curve::{Curve, bbox_union};
    use ac_pdn::kernel::shape::{Conductor, Role, Shape, Solid};
    let rect = |[lo, hi]: [[f64; 2]; 2]| -> Vec<Curve> {
        let p = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]];
        (0..4)
            .map(|k| Curve::Line {
                a: p[k],
                b: p[(k + 1) % 4],
            })
            .collect()
    };
    let all = m
        .conductors
        .iter()
        .flat_map(|c| c.solids.iter().map(|s| s.shape.bbox))
        .reduce(bbox_union)
        .unwrap_or(w);
    let w = [
        [
            w[0][0].max(all[0][0] - 0.1e-3),
            w[0][1].max(all[0][1] - 0.1e-3),
        ],
        [
            w[1][0].min(all[1][0] + 0.1e-3),
            w[1][1].min(all[1][1] + 0.1e-3),
        ],
    ];
    let out = [all[0].map(|x| x - 0.5e-3), all[1].map(|x| x + 0.5e-3)];
    let frame = Solid {
        shape: Shape::new(vec![rect(out), rect(w)]),
        role: Role::Cutout,
        group: 0,
    };
    for c in &mut m.conductors {
        let mut s = c.solids.clone();
        s.push(frame.clone());
        *c = Conductor::new(s);
    }
    let keep = std::env::var("EDGE_RADII")
        .ok()
        .and_then(|x| x.parse::<f64>().ok())
        .unwrap_or(0.0);
    m.stitches.retain(|s| {
        let p = s.post.centre;
        // as the 3D mesh does: a barrel cut by the edge is left out
        let far = keep * s.post.r;
        (0..2).all(|k| w[0][k] + far < p[k] && p[k] < w[1][k] - far)
    });
}

fn num(s: &str) -> Result<f64, String> {
    s.parse::<f64>().map_err(|e| format!("{s}: {e}"))
}

/// What the environment changes in the model, for reference checks.
fn adjust(m: &mut ac_pdn::board::Model) -> Result<(), String> {
    if let Some(r) = std::env::var("BARREL_MM")
        .ok()
        .and_then(|x| x.parse::<f64>().ok())
    {
        m.posts.iter_mut().for_each(|p| p.r = r * 1e-3);
        m.stitches.iter_mut().for_each(|p| p.post.r = r * 1e-3);
        for s in m.zones.iter_mut().flat_map(|z| &mut z.path.sides) {
            s.feet.iter_mut().for_each(|f| f.r = r * 1e-3);
        }
    }
    // WINDOW_MM=x0,y0,x1,y1 (board coordinates): keep the copper inside
    if let Ok(w) = std::env::var("WINDOW_MM") {
        let w: Vec<f64> = w
            .split(',')
            .map(|x| num(x).map(|v| v * 1e-3))
            .collect::<Result<_, _>>()?;
        crop(m, [[w[0], w[1]], [w[2], w[3]]]);
    }
    // SOLID=1: every plane without its holes, to see what they add
    if std::env::var_os("SOLID").is_some() {
        solid(m);
    }
    // PLANES=1: from the first plane down only
    if std::env::var_os("PLANES").is_some() {
        m.zones.clear();
    }
    for (part, why) in &m.bare {
        println!("{part}: no pad path, {why}");
    }
    if std::env::var_os("SHOW").is_some() {
        show(m);
    }
    Ok(())
}

fn show(m: &ac_pdn::board::Model) {
    for (c, s) in &m.strips {
        let mm = |p: [f64; 2]| p.map(|x| (x * 1e5).round() / 100.0);
        println!(
            "strip of chain {c} on {:?}: {:?} to {:?}, {:.2} mm wide",
            m.planes[s.on],
            mm(s.from),
            mm(s.to),
            s.width * 1e3
        );
    }
    println!("parts {:?}", m.parts);
    for z in &m.zones {
        let feet = z.path.sides.each_ref().map(|s| &s.feet);
        println!(
            "pads h {:?} cavity {:?} feet {feet:?}",
            z.path.height, z.path.cavity
        );
    }
    println!("{:?}\n{:?}", m.posts, m.stitches);
    for (k, c) in m.conductors.iter().enumerate() {
        let discs: Vec<_> = c
            .solids
            .iter()
            .filter(|s| s.group == 5)
            .map(|s| s.shape.bbox)
            .collect();
        println!(
            "{:?} solids {} discs {discs:?}",
            m.planes[k],
            c.solids.len()
        );
    }
    for c in &m.columns {
        println!(
            "column {:?} {:?} discs {}",
            c.planes,
            c.holes,
            c.discs.len()
        );
    }
    for o in &m.openings {
        let mm = o.shape.bbox.map(|p| p.map(|x| (x * 1e5).round() * 1e-2));
        println!(
            "opening: plane {} {mm:?} mm, width {:.2} mm",
            o.plane,
            o.width() * 1e3
        );
    }
    for (k, c) in m.conductors.iter().enumerate() {
        for l in c.solids.iter().flat_map(|s| match s.role {
            ac_pdn::kernel::shape::Role::Add => &s.shape.loops[1.min(s.shape.loops.len())..],
            _ => &s.shape.loops[..],
        }) {
            use ac_pdn::kernel::curve::Curve;
            let p: f64 = l.iter().map(Curve::length).sum();
            let a = l.iter().map(Curve::x_dy).sum::<f64>().abs();
            println!(
                "left open: plane {k} area {:.3} mm2 length {:.3} mm at {:?}",
                a * 1e6,
                p * 1e3,
                l[0].start()
            );
        }
    }
    for g in &m.gaps {
        println!(
            "gap {} {} h {:.1} um er {:.2}",
            g.upper,
            g.lower,
            g.stack.h * 1e6,
            g.stack.er
        );
    }
}

fn solid(m: &mut ac_pdn::board::Model) {
    m.columns.clear();
    m.openings.clear();
    for c in &mut m.conductors {
        let mut s = c.solids.clone();
        s.retain(|x| x.role != ac_pdn::kernel::shape::Role::Cut);
        for x in &mut s {
            let outer = x.shape.loops.iter().max_by(|a, b| {
                let e = |l: &[ac_pdn::kernel::curve::Curve]| {
                    l.iter()
                        .map(ac_pdn::kernel::curve::Curve::length)
                        .sum::<f64>()
                };
                e(a).total_cmp(&e(b))
            });
            if let (ac_pdn::kernel::shape::Role::Add, Some(o)) = (x.role, outer.cloned()) {
                x.shape = ac_pdn::kernel::shape::Shape::new(vec![o]);
            }
        }
        *c = ac_pdn::kernel::shape::Conductor::new(s);
    }
}
