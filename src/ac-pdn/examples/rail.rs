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
    let num = |s: &str| s.parse::<f64>().map_err(|e| format!("{s}: {e}"));
    let span: Vec<f64> = freqs.split([':', ',']).map(num).collect::<Result<_, _>>()?;
    let freqs = if freqs.contains(':') {
        ac_pdn::solve::geomspace(span[0], span[1], span[2] as usize)
    } else {
        span
    };
    let bytes = std::fs::read(bundle).map_err(|e| e.to_string())?;
    let parts: Vec<String> = parts.split(',').map(str::to_string).collect();
    let mut m = ac_pdn::board::model(&bytes, (rail, reference), &parts)?;
    if thick {
        m.gaps
            .iter_mut()
            .for_each(|g| g.stack.thickness = [None; 2]);
    }
    if let Some(r) = std::env::var("BARREL_MM")
        .ok()
        .and_then(|x| x.parse::<f64>().ok())
    {
        m.posts.iter_mut().for_each(|p| p.r = r * 1e-3);
        m.stitches.iter_mut().for_each(|p| p.post.r = r * 1e-3);
    }
    if std::env::var_os("SHOW").is_some() {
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
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let t0 = std::time::Instant::now();
    let s = ac_pdn::rail::Settings {
        h: num(h)? * 1e-3,
        h_near: num(near)? * 1e-3,
        threads: threads.min(6),
    };
    let r = ac_pdn::rail::run(&m, s, &freqs)?;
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
    if let Some(out) = rest.first() {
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
    }
    Ok(())
}
