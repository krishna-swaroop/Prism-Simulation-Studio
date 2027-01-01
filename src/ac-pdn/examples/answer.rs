//! `answer BUNDLE RAIL REFERENCE PARTS FREQS_HZ [OUT]`: the impedance between a
//! rail's parts from direct current up. `FREQS_HZ` is a list or
//! `from:to:count` (log); `WINDOW_MM=x0,y0,x1,y1` takes the circuit's copper
//! inside alone, `CIRCUIT=1` asks no fields and `FIELDS=1` no circuit.
#![allow(clippy::print_stdout, reason = "a command line tool")]

use std::io::Write;

fn num(x: &str) -> Result<f64, String> {
    x.trim().parse().map_err(|_| format!("{x} is not a number"))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [bundle, rail, reference, parts, freqs, rest @ ..] = a.as_slice() else {
        return Err("BUNDLE RAIL REFERENCE PARTS FREQS_HZ [OUT]".into());
    };
    let span: Vec<f64> = freqs.split([':', ',']).map(num).collect::<Result<_, _>>()?;
    let freqs = if freqs.contains(':') {
        ac_pdn::solve::geomspace(span[0], span[1], span[2] as usize)
    } else {
        span
    };
    let bytes = std::fs::read(bundle).map_err(|e| e.to_string())?;
    let parts: Vec<String> = parts.split(',').map(str::to_string).collect();
    let area = match std::env::var("WINDOW_MM") {
        Err(_) => None,
        Ok(w) => {
            let w: Vec<f64> = w.split(',').map(num).collect::<Result<_, _>>()?;
            let [x0, y0, x1, y1] = w[..] else {
                return Err("WINDOW_MM=x0,y0,x1,y1".into());
            };
            Some([[x0 * 1e-3, y0 * 1e-3], [x1 * 1e-3, y1 * 1e-3]])
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let settings = (ac_pdn::sheet::plan::Sizes::default(), 4e-3, threads.min(6));
    let t = std::time::Instant::now();
    let nets = (rail.as_str(), reference.as_str());
    let r = if std::env::var_os("CIRCUIT").is_some() {
        let copper = ac_pdn::steady::circuit(&bytes, nets, &parts, area)?;
        let copper = copper.ok_or("no copper joins the parts")?;
        let top = std::f64::consts::TAU * copper.top();
        let slow = ac_pdn::slow::Slow::new(&copper, top, settings.2)?;
        ac_pdn::rail::alone(&copper, &slow, (copper.top(), &freqs))?
    } else if std::env::var_os("FIELDS").is_some() {
        ac_pdn::rail::run_sheet(
            &ac_pdn::board::plain(&bytes, nets, &parts)?,
            settings,
            &freqs,
        )?
    } else {
        ac_pdn::rail::answer(&bytes, (nets, &parts), settings, (area, &freqs))?
    };
    println!("{:?} in {:.1} s", r.parts, t.elapsed().as_secs_f64());
    if let Some(gap) = r.gap {
        println!(
            "the halves differ by {:.1} %, in resistance by {:.1} %",
            100.0 * gap.impedance,
            100.0 * gap.resistance
        );
    }
    r.warnings.iter().for_each(|w| println!("warning: {w}"));
    if let Some(out) = rest.first() {
        write(out, &r, &freqs)?;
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
