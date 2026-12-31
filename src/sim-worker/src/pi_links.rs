//! Links: the parts that join two rails of a check, a current-sense shunt,
//! a fuse, a 0 Ω resistor. The rails they join are one supply: what holds,
//! feeds or loads one of them does it to all. A link is always fitted, so its
//! impedance stands in the board's own matrix and never among the parts an
//! analysis attaches, moves or takes away.

use crate::output::Failure;
use crate::pi_engine::{build_part, net};
use crate::staging::Staged;
use ac_cell::api::TablePart;
use pdn::parts::{Conditions, Part};
use std::collections::BTreeMap;

/// A part between two rails, by net.
#[derive(Debug)]
struct Link {
    part: String,
    rails: [String; 2],
    model: Part,
}

/// The links between a check's rails: modelled ones (stamped in the board
/// matrix) and unmodelled ones (missing an AC pass-through model, so their
/// rails stay separate supplies and the missing part can be named).
#[derive(Debug, Default)]
pub(crate) struct Links {
    modelled: Vec<Link>,
    unmodelled: Vec<(String, [String; 2])>,
}

/// The two of `rails` a part with pads on `nets` joins: it reaches those and
/// not the reference.
fn between(nets: &[String], rails: &[String], reference: &str) -> Option<[String; 2]> {
    if nets.iter().any(|n| n == reference) {
        return None;
    }
    let mut on = rails.iter().filter(|r| nets.contains(r));
    let found = [on.next()?.clone(), on.next()?.clone()];
    on.next().is_none().then_some(found)
}

impl Links {
    /// The links among the setup's modelled parts, `parts` being each part's
    /// nets.
    ///
    /// # Errors
    /// A model that cannot be read.
    pub fn of(
        staged: &Staged,
        rails: &[String],
        reference: &str,
        parts: &BTreeMap<String, Vec<String>>,
    ) -> Result<Self, Failure> {
        let components = staged
            .setup
            .components()
            .map_err(|e| Failure::new("setup-unreadable", e))?;
        let mut modelled = Vec::new();
        let mut unmodelled = Vec::new();
        for (part, nets) in parts {
            let Some(across) = between(nets, rails, reference) else {
                continue;
            };
            let snap = components
                .iter()
                .find(|(id, _)| net(id) == part.as_str())
                .and_then(|(_, c)| c.model.as_ref())
                .filter(|m| m.passes());
            let Some(snap) = snap else {
                unmodelled.push((part.clone(), across));
                continue;
            };
            let model = build_part(staged, snap)
                .map_err(|e| Failure::new("model-invalid", format!("{part}: {e}")))?;
            match model {
                Some(model) => modelled.push(Link {
                    part: part.clone(),
                    rails: across,
                    model,
                }),
                None => unmodelled.push((part.clone(), across)),
            }
        }
        Ok(Self {
            modelled,
            unmodelled,
        })
    }

    pub fn has(&self, part: &str) -> bool {
        self.modelled.iter().any(|l| l.part == part)
    }

    pub fn parts(&self) -> impl Iterator<Item = &str> {
        self.modelled.iter().map(|l| l.part.as_str())
    }

    /// Unmodelled linking parts bridging a rail in `supply` to another rail.
    pub fn unmodelled_for<'a>(&'a self, supply: &'a [&'a str]) -> Vec<&'a str> {
        let mut out = Vec::new();
        for (part, [a, b]) in &self.unmodelled {
            let in_a = supply.contains(&a.as_str());
            let in_b = supply.contains(&b.as_str());
            if in_a != in_b && !out.contains(&part.as_str()) {
                out.push(part.as_str());
            }
        }
        out
    }

    /// `rail` and every rail joined to it.
    pub fn supply<'a>(&'a self, rail: &'a str) -> Vec<&'a str> {
        let mut out = vec![rail];
        let mut next = 0;
        while let Some(&here) = out.get(next) {
            for l in &self.modelled {
                let [a, b] = [&l.rails[0], &l.rails[1]].map(String::as_str);
                let other = if a == here { b } else { a };
                if (a == here || b == here) && !out.contains(&other) {
                    out.push(other);
                }
            }
            next += 1;
        }
        out
    }

    /// Whether two rails are one supply.
    pub fn joined(&self, a: &str, b: &str) -> bool {
        self.supply(a).contains(&b)
    }

    /// Each link's impedance at angular frequency `w`, by part.
    pub fn impedance(&self, w: f64) -> impl Iterator<Item = (&str, pdn::parts::Complex64)> {
        // no voltage stands across a link, and none of these kinds derates
        let c = Conditions {
            bias_v: 0.0,
            temp_c: 25.0,
            derate: false,
        };
        let of = move |l: &Link| l.model.impedance(w, &c);
        self.modelled.iter().map(move |l| (l.part.as_str(), of(l)))
    }

    /// The links as parts in the engine's matrix over `freqs`.
    pub fn tables(&self, freqs: &[f64]) -> Vec<TablePart> {
        let mut out: Vec<TablePart> = self
            .modelled
            .iter()
            .map(|l| TablePart {
                part: l.part.clone(),
                rail: None,
                f: freqs.to_vec(),
                z: Vec::with_capacity(freqs.len()),
            })
            .collect();
        for f in freqs {
            let each = self.impedance(std::f64::consts::TAU * f);
            for (table, (_, z)) in out.iter_mut().zip(each) {
                table.z.push([z.re, z.im]);
            }
        }
        out
    }

    #[cfg(test)]
    pub fn joining(links: &[(&str, [&str; 2])]) -> Self {
        let ac =
            serde_json::json!({"kind": "series", "resistance_ohm": 0.01, "inductance_h": 1e-9});
        let ac = serde_json::from_value(ac).unwrap();
        let of = |(part, rails): &(&str, [&str; 2])| Link {
            part: (*part).to_owned(),
            rails: rails.map(str::to_owned),
            model: Part::build(&ac, Default::default(), &|_| Err(String::new())).unwrap(),
        };
        Self {
            modelled: links.iter().map(of).collect(),
            unmodelled: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn with_unmodelled(mut self, parts: &[(&str, [&str; 2])]) -> Self {
        self.unmodelled = parts
            .iter()
            .map(|(p, r)| ((*p).to_owned(), r.map(str::to_owned)))
            .collect();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_reaches_two_rails_and_not_the_reference() {
        let rails = ["A", "B", "C"].map(str::to_owned);
        let on = |nets: &[&str]| {
            let nets: Vec<String> = nets.iter().map(|n| (*n).to_owned()).collect();
            between(&nets, &rails, "GND")
        };
        assert_eq!(on(&["B", "A"]), Some(["A", "B"].map(str::to_owned)));
        // a shunt with sense pads of its own
        assert!(on(&["A", "KP", "KN", "C"]).is_some());
        // a regulator, a divider, a part on three rails
        for nets in [&["A", "B", "GND"][..], &["A", "FB"], &["A", "B", "C"]] {
            assert_eq!(on(nets), None);
        }
    }

    #[test]
    fn rails_behind_one_another_are_one_supply() {
        let links = Links::joining(&[("R2", ["B", "C"]), ("R1", ["A", "B"]), ("R3", ["D", "E"])]);
        assert_eq!(links.supply("C"), ["C", "B", "A"]);
        assert!(links.joined("A", "C") && links.joined("F", "F"));
        assert!(!links.joined("A", "D"));
        let t = links.tables(&[1e3, 1e6]);
        assert_eq!((t.len(), t[0].part.as_str()), (3, "R2"));
        let w = std::f64::consts::TAU * 1e6;
        assert!((t[0].z[1][0] - 0.01).abs() < 1e-15 && (t[0].z[1][1] - w * 1e-9).abs() < 1e-15);
    }
}
