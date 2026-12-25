//! Multilayer assembly: a column of full planes splits into independent gaps
//! (each equal to its pair alone), and the port matrix does not depend on
//! which unknown is the reference.

use ac_pdn::assembly::{self, Gap, MlPort, Prefer};
use ac_pdn::kernel::agg::ETA;
use ac_pdn::kernel::curve::{Curve, Pt};
use ac_pdn::kernel::mesh::{BgMesh, structured};
use ac_pdn::kernel::shape::{Conductor, Role, Shape, Solid};
use ac_pdn::solve::Operator;
use pi_board::material::{Dielectric, Stack};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use std::f64::consts::TAU;

const MM: f64 = 1e-3;

/// Port matrices, one per frequency.
type Sweep = Vec<CMatrix>;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Curve> {
    let p: [Pt; 4] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    (0..4)
        .map(|k| Curve::Line {
            a: p[k],
            b: p[(k + 1) % 4],
        })
        .collect()
}

fn solid(l: Vec<Curve>, role: Role) -> Solid {
    Solid {
        shape: Shape::new(vec![l]),
        role,
        group: 0,
    }
}

/// 30 × 20 mm plane with circular holes `(centre, radius)` and rectangular
/// openings.
fn plane(holes: &[(Pt, f64)], openings: &[[f64; 4]]) -> Conductor {
    let mut s = vec![solid(rect(0.0, 0.0, 30.0 * MM, 20.0 * MM), Role::Add)];
    for &(c, r) in holes {
        s.push(solid(vec![Curve::arc(c, r, 0.0, TAU)], Role::Cut));
    }
    for o in openings {
        s.push(solid(rect(o[0], o[1], o[2], o[3]), Role::Cut));
    }
    Conductor::new(s)
}

fn patch(c: Pt) -> Conductor {
    let w = 0.5 * MM;
    Conductor::new(vec![solid(
        rect(c[0] - w, c[1] - w, c[0] + w, c[1] + w),
        Role::Add,
    )])
}

fn stack(h: f64) -> Stack {
    Stack {
        h,
        er: 4.3,
        tand: 0.02,
        sigma: 5.8e7,
        thickness: [None; 2],
        dielectric: Dielectric::Constant,
        layers: Vec::new(),
    }
}

fn mesh() -> BgMesh {
    structured(
        [0.0, 0.0],
        [30.0 * MM, 20.0 * MM],
        1.1 * MM,
        [0.13 * MM, 0.07 * MM],
    )
}

fn freqs() -> Vec<f64> {
    ac_pdn::solve::geomspace(1e7, 3e9, 12)
}

const A: Pt = [8.0 * MM, 10.0 * MM];
const B: Pt = [22.0 * MM, 10.0 * MM];
const C: Pt = [15.0 * MM, 4.0 * MM];

fn holes() -> Vec<(Pt, f64)> {
    vec![
        ([15.0 * MM, 10.0 * MM], 1.3 * MM),
        ([12.3 * MM, 15.1 * MM], 0.45 * MM),
    ]
}

fn run_ml(
    conds: &[Conductor],
    gaps: &[Gap],
    ports: &[MlPort],
    prefer: Prefer,
) -> Result<(Sweep, assembly::MlStats), String> {
    let mesh = mesh();
    let regions = assembly::Regions::new(conds, gaps, &[]);
    let core = assembly::Core::new(&mesh, &regions, gaps, 1);
    assert_eq!(core.stats.orphan_pieces, 0);
    let c = assembly::constrain(&core, ETA, prefer);
    let blocks = assembly::assemble(&core, &c, gaps.len()).map_err(|e| e.to_string())?;
    let (b, areas) = assembly::port_vectors(&core, &c, ports);
    for a in &areas {
        assert!((a[0] - a[1]).abs() < 1e-12 * a[0], "{a:?}");
    }
    let s = Operator::new(blocks, gaps, Vec::new(), None)
        .sweep(&b, &freqs(), 1)
        .map_err(|e| e.to_string())?;
    Ok((s, c.stats))
}

/// One gap alone: the two conductors on the same core.
fn single(conds: [&Conductor; 2], h: f64, centres: &[Pt]) -> Result<Sweep, String> {
    let gaps = [Gap {
        upper: 0,
        lower: 1,
        stack: stack(h),
    }];
    let ports: Vec<MlPort> = centres
        .iter()
        .map(|&p| MlPort {
            upper: 0,
            lower: 1,
            patch: patch(p),
        })
        .collect();
    run_ml(
        &[conds[0].clone(), conds[1].clone()],
        &gaps,
        &ports,
        Prefer::Upper,
    )
    .map(|r| r.0)
}

fn rel(a: Complex64, b: Complex64) -> f64 {
    (a - b).norm() / b.norm()
}

fn max_rel(a: &Sweep, b: &Sweep, map: &[(usize, usize, usize, usize)]) -> f64 {
    let mut worst: f64 = 0.0;
    for (za, zb) in a.iter().zip(b) {
        for &(i, j, k, l) in map {
            worst = worst.max(rel(za.get(i, j), zb.get(k, l)));
        }
    }
    worst
}

#[test]
fn a_column_of_full_planes_splits_into_independent_gaps() -> Result<(), String> {
    let (h1, h2) = (0.1 * MM, 0.25 * MM);
    let p = || plane(&holes(), &[]);
    let conds = vec![p(), p(), p()];
    let st = move |u: usize, l: usize| match (u, l) {
        (0, 1) => stack(h1),
        (1, 2) => stack(h2),
        _ => stack(h1 + h2),
    };
    let gaps = assembly::all_pairs(3, &st);
    let ports = vec![
        MlPort {
            upper: 0,
            lower: 1,
            patch: patch(A),
        },
        MlPort {
            upper: 1,
            lower: 2,
            patch: patch(B),
        },
        MlPort {
            upper: 0,
            lower: 2,
            patch: patch(C),
        },
    ];
    let (z, stats) = run_ml(&conds, &gaps, &ports, Prefer::Upper)?;
    let one = single([&conds[0], &conds[1]], h1, &[A, C])?;
    let two = single([&conds[1], &conds[2]], h2, &[B, C])?;
    // Rounding alone moves these by 1e-8.
    assert!(
        max_rel(&z, &one, &[(0, 0, 0, 0), (0, 2, 0, 1)]) < 1e-7,
        "{stats:?}"
    );
    assert!(max_rel(&z, &two, &[(1, 1, 0, 0), (1, 2, 0, 1)]) < 1e-7);
    for (zf, (o, t)) in z.iter().zip(one.iter().zip(&two)) {
        assert!(
            zf.get(0, 1).norm() < 1e-8 * zf.get(0, 0).norm(),
            "Z12 {}",
            zf.get(0, 1)
        );
        // Across both gaps in series at C.
        assert!(rel(zf.get(2, 2), o.get(1, 1) + t.get(1, 1)) < 1e-7);
    }
    Ok(())
}

#[test]
fn reference_choice_does_not_change_the_ports() -> Result<(), String> {
    let (h1, h2) = (0.1 * MM, 0.2 * MM);
    let top = plane(&holes(), &[]);
    let mid = plane(&[], &[[13.0 * MM, 7.0 * MM, 17.4 * MM, 13.2 * MM]]);
    let bottom = plane(&[([4.0 * MM, 4.0 * MM], 0.6 * MM)], &[]);
    let conds = vec![top, mid, bottom];
    let st = move |u: usize, l: usize| match (u, l) {
        (0, 1) => stack(h1),
        (1, 2) => stack(h2),
        _ => stack(h1 + h2),
    };
    let gaps = assembly::all_pairs(3, &st);
    let ports = vec![
        MlPort {
            upper: 0,
            lower: 1,
            patch: patch(A),
        },
        MlPort {
            upper: 1,
            lower: 2,
            patch: patch(B),
        },
    ];
    let (up, s_up) = run_ml(&conds, &gaps, &ports, Prefer::Upper)?;
    let (low, _) = run_ml(&conds, &gaps, &ports, Prefer::Lower)?;
    let e = max_rel(&up, &low, &[(0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 1, 1)]);
    assert!(e < 1e-6, "reference dependence {e:e}; {s_up:?}");
    // The opening couples the gaps.
    let last = &up[up.len() - 1];
    assert!(last.get(0, 1).norm() > 1e-3 * last.get(0, 0).norm());
    Ok(())
}

/// Two barrel posts 0.5 mm apart in one 0.5 mm gap: with the close-pair
/// sizes (`via::close_pairs`) the mesh resolves the field between them,
/// so their transfer impedance matches a uniformly fine mesh.
#[test]
fn close_barrels_are_resolved() -> Result<(), String> {
    use ac_pdn::assembly::MlPost;
    use ac_pdn::kernel::bg::{BgSpec, background};
    let conds = [plane(&[], &[]), plane(&[], &[])];
    let gaps = [Gap {
        upper: 0,
        lower: 1,
        stack: stack(0.5 * MM),
    }];
    let post = |x: f64| MlPost {
        upper: 0,
        lower: 1,
        centre: [x, 10.0 * MM],
        r: 0.15 * MM,
    };
    let posts = [post(14.75 * MM), post(15.25 * MM)];
    let fs = [1e8, 1e9];
    let z12 = |h_near: f64, close: bool| -> Result<Vec<Complex64>, String> {
        let pairs = ac_pdn::assembly::via::close_pairs(&posts, h_near);
        let spec = BgSpec {
            lo: [0.0, 0.0],
            hi: [30.0 * MM, 20.0 * MM],
            circles: posts.iter().map(|p| (p.centre, p.r)).collect(),
            h_max: 2.0 * MM,
            sizes: posts
                .iter()
                .map(|p| (p.centre, h_near))
                .chain(pairs.sizes.iter().copied().filter(|_| close))
                .collect(),
        };
        let mesh = background(&spec)?;
        let regions = assembly::Regions::new(&conds, &gaps, &posts);
        let core = assembly::Core::new(&mesh, &regions, &gaps, 2);
        let c = assembly::constrain(&core, ETA, Prefer::Upper);
        let (b, _) = assembly::post_vectors(&core, &c, &gaps, &posts);
        let blocks = assembly::assemble(&core, &c, gaps.len()).map_err(|e| e.to_string())?;
        let s = Operator::new(blocks, &gaps, Vec::new(), None)
            .sweep(&b, &fs, 2)
            .map_err(|e| e.to_string())?;
        Ok(s.iter().map(|z| z.get(0, 1)).collect())
    };
    let fine = z12(0.03 * MM, false)?;
    let with = z12(0.35 * MM, true)?;
    let err = |a: &[Complex64]| {
        a.iter()
            .zip(&fine)
            .map(|(x, y)| rel(*x, *y))
            .fold(0.0, f64::max)
    };
    let e = err(&with);
    assert!(e < 0.01, "close-pair mesh {e:e} from the fine mesh");
    Ok(())
}

/// Two cavities stacked on a thin plane, each
/// shorted by a barrel at C (a via ladder), couple through the plane's
/// transfer impedance at low frequency, and the coupling fades as the skin
/// depth closes; without it a column of full planes splits.
#[test]
fn stacked_cavities_couple_through_a_thin_plane() {
    let conds = vec![plane(&[], &[]), plane(&[], &[]), plane(&[], &[])];
    let thin = |h: f64| Stack {
        thickness: [Some(35e-6); 2],
        ..stack(h)
    };
    let gaps = assembly::all_pairs(3, &|_, _| thin(100e-6));
    let shorts: Vec<ac_pdn::assembly::via::Stitch> = [(0, 1), (1, 2)]
        .iter()
        .map(|&(u, l)| ac_pdn::assembly::via::Stitch {
            post: assembly::MlPost {
                upper: u,
                lower: l,
                centre: C,
                r: 0.3 * MM,
            },
            through: Vec::new(),
            length: 100e-6,
            plating: 25e-6,
        })
        .collect();
    let posts: Vec<assembly::MlPost> = shorts.iter().map(|s| s.post).collect();
    let mesh = mesh();
    let regions = assembly::Regions::new(&conds, &gaps, &posts);
    let core = assembly::Core::new(&mesh, &regions, &gaps, 1);
    let c = assembly::constrain(&core, ETA, Prefer::Upper);
    let ports = vec![
        MlPort {
            upper: 0,
            lower: 1,
            patch: patch(A),
        },
        MlPort {
            upper: 1,
            lower: 2,
            patch: patch(B),
        },
    ];
    let (sb, _) = assembly::post_vectors(&core, &c, &gaps, &posts);
    let mut extra = sb.clone();
    let cp = ac_pdn::assembly::transfer::ClassPieces::new(&core, &regions, &gaps, 1);
    extra.extend(ac_pdn::assembly::transfer::entries(&cp, &c));
    let blocks =
        assembly::assemble_with(&core, &c, gaps.len(), &extra).unwrap_or_else(|e| panic!("{e}"));
    let stitch = ac_pdn::assembly::via::stitch_matrices(&blocks.pattern, &sb, &shorts)
        .unwrap_or_else(|e| panic!("{e}"));
    let t = ac_pdn::assembly::transfer::Transfer::new(&cp, &c, &blocks.pattern)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!t.terms.is_empty());
    let (b, _) = assembly::port_vectors(&core, &c, &ports);
    let fs = [1e6, 1e8];
    let run = |tr: Option<&ac_pdn::assembly::transfer::Transfer>| {
        Operator::new(blocks.clone(), &gaps, stitch.clone(), tr)
            .sweep(&b, &fs, 1)
            .unwrap_or_else(|e| panic!("{e}"))
    };
    let coupling = |s: &Sweep, k: usize| {
        let z = &s[k];
        z.get(0, 1).norm() / (z.get(0, 0).norm() * z.get(1, 1).norm()).sqrt()
    };
    let off = run(None);
    let on = run(Some(&t));
    let (lo, hi) = (coupling(&on, 0), coupling(&on, 1));
    // without transfer: only the shared potential, small
    assert!(coupling(&off, 0) < 0.01, "{}", coupling(&off, 0));
    assert!(lo > 0.05, "1 MHz coupling {lo}");
    assert!(hi < 0.1 * lo, "100 MHz {hi} against 1 MHz {lo}");
}

/// The coupled column class covers exactly where all three planes are,
/// cut elements included: the board less the middle plane's opening.
#[test]
fn the_column_class_region_is_exact_on_cut_elements() {
    let opening = [10.0 * MM, 6.0 * MM, 14.3 * MM, 10.7 * MM];
    let conds = vec![plane(&[], &[]), plane(&[], &[opening]), plane(&[], &[])];
    let thin = Stack {
        thickness: [Some(35e-6); 2],
        ..stack(100e-6)
    };
    let gaps = assembly::all_pairs(3, &|_, _| thin.clone());
    let mesh = mesh();
    let regions = assembly::Regions::new(&conds, &gaps, &[]);
    let core = assembly::Core::new(&mesh, &regions, &gaps, 1);
    let cp = ac_pdn::assembly::transfer::ClassPieces::new(&core, &regions, &gaps, 1);
    assert_eq!(cp.classes, vec![vec![0, 2]], "{:?}", cp.classes);
    let area: f64 = cp
        .pieces
        .iter()
        .map(|(_, per)| per[0].frac * mesh.affine[per[0].elem as usize].det / 2.0)
        .sum();
    let expect = 30.0 * MM * 20.0 * MM - (opening[2] - opening[0]) * (opening[3] - opening[1]);
    assert!((area / expect - 1.0).abs() < 1e-9, "{area} {expect}");
    let cut = cp
        .pieces
        .iter()
        .filter(|(_, per)| per[0].frac < 1.0 - 1e-9)
        .count();
    assert!(cut > 0);
}

/// Each conductor's active region, built from its finished gap regions,
/// is the union of those gaps' clauses over the conductors themselves:
/// planes with openings and holes, and an island between them.
#[test]
fn active_regions_from_gap_boundaries_are_the_clause_unions() {
    use ac_pdn::kernel::region::Region;
    let conds = vec![
        plane(&[([8.0 * MM, 7.0 * MM], 1.2 * MM)], &[]),
        plane(&[], &[[10.0 * MM, 6.0 * MM, 14.3 * MM, 10.7 * MM]]),
        patch([12.0 * MM, 8.0 * MM]),
        plane(
            &[([20.0 * MM, 12.0 * MM], 2.0 * MM)],
            &[[2.0 * MM, 2.0 * MM, 5.0 * MM, 4.0 * MM]],
        ),
    ];
    let gaps = assembly::all_pairs(conds.len(), &|_, _| stack(100e-6));
    let regions = assembly::Regions::new(&conds, &gaps, &[]);
    // each gap region (built from the solids that meet its window) is the
    // region of the whole conductors
    for (g, r) in &regions.gaps {
        let whole = Region::union_of(&regions.all, &r.global_clauses(), regions.scale);
        let (a, w) = (r.area(), whole.area());
        assert!((a - w).abs() <= 1e-9 * w, "gap {g}: {a} vs {w}");
    }
    for (k, active) in regions.active.iter().enumerate() {
        let clauses: Vec<_> = regions
            .gaps
            .iter()
            .flat_map(|(_, r)| r.global_clauses())
            .filter(|c| c.all.contains(&k))
            .collect();
        let want = Region::union_of(&regions.all, &clauses, regions.scale);
        let (a, w) = (active.area(), want.area());
        assert!(w > 0.0, "conductor {k} bounds no gap");
        assert!(
            (a - w).abs() <= 1e-9 * w.max(1e-12),
            "conductor {k}: {a} vs {w}"
        );
        for i in 0..40 {
            for j in 0..27 {
                let p = [
                    (0.37 + 0.75 * f64::from(i)) * MM,
                    (0.29 + 0.75 * f64::from(j)) * MM,
                ];
                assert_eq!(
                    active.contains(p),
                    want.contains(p),
                    "conductor {k} at {p:?}"
                );
            }
        }
    }
}
