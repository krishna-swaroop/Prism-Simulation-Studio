//! The section network's circuit and its preparation passes before the
//! nodal solve.
//!
//! - **Elements:** one-ports; each cavity section's four ratio-1
//!   transformers `T_k` (primary `p_k–n_k`, secondary `in_k–n5`) with their
//!   inductance `L_k` a one-port `in_k–p5`, every `in_k` a node of its own;
//!   and per post (a port's or a via's section) the transformer primaries
//!   of its string, one per step across a cavity, on the steps' centre
//!   nodes. A post's string (its secondaries and its port, rod or coupled
//!   via port) is held folded: the passes see each step as a transformer
//!   and each post's string as joining its steps.
//! - **Passes, in order:** opens removed and shorts merged, the graph cut
//!   at its articulation points, components with no port removed, open
//!   chains removed (once), the section transformers merged away where the
//!   rules allow, series and parallel one-ports combined, one-ports
//!   absorbed into the transformers they are in series with, and one
//!   reference per component.
//!
//! Every pass is exact: the answer is that of the unprepared circuit.

use sim_numerics::Complex64;
use std::collections::HashMap;

mod grounds;

/// An admittance the passes build from leaf admittances (per frequency).
#[derive(Clone, Debug)]
pub enum Val {
    /// A leaf, by index into the circuit's leaf table.
    Leaf(u32),
    /// An open.
    Zero,
    /// `k Y`.
    Scale(f64, Box<Val>),
    /// In series: `1 / Σ 1/Yᵢ` (any open opens it; shorts skipped).
    Series(Vec<Val>),
    /// In parallel: `Σ Yᵢ`.
    Parallel(Vec<Val>),
}

impl Val {
    /// The admittance with `leaf` the leaves' values.
    #[must_use]
    pub fn eval(&self, leaf: &[Complex64]) -> Complex64 {
        let zero = Complex64::new(0.0, 0.0);
        match self {
            Self::Leaf(i) => leaf.get(*i as usize).copied().unwrap_or(zero),
            Self::Zero => zero,
            Self::Scale(k, v) => v.eval(leaf) * *k,
            Self::Parallel(vs) => vs.iter().map(|v| v.eval(leaf)).sum(),
            Self::Series(vs) => {
                let mut z = zero;
                for v in vs {
                    let y = v.eval(leaf);
                    if y.norm() == 0.0 {
                        return zero;
                    }
                    if y.is_finite() {
                        z += 1.0 / y;
                    }
                }
                if z.norm() == 0.0 { zero } else { 1.0 / z }
            }
        }
    }

    /// Whether it conducts at DC, `dc` telling each leaf's (a capacitor's
    /// does not).
    pub(crate) fn conducts(&self, dc: &[bool]) -> bool {
        match self {
            Self::Leaf(i) => dc.get(*i as usize).copied().unwrap_or(false),
            Self::Zero => false,
            Self::Scale(_, v) => v.conducts(dc),
            Self::Series(vs) => vs.iter().all(|v| v.conducts(dc)),
            Self::Parallel(vs) => vs.iter().any(|v| v.conducts(dc)),
        }
    }

    fn series(mut vs: Vec<Self>) -> Self {
        if vs.len() == 1 {
            vs.pop().unwrap_or(Self::Zero)
        } else {
            Self::Series(vs)
        }
    }
}

/// The circuit the passes start from.
pub struct Input {
    /// Nodes `0..nodes` (the section network's, its ties already merged).
    pub nodes: usize,
    /// One-ports: terminals and admittance.
    pub ones: Vec<([u32; 2], Val)>,
    /// Sections' arms: `[p_k, n_k, p5, n5]` and `L_k` ([`Val::Zero`]: open).
    pub arms: Vec<([u32; 4], Val)>,
    /// Per post, its string's steps (upper, lower centre node).
    pub steps: Vec<Vec<[u32; 2]>>,
    /// The elements joining posts' strings (a coupled via group, a rod, a
    /// port's chain): their posts and whether they hold a port.
    pub strings: Vec<(Vec<usize>, bool)>,
    /// Shorts the passes merge: the joins whose plate is a short at
    /// this frequency.
    pub ties: Vec<[u32; 2]>,
    /// Per leaf, whether it conducts at DC (all but the cavities' shunts):
    /// where the references go (`grounds`).
    pub dc: Vec<bool>,
}

/// The prepared circuit, on its own node numbering.
pub struct Output {
    /// Each node's unknown (`u32::MAX`: a reference, or on no branch).
    pub index: Vec<u32>,
    pub unknowns: usize,
    /// For each input node, the node that stands for it (its first copy
    /// where the cut copied it).
    pub alias: Vec<u32>,
    pub ones: Vec<([u32; 2], Val)>,
    /// Two-ports from absorbed transformers: rank one on
    /// `V(t0) − V(t1) − V(t2) + V(t3)` with this admittance.
    pub twos: Vec<([u32; 4], Val)>,
    /// Per post, its steps on the new nodes, `None` where its string was
    /// removed.
    pub steps: Vec<Option<Vec<[u32; 2]>>>,
}

struct One {
    t: [u32; 2],
    v: Val,
    live: bool,
}

struct Tr {
    t: [u32; 4],
    live: bool,
    /// Admittance absorbed on the primary and the secondary.
    y: [Option<Val>; 2],
}

struct Step {
    t: [u32; 2],
    post: usize,
    live: bool,
}

/// A branch: a one-port, a transformer's primary or secondary, or a step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Br {
    One(usize),
    Pri(usize),
    Sec(usize),
    Step(usize),
}

pub(crate) fn find(uf: &mut [u32], mut v: u32) -> u32 {
    while uf[v as usize] != v {
        uf[v as usize] = uf[uf[v as usize] as usize];
        v = uf[v as usize];
    }
    v
}

fn join(uf: &mut [u32], a: u32, b: u32) -> bool {
    let (a, b) = (find(uf, a), find(uf, b));
    if a != b {
        uf[a.max(b) as usize] = a.min(b);
    }
    a != b
}

struct Net {
    /// The node merges.
    uf: Vec<u32>,
    ones: Vec<One>,
    trs: Vec<Tr>,
    steps: Vec<Step>,
    posts: Vec<bool>,
    strings: Vec<(Vec<usize>, bool)>,
    /// Per post, its steps.
    of_post: Vec<Vec<usize>>,
    /// Per leaf, whether it conducts at DC.
    dc: Vec<bool>,
}

impl Net {
    fn new(x: Input) -> Self {
        let n = x.nodes as u32;
        let mut ones: Vec<One> = x
            .ones
            .into_iter()
            .map(|(t, v)| One { t, v, live: true })
            .collect();
        let mut trs = Vec::with_capacity(x.arms.len());
        for (k, (t, l)) in x.arms.into_iter().enumerate() {
            let in_k = n + k as u32;
            trs.push(Tr {
                t: [t[0], t[1], in_k, t[3]],
                live: true,
                y: [None, None],
            });
            ones.push(One {
                t: [in_k, t[2]],
                v: l,
                live: true,
            });
        }
        let nodes = n as usize + trs.len();
        let mut steps = Vec::new();
        let mut of_post = Vec::new();
        for (p, list) in x.steps.iter().enumerate() {
            let mut mine = Vec::new();
            for &t in list {
                mine.push(steps.len());
                steps.push(Step {
                    t,
                    post: p,
                    live: true,
                });
            }
            of_post.push(mine);
        }
        Self {
            uf: {
                let mut uf: Vec<u32> = (0..nodes as u32).collect();
                for &[a, b] in &x.ties {
                    join(&mut uf, a, b);
                }
                uf
            },
            ones,
            trs,
            steps,
            posts: vec![true; x.steps.len()],
            strings: x.strings,
            of_post,
            dc: x.dc,
        }
    }

    fn nodes(&self) -> usize {
        self.uf.len()
    }

    /// Every live branch with its terminals.
    fn branches(&self) -> Vec<(Br, [u32; 2])> {
        let mut out = Vec::new();
        for (k, o) in self.ones.iter().enumerate().filter(|x| x.1.live) {
            out.push((Br::One(k), o.t));
        }
        for (k, t) in self.trs.iter().enumerate().filter(|x| x.1.live) {
            out.push((Br::Pri(k), [t.t[0], t.t[1]]));
            out.push((Br::Sec(k), [t.t[2], t.t[3]]));
        }
        for (k, s) in self.steps.iter().enumerate().filter(|x| x.1.live) {
            out.push((Br::Step(k), s.t));
        }
        out
    }

    fn degrees(&self, br: &[(Br, [u32; 2])]) -> Vec<u32> {
        let mut d = vec![0u32; self.nodes()];
        for (_, [a, b]) in br {
            d[*a as usize] += 1;
            d[*b as usize] += 1;
        }
        d
    }

    /// Every terminal on its merge class's root.
    fn canonical(&mut self) {
        let uf = &mut self.uf;
        for o in &mut self.ones {
            o.t = o.t.map(|v| find(uf, v));
        }
        for t in &mut self.trs {
            t.t = t.t.map(|v| find(uf, v));
        }
        for s in &mut self.steps {
            s.t = s.t.map(|v| find(uf, v));
        }
    }

    /// Removes an element by its branch (a transformer whole); a step's
    /// post goes with it.
    fn remove(&mut self, b: Br) {
        match b {
            Br::One(k) => self.ones[k].live = false,
            Br::Pri(k) | Br::Sec(k) => self.trs[k].live = false,
            Br::Step(k) => {
                self.steps[k].live = false;
                let p = self.steps[k].post;
                self.drop_post(p);
            }
        }
    }

    /// Moves branch `b` to the terminals `t`.
    fn set_terminals(&mut self, b: Br, t: [u32; 2]) {
        match b {
            Br::One(k) => self.ones[k].t = t,
            Br::Pri(k) => [self.trs[k].t[0], self.trs[k].t[1]] = t,
            Br::Sec(k) => [self.trs[k].t[2], self.trs[k].t[3]] = t,
            Br::Step(k) => self.steps[k].t = t,
        }
    }

    fn drop_post(&mut self, p: usize) {
        self.posts[p] = false;
        for &s in &self.of_post[p] {
            self.steps[s].live = false;
        }
    }
}

/// The open one-ports removed (the shorts were merged before).
fn opens(n: &mut Net) -> usize {
    let mut k = 0;
    for o in n.ones.iter_mut().filter(|o| o.live) {
        if matches!(o.v, Val::Zero) {
            o.live = false;
            k += 1;
        }
    }
    k
}

/// A depth-first search of a CSR graph for its biconnected blocks.
struct BlockSearch<'a> {
    head: &'a [u32],
    edges: &'a [(u32, u32)],
    /// Per node, when it was reached (0: not yet) and the earliest node its
    /// subtree reaches back to.
    disc: Vec<u32>,
    low: Vec<u32>,
    time: u32,
    /// The edges followed and not yet in a block.
    open: Vec<u32>,
    /// Per edge, its block; and the number of blocks closed.
    block: Vec<u32>,
    closed: u32,
}

impl BlockSearch<'_> {
    /// Marks `v` reached now.
    fn enter(&mut self, v: usize) {
        self.time += 1;
        self.disc[v] = self.time;
        self.low[v] = self.time;
    }

    /// Follows edge `e` from `v` to `w`; returns whether it reached `w`
    /// for the first time.
    fn follow(&mut self, v: usize, w: usize, e: u32) -> bool {
        if self.disc[w] == 0 {
            self.open.push(e);
            self.enter(w);
            return true;
        }
        if self.disc[w] < self.disc[v] {
            self.open.push(e);
            self.low[v] = self.low[v].min(self.disc[w]);
        }
        false
    }

    /// Leaves `v`, all its edges followed, for `u` it was reached from by
    /// edge `by`; closes the block hanging at `u` when `v`'s subtree
    /// reaches no further back.
    fn leave(&mut self, v: usize, u: usize, by: u32) {
        self.low[u] = self.low[u].min(self.low[v]);
        if self.low[v] < self.disc[u] {
            return;
        }
        while let Some(e) = self.open.pop() {
            self.block[e as usize] = self.closed;
            if e == by {
                break;
            }
        }
        self.closed += 1;
    }

    /// Searches the component of `s`.
    fn search(&mut self, s: usize) {
        self.enter(s);
        // (node, edge it was entered by, next adjacency index in edges)
        let mut stack: Vec<(u32, u32, u32)> = vec![(s as u32, u32::MAX, self.head[s])];
        while let Some(top) = stack.last_mut() {
            let (v, by, idx) = *top;
            let end = self.head[v as usize + 1];
            if idx < end {
                top.2 = idx + 1;
                let (w, e) = self.edges[idx as usize];
                if e != by && self.follow(v as usize, w as usize, e) {
                    stack.push((w, e, self.head[w as usize]));
                }
                continue;
            }
            stack.pop();
            if let Some(&(u, _, _)) = stack.last() {
                self.leave(v as usize, u as usize, by);
            }
        }
    }
}

/// Biconnected blocks of the de-duplicated branch graph: each node pair's
/// block and the articulation points.
fn blocks(nodes: usize, pairs: &[[u32; 2]]) -> (Vec<u32>, Vec<bool>) {
    let mut head = vec![0u32; nodes + 1];
    for &[a, b] in pairs {
        head[a as usize + 1] += 1;
        head[b as usize + 1] += 1;
    }
    for i in 0..nodes {
        head[i + 1] += head[i];
    }
    let mut cursor = head[..nodes].to_vec();
    let mut edges = vec![(0u32, 0u32); head[nodes] as usize];
    for (e, &[a, b]) in pairs.iter().enumerate() {
        let eu = e as u32;
        let pa = cursor[a as usize] as usize;
        cursor[a as usize] += 1;
        edges[pa] = (b, eu);
        let pb = cursor[b as usize] as usize;
        cursor[b as usize] += 1;
        edges[pb] = (a, eu);
    }
    drop(cursor);
    let mut search = BlockSearch {
        head: &head,
        edges: &edges,
        disc: vec![0; nodes],
        low: vec![0; nodes],
        time: 0,
        open: Vec::new(),
        block: vec![u32::MAX; pairs.len()],
        closed: 0,
    };
    for s in 0..nodes {
        if search.disc[s] == 0 && head[s] < head[s + 1] {
            search.search(s);
        }
    }
    let art = articulations(nodes, pairs, &search.block);
    (search.block, art)
}

/// The nodes in more than one block.
fn articulations(nodes: usize, pairs: &[[u32; 2]], block: &[u32]) -> Vec<bool> {
    let mut first: Vec<u32> = vec![u32::MAX; nodes];
    let mut art = vec![false; nodes];
    for (e, &[a, b]) in pairs.iter().enumerate() {
        for v in [a, b] {
            let f = &mut first[v as usize];
            if *f == u32::MAX {
                *f = block[e];
            } else if *f != block[e] {
                art[v as usize] = true;
            }
        }
    }
    art
}

/// The distinct node pairs the branches `br` join (ascending within each,
/// in the order they first appear), and each branch's pair index (`u32::MAX`
/// for self-loops).
fn distinct_pairs(br: &[(Br, [u32; 2])]) -> (Vec<[u32; 2]>, Vec<u32>) {
    let mut id: HashMap<[u32; 2], u32> = HashMap::with_capacity(br.len() / 2);
    let mut pairs: Vec<[u32; 2]> = Vec::new();
    let mut br_pair = Vec::with_capacity(br.len());
    for (_, [a, b]) in br {
        if a == b {
            br_pair.push(u32::MAX);
        } else {
            let key = [*a.min(b), *a.max(b)];
            let pid = *id.entry(key).or_insert_with(|| {
                let p = pairs.len() as u32;
                pairs.push(key);
                p
            });
            br_pair.push(pid);
        }
    }
    (pairs, br_pair)
}

/// Each node's lowest-numbered block (`u32::MAX`: in none).
fn lowest_blocks(nodes: usize, pairs: &[[u32; 2]], block: &[u32]) -> Vec<u32> {
    let mut lowest: Vec<u32> = vec![u32::MAX; nodes];
    for (e, &[a, b]) in pairs.iter().enumerate() {
        for v in [a, b] {
            lowest[v as usize] = lowest[v as usize].min(block[e]);
        }
    }
    lowest
}

/// Every articulation point copied fresh into each block it is in;
/// returns the number of articulation points and each old node's first
/// copy.
fn cut(n: &mut Net) -> (usize, Vec<u32>) {
    n.canonical();
    let br = n.branches();
    let (pairs, br_pair) = distinct_pairs(&br);
    let nodes = n.nodes();
    let (block, art) = blocks(nodes, &pairs);
    let lowest = lowest_blocks(nodes, &pairs, &block);
    let mut copy: HashMap<(u32, u32), u32> = HashMap::new();
    let mut next = nodes as u32;
    let mut at = |v: u32, blk: u32| -> u32 {
        if !art[v as usize] {
            return v;
        }
        *copy.entry((v, blk)).or_insert_with(|| {
            next += 1;
            next - 1
        })
    };
    for ((b, [p, q]), pid) in br.into_iter().zip(br_pair) {
        let blk = if pid == u32::MAX {
            lowest[p as usize]
        } else {
            block[pid as usize]
        };
        n.set_terminals(b, [at(p, blk), at(q, blk)]);
    }
    let alias = (0..nodes).map(|v| at(v as u32, lowest[v])).collect();
    n.uf = (0..next).collect();
    (art.iter().filter(|x| **x).count(), alias)
}

/// The components with no port removed (each element joining all its
/// terminals, a string its posts' steps); returns the elements removed.
fn unconnected(n: &mut Net) -> usize {
    let mut uf: Vec<u32> = (0..n.nodes() as u32).collect();
    for (_, [a, b]) in n.branches() {
        join(&mut uf, a, b);
    }
    for t in n.trs.iter().filter(|t| t.live) {
        join(&mut uf, t.t[0], t.t[2]);
    }
    let mut port = vec![false; n.nodes()];
    for (posts, has_port) in &n.strings {
        let nodes: Vec<u32> = posts
            .iter()
            .flat_map(|&p| n.of_post[p].iter())
            .filter(|&&s| n.steps[s].live)
            .map(|&s| n.steps[s].t[0])
            .collect();
        for w in nodes.windows(2) {
            join(&mut uf, w[0], w[1]);
        }
        if *has_port && let Some(&v) = nodes.first() {
            port[find(&mut uf, v) as usize] = true;
        }
    }
    let mut removed = 0;
    for (b, [a, _]) in n.branches() {
        if !port[find(&mut uf, a) as usize] {
            let whole = !matches!(b, Br::Sec(_));
            if whole && is_live(n, b) {
                n.remove(b);
                removed += 1;
            }
        }
    }
    removed
}

fn is_live(n: &Net, b: Br) -> bool {
    match b {
        Br::One(k) => n.ones[k].live,
        Br::Pri(k) | Br::Sec(k) => n.trs[k].live,
        Br::Step(k) => n.steps[k].live,
    }
}

/// Once, every one-port or transformer with a branch on a node of
/// degree one removed (its transformer whole).
fn open_chains(n: &mut Net) -> usize {
    let br = n.branches();
    let d = n.degrees(&br);
    let mut removed = 0;
    for (b, [p, q]) in br {
        if (d[p as usize] == 1 || d[q as usize] == 1) && is_live(n, b) {
            n.remove(b);
            removed += 1;
        }
    }
    removed
}

/// The node pairs to join when a section transformer with terminals `t`
/// can go: its ends on one side already one node, or its windings in
/// different parts of the circuit (`conn`, which then become one).
fn merge_of(t: [u32; 4], conn: &mut [u32]) -> Option<[(u32, u32); 2]> {
    if t[0] == t[2] {
        return Some([(t[3], t[1]), (t[3], t[1])]);
    }
    if t[1] == t[3] {
        return Some([(t[2], t[0]), (t[2], t[0])]);
    }
    join(conn, t[0], t[2]).then_some([(t[2], t[0]), (t[3], t[1])])
}

/// One round of [`merges`] over the transformers; returns the number
/// removed.
fn merge_round(n: &mut Net, conn: &mut [u32]) -> usize {
    let mut removed = 0;
    for k in 0..n.trs.len() {
        if !n.trs[k].live {
            continue;
        }
        let t = n.trs[k].t.map(|v| find(&mut n.uf, v));
        let Some(m) = merge_of(t, conn) else { continue };
        for (a, b) in m {
            join(&mut n.uf, a, b);
        }
        n.trs[k].live = false;
        removed += 1;
    }
    removed
}

/// The section transformers merged away, in rounds until one removes
/// none; returns the number removed.
fn merges(n: &mut Net) -> usize {
    n.canonical();
    let mut conn: Vec<u32> = (0..n.nodes() as u32).collect();
    for (_, [a, b]) in n.branches() {
        join(&mut conn, a, b);
    }
    let mut removed = 0;
    loop {
        let k = merge_round(n, &mut conn);
        if k == 0 {
            break;
        }
        removed += k;
    }
    n.canonical();
    removed
}

/// Classes of branches joined through nodes of degree two; `only` picks
/// which branches may join.
fn chains(n: &Net, only: &dyn Fn(Br) -> bool) -> (Vec<(Br, [u32; 2])>, Vec<u32>) {
    let br = n.branches();
    let d = n.degrees(&br);
    let mut first = vec![u32::MAX; n.nodes()];
    let mut uf: Vec<u32> = (0..br.len() as u32).collect();
    for (i, &(kind, [a, b])) in br.iter().enumerate() {
        let iu = i as u32;
        for v in if a == b { [a, u32::MAX] } else { [a, b] } {
            if v == u32::MAX || d[v as usize] != 2 {
                continue;
            }
            let slot = &mut first[v as usize];
            if *slot == u32::MAX {
                *slot = iu;
            } else if only(br[*slot as usize].0) && only(kind) {
                join(&mut uf, *slot, iu);
            }
        }
    }
    (br, uf)
}

/// The two ends of a class of branches (each end a terminal appearing
/// once), or `None` for a loop.
fn ends(members: &[[u32; 2]]) -> Option<[u32; 2]> {
    let mut verts: Vec<u32> = Vec::with_capacity(members.len() * 2);
    for &[a, b] in members {
        verts.push(a);
        verts.push(b);
    }
    verts.sort_unstable();
    let mut odd = [0u32; 2];
    let mut n_odd = 0usize;
    let mut i = 0;
    while i < verts.len() {
        let v = verts[i];
        let start = i;
        while i < verts.len() && verts[i] == v {
            i += 1;
        }
        if i - start == 1 {
            if n_odd == 2 {
                return None;
            }
            odd[n_odd] = v;
            n_odd += 1;
        }
    }
    (n_odd == 2).then_some(odd)
}

/// Branch classes as lists of branch indices, ascending, the classes in
/// the order of their first branch (so the merged branches, and the
/// nodal matrix's sums, come out the same every run).
fn classes(uf: &mut [u32]) -> Vec<Vec<usize>> {
    let mut counts = vec![0u32; uf.len()];
    for i in 0..uf.len() {
        let r = find(uf, i as u32) as usize;
        counts[r] += 1;
    }
    let mut gid = vec![u32::MAX; uf.len()];
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in 0..uf.len() {
        let r = find(uf, i as u32) as usize;
        if counts[r] <= 1 {
            continue;
        }
        let g = if gid[r] == u32::MAX {
            let idx = out.len();
            gid[r] = idx as u32;
            out.push(Vec::with_capacity(counts[r] as usize));
            idx
        } else {
            gid[r] as usize
        };
        out[g].push(i);
    }
    out
}

/// Chains of one-ports combined in series; returns (one-ports in
/// chains, chains).
fn series(n: &mut Net) -> (usize, usize) {
    let (br, mut uf) = chains(n, &|b| matches!(b, Br::One(_)));
    let (mut before, mut after) = (0, 0);
    for class in classes(&mut uf) {
        let terms: Vec<[u32; 2]> = class.iter().map(|&i| br[i].1).collect();
        let Some(e) = ends(&terms) else { continue };
        let mut vals = Vec::with_capacity(class.len());
        for &i in &class {
            if let Br::One(k) = br[i].0 {
                n.ones[k].live = false;
                vals.push(std::mem::replace(&mut n.ones[k].v, Val::Zero));
            }
        }
        before += vals.len();
        after += 1;
        n.ones.push(One {
            t: e,
            v: Val::series(vals),
            live: true,
        });
    }
    (before, after)
}

/// One-ports on one node pair combined; returns (combined, groups).
fn parallel(n: &mut Net) -> (usize, usize) {
    let mut pairs: Vec<([u32; 2], usize)> = n
        .ones
        .iter()
        .enumerate()
        .filter(|(_, o)| o.live && o.t[0] != o.t[1])
        .map(|(k, o)| ([o.t[0].min(o.t[1]), o.t[0].max(o.t[1])], k))
        .collect();
    pairs.sort_unstable();
    let (mut before, mut after) = (0, 0);
    let mut i = 0;
    while i < pairs.len() {
        let t = pairs[i].0;
        let start = i;
        while i < pairs.len() && pairs[i].0 == t {
            i += 1;
        }
        if i - start <= 1 {
            continue;
        }
        before += i - start;
        after += 1;
        let vals = pairs[start..i]
            .iter()
            .map(|&(_, k)| {
                n.ones[k].live = false;
                std::mem::replace(&mut n.ones[k].v, Val::Zero)
            })
            .collect();
        n.ones.push(One {
            t,
            v: Val::Parallel(vals),
            live: true,
        });
    }
    (before, after)
}

/// The one-ports and the transformer windings (transformer, `0` primary
/// or `1` secondary) among `branches`.
fn ones_and_windings(branches: impl Iterator<Item = Br>) -> (Vec<usize>, Vec<(usize, usize)>) {
    let (mut ones, mut windings) = (Vec::new(), Vec::new());
    for b in branches {
        match b {
            Br::One(k) => ones.push(k),
            Br::Pri(k) => windings.push((k, 0)),
            Br::Sec(k) => windings.push((k, 1)),
            Br::Step(_) => {}
        }
    }
    (ones, windings)
}

/// Per chain holding section windings and one-ports (and no post
/// step), the one-ports' series admittance shared out over the windings
/// (`k Y` each of `k`), their ends joined; returns (one-ports absorbed,
/// transformers absorbing).
fn absorb(n: &mut Net) -> (usize, usize) {
    let (br, mut uf) = chains(n, &|_| true);
    let mut absorbed = 0;
    let mut joins: Vec<[u32; 2]> = Vec::new();
    for class in classes(&mut uf) {
        // a loop (its ends already one node) is absorbed as a chain: its
        // elements carry one current all the same
        if class.iter().any(|&i| matches!(br[i].0, Br::Step(_))) {
            continue;
        }
        let (ones, windings) = ones_and_windings(class.iter().map(|&i| br[i].0));
        if ones.is_empty() || windings.is_empty() {
            continue;
        }
        let y = Val::series(
            ones.iter()
                .map(|&k| {
                    n.ones[k].live = false;
                    joins.push(n.ones[k].t);
                    std::mem::replace(&mut n.ones[k].v, Val::Zero)
                })
                .collect(),
        );
        absorbed += ones.len();
        if let [(k, side)] = windings[..] {
            n.trs[k].y[side] = Some(y);
        } else {
            let share = windings.len() as f64;
            for (k, side) in windings {
                n.trs[k].y[side] = Some(Val::Scale(share, Box::new(y.clone())));
            }
        }
    }
    for [a, b] in joins {
        join(&mut n.uf, a, b);
    }
    n.canonical();
    let into = n
        .trs
        .iter()
        .filter(|t| t.live && t.y.iter().any(Option::is_some))
        .count();
    (absorbed, into)
}

/// The kept transformers as two-ports (ratio one: the series of what each
/// winding absorbed), or the number left unabsorbed.
fn two_ports(n: &mut Net) -> Result<Vec<([u32; 4], Val)>, usize> {
    let left = n
        .trs
        .iter()
        .filter(|t| t.live && t.y.iter().all(Option::is_none))
        .count();
    if left > 0 {
        return Err(left);
    }
    Ok(n.trs
        .iter_mut()
        .filter(|t| t.live)
        .map(|t| {
            let ys = [t.y[0].take(), t.y[1].take()]
                .into_iter()
                .flatten()
                .collect();
            (t.t, Val::series(ys))
        })
        .collect())
}

/// The passes over `x`.
///
/// # Errors
/// A section transformer left unabsorbed (the nodal solve has no ideal
/// transformer).
pub fn prepare(x: Input) -> Result<Output, String> {
    let mut n = Net::new(x);
    opens(&mut n);
    let (_, alias) = cut(&mut n);
    unconnected(&mut n);
    open_chains(&mut n);
    merges(&mut n);
    series(&mut n);
    parallel(&mut n);
    absorb(&mut n);
    let twos =
        two_ports(&mut n).map_err(|k| format!("{k} section transformers left unabsorbed"))?;
    let alias: Vec<u32> = alias.iter().map(|&v| find(&mut n.uf, v)).collect();
    let (index, unknowns) = grounds::references(&n, &twos);
    let steps = (0..n.posts.len())
        .map(|p| {
            n.posts[p].then(|| {
                n.of_post[p]
                    .iter()
                    .map(|&s| n.steps[s].t)
                    .collect::<Vec<[u32; 2]>>()
            })
        })
        .collect();
    let ones = n
        .ones
        .into_iter()
        .filter(|o| o.live && o.t[0] != o.t[1])
        .map(|o| (o.t, o.v))
        .collect();
    Ok(Output {
        index,
        unknowns,
        alias,
        ones,
        twos,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(i: u32) -> Val {
        Val::Leaf(i)
    }

    #[test]
    fn series_and_parallel_values() {
        let y = [Complex64::new(2.0, 0.0), Complex64::new(2.0, 0.0)];
        assert!((Val::Series(vec![leaf(0), leaf(1)]).eval(&y).re - 1.0).abs() < 1e-12);
        assert!((Val::Parallel(vec![leaf(0), leaf(1)]).eval(&y).re - 4.0).abs() < 1e-12);
        assert_eq!(Val::Series(vec![leaf(0), Val::Zero]).eval(&y).norm(), 0.0);
    }

    #[test]
    fn blocks_of_two_triangles_share_one_point() {
        // triangles 0-1-2 and 2-3-4 meet at 2
        let pairs = [[0, 1], [1, 2], [0, 2], [2, 3], [3, 4], [2, 4]];
        let (block, art) = blocks(5, &pairs);
        assert_eq!(art, vec![false, false, true, false, false]);
        assert_eq!(block[0], block[1]);
        assert_ne!(block[0], block[3]);
        assert_eq!(block[3], block[5]);
    }

    /// One section between two single-cell planes, a port across it: the
    /// arms merge away or absorb, and every component keeps a reference.
    #[test]
    fn one_section_prepares() {
        // nodes: 0 top centre, 1 bottom centre, 2..6 top sides, 6..10 bottom
        // sides, a lateral from each top side to its bottom side's partner
        let mut ones = vec![([0, 1], leaf(0))];
        for k in 0..4u32 {
            ones.push(([2 + k, 0], leaf(1)));
            ones.push(([6 + k, 1], leaf(1)));
        }
        let arms = (0..4u32).map(|k| ([2 + k, 6 + k, 0, 1], leaf(2))).collect();
        let x = Input {
            nodes: 10,
            ones,
            arms,
            steps: vec![vec![[0, 1]]],
            strings: vec![(vec![0], true)],
            ties: Vec::new(),
            dc: vec![false, true, true],
        };
        let out = prepare(x).unwrap_or_else(|e| panic!("{e}"));
        assert!(out.unknowns > 0);
        assert!(out.steps[0].is_some());
    }
}
