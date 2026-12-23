//! One information-set tree per live decision. There are no opponent
//! nodes. Opposing actions and chance are sampled in the simulator.
//! Child choices are learned only on planning draws. Frozen scoring
//! cannot create nodes, update Q, or use hidden world identifiers.
use crate::{Result, history::Labels, play::Menu, rollout::Decisions};
use rustmage::{ObjectRef, Observation};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub prior: f64,
    pub visits: u32,
    sum: f64,
}
impl Edge {
    pub fn new(prior: f64) -> Self {
        Self {
            prior,
            visits: 0,
            sum: 0.,
        }
    }
    pub fn update(&mut self, q: f64) {
        self.visits += 1;
        self.sum += q;
    }
    fn mean(&self) -> f64 {
        self.sum / f64::from(self.visits.max(1))
    }
}
/// Edges always have a stable ordering before reaching this function.
/// Visit each retained edge once before the first optimistic comparison.
pub fn puct(edges: &[Edge], c: f64) -> usize {
    if let Some(i) = edges.iter().position(|e| e.visits == 0) {
        return i;
    }
    let bonus = c * f64::from(edges.iter().map(|e| e.visits).sum::<u32>()).sqrt();
    let mut best = 0;
    let mut q = f64::NEG_INFINITY;
    for (i, e) in edges.iter().enumerate() {
        let value = e.mean() + bonus * e.prior / (1. + f64::from(e.visits));
        if value > q {
            best = i;
            q = value;
        }
    }
    best
}

struct Node {
    // Sorted canonical menu indices, in descending prior order.
    order: Vec<usize>,
    edges: Vec<Edge>,
    visits: u32,
}
impl Node {
    fn new(menu: &Menu, ordered: &[usize]) -> Self {
        let mut order: Vec<_> = (0..ordered.len())
            .filter(|&j| {
                menu.expanded
                    || !menu
                        .actions
                        .get(ordered[j])
                        .is_some_and(crate::payment::is_source)
            })
            .collect();
        order.sort_by(|&i, &j| menu.prior[ordered[j]].total_cmp(&menu.prior[ordered[i]]));
        let edges = order
            .iter()
            .map(|&i| Edge::new(menu.prior[ordered[i]]))
            .collect();
        Self {
            order,
            edges,
            visits: 0,
        }
    }
    fn choose(&self, train: bool, c: f64) -> Option<usize> {
        if train {
            // Two edges initially. Retain one additional move each time
            // the square-root widening threshold is crossed.
            let width = (1 + (self.visits + 1).isqrt() as usize).min(self.edges.len());
            return Some(puct(&self.edges[..width], c));
        }
        // A single observation supplies no comparison. Use the policy.
        if self.visits < 2 {
            return None;
        }
        let mut choice = None;
        let mut high = f64::NEG_INFINITY;
        for (i, e) in self.edges.iter().enumerate() {
            if e.visits > 0 && e.mean() > high {
                choice = Some(i);
                high = e.mean();
            }
        }
        choice
    }
}

#[derive(Eq, PartialEq, Hash)]
enum Token {
    Root(usize),
    Frame(Vec<u8>),
    Menu(Vec<Vec<u8>>),
    Played(usize),
}

/// The canonical tree deliberately coalesces observations. For executing a
/// move in a real game, also require an exact seat-visible witness at every
/// intervening revision. Never store the simulator, its deck, or the opponent's view.
enum Witness {
    Once(Vec<u8>),
    Agreed(Vec<u8>),
    Ambiguous,
}

#[derive(Default)]
struct Witnesses {
    max_visits: usize,
    frames: HashMap<(usize, u64), Witness>,
    bytes: usize,
}

impl Witnesses {
    fn remember(&mut self, id: usize, v: &Observation) {
        const MAX_BYTES: usize = 8 * 1024 * 1024;
        let key = (id, v.revision);
        if let Some(prior) = self.frames.get_mut(&key) {
            // Different full states may share an abstract history. Keep the
            // normal search scores, but never execute an ambiguous branch.
            match prior {
                Witness::Once(saved) | Witness::Agreed(saved) => {
                    if serde_json::to_vec(v).is_ok_and(|current| *saved == current) {
                        *prior = Witness::Agreed(std::mem::take(saved));
                    } else {
                        *prior = Witness::Ambiguous;
                    }
                }
                Witness::Ambiguous => (),
            }
        } else if self.bytes < MAX_BYTES
            && let Ok(bytes) = serde_json::to_vec(v)
        {
            self.bytes += bytes.len();
            if self.bytes <= MAX_BYTES {
                self.frames.insert(key, Witness::Once(bytes));
            }
        }
    }

    fn matches(&self, id: usize, v: &Observation) -> bool {
        matches!(self.frames.get(&(id, v.revision)), Some(Witness::Agreed(bytes))
            if serde_json::to_vec(v).is_ok_and(|current| *bytes == current))
    }
}

#[derive(Default)]
pub struct Tree {
    // Intern prefixes with full equality checks. Hash collisions cannot
    // merge two decisions, and shared prefixes occupy memory only once.
    prefix: HashMap<(usize, Token), usize>,
    nodes: HashMap<usize, Node>,
    witnesses: Option<Witnesses>,
    bytes: usize,
}
impl Tree {
    pub fn new(max_visits: usize) -> Self {
        Self {
            witnesses: (max_visits >= 2).then(|| Witnesses {
                max_visits,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    fn follow(&mut self, from: usize, t: Token) -> Option<usize> {
        let key = (from, t);
        if let Some(&next) = self.prefix.get(&key) {
            return Some(next);
        }
        if self.prefix.len() >= 32768 || self.bytes >= 8 * 1024 * 1024 {
            return None;
        }
        self.bytes += match &key.1 {
            Token::Frame(b) => b.len(),
            Token::Menu(keys) => keys.iter().map(Vec::len).sum(),
            _ => 0,
        };
        let next = self.prefix.len() + 1;
        self.prefix.insert(key, next);
        Some(next)
    }
    pub fn plan(&mut self, root: usize, labels: &Labels, c: f64) -> Path<'_> {
        let head = self.follow(0, Token::Root(root));
        Path::new(Access::Planning(self), head, labels, c)
    }

    /// A frozen traversal can only follow existing prefixes. The immutable
    /// borrow also lets independent scoring worlds share one tree.
    pub fn frozen(&self, root: usize, labels: &Labels) -> Path<'_> {
        let head = self.prefix.get(&(0, Token::Root(root))).copied();
        Path::new(Access::Frozen(self), head, labels, 0.)
    }
}

enum Access<'a> {
    Planning(&'a mut Tree),
    Frozen(&'a Tree),
    Live(Arc<Tree>),
}
pub struct Path<'a> {
    tree: Access<'a>,
    head: Option<usize>,
    labels: Labels,
    previous: Vec<u8>,
    c: f64,
    edges: Vec<(usize, usize)>,
    pub hits: u32,
    pub choices: u32,
}

impl<'a> Path<'a> {
    fn new(tree: Access<'a>, head: Option<usize>, labels: &Labels, c: f64) -> Self {
        Self {
            tree,
            head,
            labels: labels.clone(),
            c,
            previous: vec![],
            edges: vec![],
            hits: 0,
            choices: 0,
        }
    }
    fn extend(&mut self, t: Token) {
        self.head = self.head.and_then(|id| match &mut self.tree {
            Access::Planning(tree) => tree.follow(id, t),
            Access::Frozen(tree) => tree.prefix.get(&(id, t)).copied(),
            Access::Live(tree) => tree.prefix.get(&(id, t)).copied(),
        });
    }
    pub fn backup(self, q: f64) {
        if let Access::Planning(tree) = self.tree {
            for (id, i) in self.edges {
                let n = tree.nodes.get_mut(&id).unwrap();
                n.edges[i].update(q);
                n.visits += 1;
            }
        }
    }
    fn pick(&mut self, m: &Menu) -> Option<usize> {
        if m.factored || !m.expanded && m.len() > 128 {
            self.head = None;
            return None;
        }
        let mut options: Vec<_> = m
            .actions
            .iter()
            .enumerate()
            .map(|(i, a)| self.labels.action(a).map(|key| (key, i)))
            .collect::<Option<_>>()?;
        if m.attack_all.is_some() {
            options.push((br#"{"kind":"AttackAll"}"#.to_vec(), m.actions.len()));
        }
        options.sort_unstable();
        if options.windows(2).any(|w| w[0].0 == w[1].0) {
            return None;
        }
        let (keys, ordered): (Vec<_>, Vec<_>) = options.into_iter().unzip();
        self.extend(Token::Menu(keys));
        let id = self.head?;
        if !crate::candidates::meaningful(m) {
            let j = ordered.iter().position(|&i| i == m.base)?;
            self.extend(Token::Played(j));
            self.previous.clear();
            return Some(m.base);
        }
        self.choices += 1;
        let (node, train): (&Node, bool) = match &mut self.tree {
            Access::Planning(tree) => (
                tree.nodes
                    .entry(id)
                    .or_insert_with(|| Node::new(m, &ordered)),
                true,
            ),
            Access::Frozen(tree) => (tree.nodes.get(&id)?, false),
            Access::Live(tree) => {
                let node = tree.nodes.get(&id)?;
                // Repeated samples of the same action are not a comparison.
                if node.edges.iter().filter(|e| e.visits > 0).nth(1).is_none() {
                    return None;
                }
                (node, false)
            }
        };
        let j = if let Some(edge) = node.choose(train, self.c) {
            if train {
                self.edges.push((id, edge));
            } else {
                self.hits += 1;
            }
            node.order[edge]
        } else if matches!(self.tree, Access::Live(_)) {
            return None;
        } else {
            ordered.iter().position(|&i| i == m.base)?
        };
        self.extend(Token::Played(j));
        self.previous.clear();
        Some(ordered[j])
    }
}

impl Decisions for Path<'_> {
    fn active(&self) -> bool {
        self.head.is_some()
    }
    fn observe(&mut self, v: &Observation) -> Result<()> {
        let frame = self.labels.frame(v);
        if frame != self.previous {
            self.previous = frame.clone();
            self.extend(Token::Frame(frame));
        }
        if let Some(id) = self.head {
            match &mut self.tree {
                Access::Planning(tree) => {
                    // Each earlier decision diverts at least one visit to
                    // another edge before repeating an action. Once fewer
                    // than two visits could ever reach this node, skip the
                    // extra serialization. Planning itself still continues.
                    if let Some(w) = &mut tree.witnesses
                        && self.edges.len() + 2 <= w.max_visits
                    {
                        w.remember(id, v);
                    }
                }
                Access::Live(tree)
                    if !tree.witnesses.as_ref().is_some_and(|w| w.matches(id, v)) =>
                {
                    self.head = None;
                }
                _ => {}
            }
        }
        Ok(())
    }
    fn act(&mut self, _: &Observation, m: &Menu) -> Result<usize> {
        if let Some(index) = self.pick(m) {
            Ok(index)
        } else {
            self.head = None;
            Ok(m.base)
        }
    }
}

/// A per-seat cursor through the chosen arm, independent of the live policy RNG.
/// Even a lucky prediction of private information must not authorize its reuse.
pub(crate) struct Plan {
    path: Path<'static>,
    next: u64,
    shuffles: [u32; 2],
    libraries: [usize; 2],
    draws: [u64; 2],
    visible: HashSet<u32>,
    known_hand: Vec<ObjectRef>,
    tops: [Option<ObjectRef>; 2],
    reveal: Option<u64>,
    turned_up: Option<ObjectRef>,
}

impl Plan {
    pub fn new(
        tree: Arc<Tree>,
        arm: usize,
        root: &Observation,
        shuffles: [u32; 2],
    ) -> Option<Self> {
        if tree.witnesses.as_ref()?.frames.is_empty() || !tree.nodes.values().any(|n| n.visits >= 2)
        {
            return None;
        }
        let head = *tree.prefix.get(&(0, Token::Root(arm)))?;
        Some(Self {
            path: Path::new(Access::Live(tree), Some(head), &Labels::root(root), 0.),
            next: root.revision.checked_add(1)?,
            shuffles,
            libraries: root.players.each_ref().map(|p| p.library_count),
            draws: root.players.each_ref().map(|p| p.cards_drawn_this_turn),
            visible: root.objects.iter().map(|o| o.id).collect(),
            known_hand: root.known_hand.clone(),
            tops: root.known_library_top.map(|x| x.map(|c| c.object)),
            reveal: root.last_library_reveal.as_ref().map(|r| r.sequence),
            turned_up: root.last_turned_face_up,
        })
    }

    /// Called once per revision, including opponent moves and forced choices.
    pub fn observe(&mut self, v: &Observation, shuffles: [u32; 2]) -> bool {
        if v.revision != self.next
            || self.shuffles != shuffles
            || self.libraries != v.players.each_ref().map(|p| p.library_count)
            || self.draws != v.players.each_ref().map(|p| p.cards_drawn_this_turn)
            || v.known_hand.iter().any(|r| !self.known_hand.contains(r))
            || self.tops != v.known_library_top.map(|x| x.map(|c| c.object))
            || self.reveal != v.last_library_reveal.as_ref().map(|r| r.sequence)
            || self.turned_up != v.last_turned_face_up
            || v.library_choice.is_some()
            || v.library_selection.is_some()
            || v.search_choice.is_some()
            || v.library_cast_look.is_some()
            || v.hand_library_search.is_some()
            || v.zone_search.is_some()
            || v.hand_choice.is_some()
            || !v.zone_reveals.is_empty()
            || !v.attempt_draws.is_empty()
            || v.manifest_choice.is_some()
            || v.objects
                .iter()
                .any(|o| o.token.is_none() && !self.visible.contains(&o.id))
            || v.actor != Some(v.viewer)
                && !matches!(v.decision, "priority" | "attackers" | "blockers")
        {
            return false;
        }
        self.next = self.next.saturating_add(1);
        self.path.observe(v).is_ok() && self.path.active()
    }

    pub fn pick(&mut self, m: &Menu) -> Option<usize> {
        if m.revision.checked_add(1) != Some(self.next) || !m.expanded || m.factored {
            return None;
        }
        self.path.pick(m)
    }
}
