//! Posterior over complete registered mains. Apply hard observations once,
//! before correcting the catalogue prior with the shared neural readout.
use crate::{
    Result,
    net::json,
    reader::{FAMILIES, Id, Reader, THRESHOLDS, VOCAB, Z},
};
use rustmage::{Card, Game};
use serde::Deserialize;
use std::{collections::HashMap, path::Path, sync::OnceLock};

#[derive(Deserialize)]
struct Input {
    names: Vec<String>,
    caps: Vec<usize>,
    tags: Vec<i32>,
    families: usize,
    log_prior: Vec<f64>,
    corrections: Vec<[f64; 2]>,
    decks: Vec<Vec<(Id, u16)>>,
}
pub struct Constraints<'a> {
    pub size: usize,
    pub seen: usize,
    pub known: Vec<Id>,
    pub masks: &'a [&'a [Id]],
}
pub struct Deck {
    pub items: Vec<(Id, u16)>,
    size: usize,
    tag: i32,
    log_prior: f64,
}
pub struct Bank {
    pub decks: Vec<Deck>,
    cards: Vec<Option<Card>>,
    vocab: Vec<Id>,
    pub disguise: Vec<Id>,
    offsets: Vec<usize>,
    by_size: HashMap<usize, Vec<usize>>,
    hits: Vec<Vec<usize>>,
    corrections: Vec<[f64; 2]>,
    empty: OnceLock<Background>,
}
#[derive(Default, Clone)]
pub struct Cache {
    background: Option<Background>,
}
#[derive(Clone)]
struct Background {
    size: usize,
    known: Vec<Id>,
    main: Vec<usize>,
    mass: Vec<f64>,
    family: Vec<f64>,
    marginal: Vec<f32>,
}
#[derive(Clone)]
pub struct Law {
    pub ids: Vec<usize>,
    pub p: Vec<f64>,
}

pub fn normalize(mut log: Vec<f64>) -> Result<Vec<f64>> {
    let best = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.;
    for x in &mut log {
        *x = (*x - best).exp();
        total += *x;
    }
    if !total.is_finite() || total <= 0. {
        return Err("zero_posterior".into());
    }
    for x in &mut log {
        *x /= total;
    }
    Ok(log)
}

fn choose(n: u16, k: u16) -> f64 {
    let mut y = 0.;
    for j in 0..k.min(n - k) {
        y += (f64::from(n - j) / f64::from(j + 1)).ln();
    }
    y
}
fn quantiles(ids: &[usize], mass: &[f64]) -> Law {
    const N: usize = 256;
    if ids.len() <= N {
        return Law {
            ids: ids.to_vec(),
            p: mass.to_vec(),
        };
    }
    let total = mass.iter().sum::<f64>();
    let mut out = Law {
        ids: Vec::with_capacity(N),
        p: Vec::with_capacity(N),
    };
    let mut i = 0;
    let mut sum = mass[i];
    for j in 0..N {
        let pos = total * (j as f64 + 0.5) / N as f64;
        while sum <= pos && i + 1 < ids.len() {
            i += 1;
            sum += mass[i];
        }
        if out.ids.last() != Some(&ids[i]) {
            out.ids.push(ids[i]);
            out.p.push(0.);
        }
        *out.p.last_mut().unwrap() += 1. / N as f64;
    }
    out
}

impl Bank {
    pub fn load(dir: &Path) -> Result<Self> {
        let raw: Input = json(dir.join("bank.json"))?;
        let n = raw.decks.len();
        if raw.names.len() != VOCAB
            || raw.caps.len() != VOCAB
            || raw.caps.iter().sum::<usize>() != THRESHOLDS
            || raw.families != FAMILIES
            || raw.tags.len() != n
            || raw.log_prior.len() != n
            || raw.corrections.len() < 6
        {
            return Err("invalid list bank".into());
        }
        let aliases: HashMap<_, _> = raw
            .names
            .iter()
            .enumerate()
            .skip(4)
            .map(|(i, s)| (s.as_str(), i as Id))
            .collect();
        let cards: Vec<_> = raw.names.iter().map(|name| Card::from_name(name)).collect();
        let mut vocab = vec![1; Card::catalogue().len()];
        for c in Card::catalogue() {
            let front = Game::search_front(c);
            vocab[c.index()] = aliases
                .get(c.identity())
                .or_else(|| aliases.get(c.name()))
                .or_else(|| aliases.get(front.name()))
                .copied()
                .unwrap_or(1);
        }
        let mut disguise: Vec<_> = Game::search_disguises()
            .into_iter()
            .map(|c| vocab[c.index()])
            .filter(|&k| k >= 4)
            .collect();
        disguise.sort_unstable();
        disguise.dedup();
        let mut offsets = vec![0];
        for &cap in &raw.caps {
            offsets.push(offsets.last().unwrap() + cap);
        }
        let mut by_size: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut hits = vec![Vec::new(); VOCAB];
        let mut decks = Vec::with_capacity(n);
        for (i, items) in raw.decks.into_iter().enumerate() {
            let mut size = 0;
            for &(id, count) in &items {
                let k = id as usize;
                if !(4..VOCAB).contains(&k)
                    || count == 0
                    || usize::from(count) > raw.caps[k]
                    || cards[k].is_none()
                    || hits[k].last() == Some(&i)
                {
                    return Err(format!("unsupported list {i} name {id}"));
                }
                hits[k].push(i);
                size += usize::from(count);
            }
            by_size.entry(size).or_default().push(i);
            decks.push(Deck {
                items,
                size,
                tag: raw.tags[i],
                log_prior: raw.log_prior[i],
            });
        }
        Ok(Self {
            decks,
            cards,
            vocab,
            disguise,
            offsets,
            by_size,
            hits,
            corrections: raw.corrections,
            empty: OnceLock::new(),
        })
    }
    pub fn id(&self, c: Card) -> Id {
        self.vocab[c.index()]
    }
    pub fn card(&self, k: Id) -> Result<Card> {
        self.cards
            .get(k as usize)
            .and_then(|x| *x)
            .ok_or_else(|| "unknown_card".into())
    }
    pub fn physical(&self, c: Card) -> Id {
        self.id(Game::search_front(c))
    }
    fn indices(&self, deck: usize) -> impl Iterator<Item = usize> + '_ {
        self.decks[deck].items.iter().flat_map(|&(c, q)| {
            let start = self.offsets[c as usize];
            start..start + usize::from(q)
        })
    }
    fn background(&self, size: usize, known: Vec<Id>) -> Result<Background> {
        let mut subset = self.by_size.get(&size).ok_or("unknown_deck_size")?;
        let mut counts = Vec::<(Id, u16)>::new();
        for &id in &known {
            if id < 4 || id as usize >= VOCAB {
                return Err("unknown_identity".into());
            }
            if let Some((c, q)) = counts.last_mut()
                && *c == id
            {
                *q += 1;
            } else {
                counts.push((id, 1));
                let h = &self.hits[id as usize];
                if h.len() < subset.len() {
                    subset = h;
                }
            }
        }
        counts.sort_unstable_by_key(|&(c, _)| self.hits[c as usize].len());
        let mut main = Vec::with_capacity(subset.len());
        let mut log = Vec::with_capacity(subset.len());
        'list: for &d in subset {
            let deck = &self.decks[d];
            if deck.size != size {
                continue;
            }
            let mut weight = deck.log_prior;
            for &(id, k) in &counts {
                let Some(&(_, n)) = deck.items.iter().find(|&&(c, _)| c == id) else {
                    continue 'list;
                };
                if n < k {
                    continue 'list;
                }
                weight += choose(n, k);
            }
            main.push(d);
            log.push(weight);
        }
        if main.is_empty() {
            return Err("no_compatible_list".into());
        }
        let mass = normalize(log)?;
        let mut family = vec![0.; FAMILIES];
        let mut prob = vec![0f64; THRESHOLDS];
        for (&j, &v) in main.iter().zip(&mass) {
            let tag = self.decks[j].tag;
            if tag >= 0 {
                family[tag as usize] += v;
            }
            for k in self.indices(j) {
                prob[k] += v;
            }
        }
        let total = family.iter().sum::<f64>();
        for x in &mut family {
            *x = if total > 0. {
                *x / total
            } else {
                1. / FAMILIES as f64
            };
        }
        for (id, k) in counts {
            let offset = self.offsets[id as usize];
            prob[offset..offset + usize::from(k)].fill(0.);
        }
        Ok(Background {
            size,
            known,
            main,
            mass,
            family,
            marginal: prob.into_iter().map(|f| f as f32).collect(),
        })
    }

    fn coherent(&self, mut prob: Vec<f32>, b: &Background) -> Result<Vec<f32>> {
        let mut at = 0;
        for k in 4..VOCAB {
            let start = at;
            while b.known.get(at) == Some(&(k as Id)) {
                at += 1;
            }
            let offset = self.offsets[k];
            prob[offset..offset + at - start].fill(0.);
            let tail = &mut prob[offset + at - start..self.offsets[k + 1]];
            if tail.len() > 1 {
                tail.sort_unstable_by(|x, y| y.total_cmp(x));
            }
        }
        let need = (b.size - b.known.len()) as f64;
        if need == 0. {
            prob.fill(0.);
            return Ok(prob);
        }
        for _ in 0..6 {
            let mut total = 0.;
            let mut square = 0.;
            for &v in &prob {
                total += f64::from(v);
                square += f64::from(v * v);
            }
            if (need - total).abs() < 0.0001 {
                return Ok(prob);
            }
            let m = ((need - total) / (total - square).max(1e-5))
                .clamp(-4., 4.)
                .exp() as f32;
            for v in &mut prob {
                *v = (*v * (m / (1. + (m - 1.) * *v))).clamp(0., 1.);
            }
        }
        if (prob.iter().map(|&v| f64::from(v)).sum::<f64>() - need).abs() > 0.003 {
            let (mut lo, mut hi) = (-45f64, 45f64);
            let mut fix = vec![0f32; THRESHOLDS];
            for _ in 0..56 {
                let z = (lo + hi) * 0.5;
                let m = (-z).exp();
                let mut total = 0.;
                for (to, &v) in fix.iter_mut().zip(&prob) {
                    let a = f64::from(v);
                    let x = a / (a + (1. - a) * m);
                    total += x;
                    *to = x as f32;
                }
                if (total - need).abs() < 1e-5 {
                    return Ok(fix);
                }
                if total > need { hi = z } else { lo = z }
            }
            return Err("inventory_projection_failed".into());
        }
        Ok(prob)
    }

    pub fn predict(
        &self,
        reader: &Reader,
        z: &Z,
        cache: &mut Cache,
        constraints: Constraints<'_>,
    ) -> Result<Law> {
        let Constraints {
            size,
            seen,
            mut known,
            masks,
        } = constraints;
        known.sort_unstable();
        let b = if size == 60 && known.is_empty() {
            if self.empty.get().is_none() {
                let _ = self.empty.set(self.background(60, vec![])?);
            }
            self.empty.get().unwrap()
        } else {
            if cache
                .background
                .as_ref()
                .is_none_or(|b| b.size != size || b.known != known)
            {
                cache.background = Some(self.background(size, known)?);
            }
            cache.background.as_ref().unwrap()
        };
        let mut candidates = if masks.is_empty() {
            quantiles(&b.main, &b.mass)
        } else {
            let mut ids = Vec::new();
            let mut weights = Vec::new();
            for (&idx, &p) in b.main.iter().zip(&b.mass) {
                if feasible(&self.pool(idx, &b.known)?, masks) {
                    ids.push(idx);
                    weights.push(p);
                }
            }
            if ids.is_empty() {
                return Err("no_legal_face".into());
            }
            let total = weights.iter().sum::<f64>();
            for v in &mut weights {
                *v /= total;
            }
            quantiles(&ids, &weights)
        };
        if candidates.ids.len() == 1 {
            return Ok(candidates);
        }
        let [wc, wf] = self.corrections[[1, 2, 3, 6, 10].partition_point(|&n| n <= seen)];
        // A zero calibration coefficient is exact. Avoid the large copy head
        // and its projection entirely when no term in the sampler uses it.
        let copies = if wc > 0. {
            Some(self.coherent(reader.copies(z), b)?)
        } else {
            None
        };
        let family = if wf > 0. { reader.families(z) } else { vec![] };
        for (&id, p) in candidates.ids.iter().zip(&mut candidates.p) {
            let mut log = p.ln();
            if let Some(q) = &copies {
                log += wc
                    * self
                        .indices(id)
                        .map(|j| f64::from(q[j] - b.marginal[j]))
                        .sum::<f64>();
            }
            let tag = self.decks[id].tag;
            if wf > 0. && tag >= 0 {
                let j = tag as usize;
                log += wf * ((family[j] + 1e-7).ln() - (b.family[j] + 1e-7).ln()).clamp(-5., 5.);
            }
            *p = log;
        }
        candidates.p = normalize(candidates.p)?;
        Ok(candidates)
    }
    pub fn pool(&self, deck: usize, known: &[Id]) -> Result<Vec<(Id, u16)>> {
        let mut pool = self.decks[deck].items.clone();
        for &card in known {
            let (_, n) = pool
                .iter_mut()
                .find(|(c, n)| *c == card && *n > 0)
                .ok_or("missing_known_copy")?;
            *n -= 1;
        }
        Ok(pool)
    }
}

/// Augmenting paths on physical copies. Greedy acceptance of an arbitrary
/// legal card can leave a rarer remaining slot with no valid assignment.
pub fn feasible(pool: &[(Id, u16)], masks: &[&[Id]]) -> bool {
    if masks.is_empty() {
        return true;
    }
    let mut owners = vec![None; pool.iter().map(|&(_, n)| n as usize).sum()];
    fn visit(
        i: usize,
        pool: &[(Id, u16)],
        masks: &[&[Id]],
        owners: &mut [Option<usize>],
        seen: &mut [bool],
    ) -> bool {
        let mut k = 0;
        for &(id, n) in pool {
            let end = k + n as usize;
            if masks[i].contains(&id) {
                for j in k..end {
                    if seen[j] {
                        continue;
                    }
                    seen[j] = true;
                    if owners[j].is_none_or(|prev| visit(prev, pool, masks, owners, seen)) {
                        owners[j] = Some(i);
                        return true;
                    }
                }
            }
            k = end;
        }
        false
    }
    (0..masks.len()).all(|i| {
        let mut seen = vec![false; owners.len()];
        visit(i, pool, masks, &mut owners, &mut seen)
    })
}
