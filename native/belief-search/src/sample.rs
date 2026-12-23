//! Complete hidden zones without replacement. The caller supplies public
//! evidence, our own registered main and facts our player actually learned.
use crate::{
    Result,
    bank::{self, Bank, Cache, Law},
    net::add,
    reader::{Event, Id, Memory, Object, Reader, Z},
    rng::Rng,
};
use rustmage::ObjectRef;

// A face-down exile marker is public. Its physical object reference may be private.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotKey {
    Permanent(ObjectRef),
    Exile(u64),
}

#[derive(Clone, Debug)]
pub struct Slot {
    pub key: SlotKey,
    pub kind: usize,
    pub origin: usize,
    pub known: Option<Id>,
    pub disguise: bool,
}
#[derive(Clone, Default)]
pub struct Evidence {
    pub board: Vec<Object>,
    pub shown: Vec<Id>,
    pub known_hand: Vec<Id>,
    pub known_library: Vec<(usize, Id)>,
    pub slots: Vec<Slot>,
    pub hand: usize,
    pub library: usize,
}
impl Evidence {
    pub fn size(&self) -> usize {
        self.shown.len() + self.hand + self.library + self.slots.len()
    }
    fn reserve(&self) -> Vec<Id> {
        self.shown
            .iter()
            .chain(&self.known_hand)
            .copied()
            .chain(self.known_library.iter().map(|x| x.1))
            .chain(self.slots.iter().filter_map(|o| o.known))
            .collect()
    }
}
pub struct Prediction {
    pub z: Z,
    pub law: Law,
    known: Vec<Id>,
    order: Vec<usize>,
}
pub struct Allocation {
    pub deck: usize,
    pub hand: Vec<Id>,
    pub faces: Vec<(SlotKey, Id)>,
    pub rest: Vec<Id>,
}
pub struct Belief {
    pub bank: Bank,
    pub net: Reader,
}

impl Belief {
    pub fn load(dir: &std::path::Path, w: &mut crate::net::Weights) -> Result<Self> {
        let bank = Bank::load(dir)?;
        let net = Reader::load(w)?;
        if bank.decks.len() != net.lists.len() {
            return Err("bank and neural list count differ".into());
        }
        Ok(Self { bank, net })
    }

    pub fn forecast(
        &self,
        memory: &mut Memory,
        cache: &mut Cache,
        events: &[Event],
        v: &Evidence,
    ) -> Result<Prediction> {
        if v.hand < v.known_hand.len()
            || v.library < v.known_library.len()
            || v.known_library
                .iter()
                .any(|(offset, _)| *offset >= v.library)
            || v.slots.iter().any(|o| o.origin >= events.len())
        {
            return Err("unsupported_slot_inventory".into());
        }
        let known = v.reserve();
        if known
            .iter()
            .any(|&id| id < 4 || id as usize >= crate::reader::VOCAB)
        {
            return Err("unknown_identity".into());
        }
        let z = self
            .net
            .read(memory, events, &v.board, v.size(), &v.shown)?;
        let mut order: Vec<_> = (0..v.slots.len())
            .filter(|&i| v.slots[i].known.is_none())
            .collect();
        order.sort_by_key(|&i| !v.slots[i].disguise);
        let masks: Vec<_> = order
            .iter()
            .filter(|&&i| v.slots[i].disguise)
            .map(|_| self.bank.disguise.as_slice())
            .collect();
        let law = self.bank.predict(
            &self.net,
            &z,
            cache,
            bank::Constraints {
                size: v.size(),
                seen: v.shown.len(),
                known: known.clone(),
                masks: &masks,
            },
        )?;
        Ok(Prediction {
            z,
            law,
            known,
            order,
        })
    }
    pub fn draw(
        &self,
        p: &Prediction,
        v: &Evidence,
        m: &Memory,
        rng: &mut Rng,
        uniform: bool,
    ) -> Result<Allocation> {
        let deck = p.law.ids[rng.choose(&p.law.p)];
        let mut pool = self.bank.pool(deck, &p.known)?;
        let mut hand = v.known_hand.clone();
        let mut faces = Vec::with_capacity(v.slots.len());
        let ctx = if uniform {
            [0.; 128]
        } else {
            self.net.context(&p.z, deck)
        };
        let mut prefix = [0.; 64];
        for &id in &hand {
            add(&mut prefix, &self.net.cards[id as usize], 1.);
        }
        for slot in &v.slots {
            if let Some(id) = slot.known {
                add(&mut prefix, &self.net.cards[id as usize], 1.);
                faces.push((slot.key, id));
            }
        }
        let steps = p.order.len() + v.hand - hand.len();
        let mut logits = Vec::with_capacity(pool.len());
        for i in 0..steps {
            let slot = p.order.get(i).map(|&j| &v.slots[j]);
            let query = if uniform {
                [0.; 64]
            } else {
                self.net.query(
                    &ctx,
                    slot.map_or(1, |s| s.kind),
                    &prefix,
                    faces.len() + hand.len(),
                    slot.map(|s| &m.history[s.origin]),
                )
            };
            let masked = slot.is_some_and(|s| s.disguise);
            let rest: Vec<_> = if masked {
                p.order[i + 1..]
                    .iter()
                    .filter(|&&j| v.slots[j].disguise)
                    .map(|_| self.bank.disguise.as_slice())
                    .collect()
            } else {
                vec![]
            };
            logits.clear();
            for j in 0..pool.len() {
                let (id, n) = pool[j];
                let mut ok = n > 0 && (!masked || self.bank.disguise.binary_search(&id).is_ok());
                if ok && !rest.is_empty() {
                    pool[j].1 -= 1;
                    ok = bank::feasible(&pool, &rest);
                    pool[j].1 += 1;
                }
                let score = if ok {
                    f64::from(n).ln()
                        + if uniform {
                            0.
                        } else {
                            f64::from(self.net.score(&query, id))
                        }
                } else {
                    f64::NEG_INFINITY
                };
                logits.push(score);
            }
            logits = bank::normalize(logits)?;
            let j = rng.choose(&logits);
            let (id, n) = pool[j];
            if n == 0 || logits[j] <= 0. {
                return Err("infeasible_slot".into());
            }
            pool[j].1 -= 1;
            add(&mut prefix, &self.net.cards[id as usize], 1.);
            if let Some(s) = slot {
                faces.push((s.key, id));
            } else {
                hand.push(id);
            }
        }
        let rest: Vec<_> = pool
            .iter()
            .flat_map(|&(id, n)| std::iter::repeat_n(id, n as usize))
            .collect();
        if hand.len() != v.hand
            || faces.len() != v.slots.len()
            || rest.len() + v.known_library.len() != v.library
        {
            return Err("conservation".into());
        }
        Ok(Allocation {
            deck,
            hand,
            faces,
            rest,
        })
    }
}
