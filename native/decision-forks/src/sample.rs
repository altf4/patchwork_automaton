//! A prior for unshuffled draws with no dependence on the original deal.
//! RustMage independently checks every observation and own action on replay.

use rustmage::{Card, Hypothesis, OBSERVATION_SCHEMA, Player, SearchPosition};
use serde::Deserialize;

#[derive(Deserialize)]
struct View {
    schema: u32,
    viewer: Player,
    objects: Vec<Object>,
}

#[derive(Deserialize)]
struct Object {
    owner: Player,
    id: usize,
    card: Card,
}

struct Inventory {
    seen: Vec<Option<Card>>,
    order: Vec<usize>,
    remaining: Vec<Card>,
}

impl Inventory {
    fn new(main: &[Card]) -> Self {
        let mut remaining = main.to_vec();
        // A deck prior is a multiset. Never depend on its registration order.
        remaining.sort_unstable_by_key(|card| card.index());
        Self {
            seen: vec![None; main.len()],
            order: Vec::new(),
            remaining,
        }
    }

    fn observe(&mut self, slot: usize, card: Card) -> Result<(), String> {
        let Some(entry @ None) = self.seen.get_mut(slot) else {
            // Tokens, admitted cards and already seen objects have no new main slot.
            return Ok(());
        };
        let physical = card
            .inset_parent()
            .or_else(|| card.room_parent())
            .or_else(|| card.split_parent())
            .unwrap_or_else(|| card.front_face());
        let i = self
            .remaining
            .iter()
            .position(|&c| c == physical)
            .ok_or("first visible card is absent from the remaining prior")?;
        *entry = Some(self.remaining.swap_remove(i));
        self.order.push(slot);
        Ok(())
    }

    fn sample(&self, stream: &mut Stream) -> (Vec<Card>, Vec<usize>) {
        let mut hidden = self.remaining.clone();
        stream.shuffle(&mut hidden);
        let mut order = Vec::with_capacity(self.seen.len());
        let deck = self
            .seen
            .iter()
            .enumerate()
            .map(|(slot, &card)| {
                card.unwrap_or_else(|| {
                    order.push(slot);
                    hidden
                        .pop()
                        .expect("one remaining card per unseen main slot")
                })
            })
            .collect();
        stream.shuffle(&mut order);
        // Bottom to top. For ordinary draws, first sight orders the viewer's
        // draws. For the opponent, propose the earliest possible draw of each
        // exposed card. The observation check decides whether this is feasible.
        order.extend(self.order.iter().rev().copied());
        (deck, order)
    }
}

/// Parse the actor's evidence once, then sample independent completions.
/// Supply a public or hypothesized opposing list, never a private registration.
pub struct Sampler([Inventory; 2]);

impl Sampler {
    pub fn new(position: &SearchPosition, opponent_prior: &[Card]) -> Result<Self, String> {
        let viewer = position.viewer();
        let sizes = position.deck_sizes();
        if opponent_prior.len() != sizes[viewer.other().index()] {
            return Err("opponent prior has the wrong deck size".into());
        }
        let mut decks = [Player::P0, Player::P1].map(|p| {
            Inventory::new(if p == viewer {
                position.main()
            } else {
                opponent_prior
            })
        });
        for frame in position.frames() {
            let view: View =
                serde_json::from_slice(frame.observation()).map_err(|e| e.to_string())?;
            if view.schema != OBSERVATION_SCHEMA || view.viewer != viewer {
                return Err("incompatible evidence".into());
            }
            for object in view.objects {
                // Physical IDs are allocated P0 mains, P1 mains, then new objects.
                let i = object.owner.index();
                let offset = if i == 0 { 0 } else { sizes[0] };
                if let Some(slot) = object.id.checked_sub(offset) {
                    decks[i].observe(slot, object.card)?;
                }
            }
        }
        Ok(Self(decks))
    }

    /// The first seed inside a hypothesis drives historical chance. The
    /// returned second seed drives future events after successful import.
    pub fn propose(&self, seed: u64) -> (Hypothesis, u64) {
        let mut rng = Stream(seed);
        let [(a, left), (b, right)] = self.0.each_ref().map(|d| d.sample(&mut rng));
        let history = Hypothesis::new([a, b], rng.next(), vec![])
            .with_opening_order([left, right])
            .infer_opponent_actions();
        (history, rng.next())
    }
}

// SplitMix64 for deterministic independent proposals.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = (u128::from(self.next()) * (i + 1) as u128 >> 64) as usize;
            values.swap(i, j);
        }
    }
}
