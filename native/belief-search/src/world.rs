//! The only bridge between a forecast and the simulator. No real Game,
//! opposing deck, policy RNG, snapshot, or deal seed is accepted here.
use crate::{
    Result,
    knowledge::Knowledge,
    rng::{Rng, stream},
    sample::{Belief, Prediction},
};
use rustmage::{Card, Game, Observation, Player, Zone};
use rustmage_core::engine::{Completion, SearchPosition, SeatCompletion};

struct Own {
    main: Vec<Card>,
    hand: Vec<Card>,
    unknown: Vec<Card>,
}

impl Own {
    fn from_view(v: &Observation, main: &[Card], slots: &[Option<Card>]) -> Result<Self> {
        let mut remaining = main.to_vec();
        let mut hand = vec![];
        let mut remove = |card: Card| -> Result<()> {
            let j = remaining
                .iter()
                .position(|c| *c == card)
                .ok_or("own_inventory")?;
            remaining.swap_remove(j);
            Ok(())
        };
        for o in &v.objects {
            if o.owner != v.viewer || o.token.is_some() {
                continue;
            }
            let front = if let Some(f) = v
                .face_down_permanents
                .iter()
                .find(|f| f.object == o.reference)
            {
                f.underlying.ok_or("unknown_own_face")?
            } else {
                Game::search_front(o.card)
            };
            if o.zone == Zone::Hand {
                hand.push(front);
            }
            remove(front)?;
        }
        for &c in slots.iter().flatten() {
            remove(c)?;
        }
        let seat = &v.players[v.viewer.index()];
        if remaining.len() != slots.iter().filter(|s| s.is_none()).count()
            || seat.hand_count != hand.len()
            || seat.library_count != slots.len()
        {
            return Err("own_zone_counts".into());
        }
        Ok(Self {
            main: main.to_vec(),
            hand,
            unknown: remaining,
        })
    }
}
fn fill<T: Copy>(mut rest: Vec<T>, fixed: &[Option<T>], rng: &mut Rng) -> Result<Vec<T>> {
    rng.shuffle(&mut rest);
    let mut cards = Vec::with_capacity(fixed.len());
    for &f in fixed {
        cards.push(f.or_else(|| rest.pop()).ok_or("library_short")?);
    }
    if !rest.is_empty() {
        return Err("library_long".into());
    }
    Ok(cards)
}

pub struct Worlds<'a> {
    belief: &'a Belief,
    track: &'a Knowledge,
    view: Observation,
    root: SearchPosition,
    pub prediction: Prediction,
    own: Own,
}
impl<'a> Worlds<'a> {
    pub fn new(
        belief: &'a Belief,
        track: &'a mut Knowledge,
        v: &'a Observation,
        main: &[Card],
        root: SearchPosition,
    ) -> Result<Self> {
        track.ready(v)?;
        let own = Own::from_view(v, main, track.own_slots())?;
        let prediction = belief.forecast(
            &mut track.memory,
            &mut track.cache,
            &track.events,
            &track.evidence,
        )?;
        // Game::from_hypothesis checks the complete root observation,
        // including the menu, on every import. Retain a single copy at
        // the new game's revision rather than recomputing it per world.
        let mut view = v.clone();
        view.revision = 0;
        Ok(Self {
            belief,
            track,
            view,
            root,
            prediction,
            own,
        })
    }
    pub fn view(&self) -> &Observation {
        &self.view
    }
    pub fn build(&self, seed: u64, uniform: bool) -> Result<Game> {
        let v = &self.track.evidence;
        let guess = self.belief.draw(
            &self.prediction,
            v,
            &self.track.memory,
            &mut Rng::seeded(stream(seed, 1).into()),
            uniform,
        )?;
        let bank = &self.belief.bank;
        let main = bank.decks[guess.deck]
            .items
            .iter()
            .flat_map(|&(id, n)| std::iter::repeat_n(id, n as usize))
            .map(|id| bank.card(id))
            .collect::<Result<_>>()?;
        let mut known = vec![None; v.library];
        for &(i, id) in &v.known_library {
            if known
                .get_mut(i)
                .ok_or("unknown_offset")?
                .replace(id)
                .is_some()
            {
                return Err("duplicate_offset".into());
            }
        }
        let opponent = SeatCompletion {
            main,
            hand: guess
                .hand
                .into_iter()
                .map(|id| bank.card(id))
                .collect::<Result<_>>()?,
            library: fill(guess.rest, &known, &mut Rng::seeded(stream(seed, 2).into()))?
                .into_iter()
                .map(|id| bank.card(id))
                .collect::<Result<_>>()?,
        };
        let own = SeatCompletion {
            main: self.own.main.clone(),
            hand: self.own.hand.clone(),
            library: fill(
                self.own.unknown.clone(),
                self.track.own_slots(),
                &mut Rng::seeded(stream(seed, 3).into()),
            )?,
        };
        let seats = if self.track.viewer == Player::P0 {
            [own, opponent]
        } else {
            [opponent, own]
        };
        let concealed = guess
            .faces
            .into_iter()
            // A legitimately known face is already part of the witness.
            // Only replace unknown shells, never a disclosed identity.
            .filter(|(key, _)| v.slots.iter().any(|s| s.key == *key && s.known.is_none()))
            .map(|(key, id)| Ok((key, bank.card(id)?)))
            .collect::<Result<Vec<_>>>()?;
        Game::from_hypothesis(
            &self.root,
            Completion {
                seats,
                concealed,
                seed: stream(seed, 4),
            },
        )
    }
}
