mod common;
use common::*;
use rustmage::{Action, Card, Config, DeckRules, Game, Observation, Outcome, Player, Step, Target, Zone};

fn name(o:&Observation,id:u32)->&str { o.objects.iter().find(|x|x.id==id).unwrap().card.name() }
fn choose(o:&Observation)->Action {
    let actor=o.actor.unwrap();
    let main=actor==o.active && matches!(o.step,Step::Main1|Step::Main2) && o.stack.is_empty();
    let paying=o.announcing.is_some();
    o.actions.iter().enumerate().max_by_key(|(i,a)| {
        let score=match a {
            Action::Keep|Action::FinishOpeningHand=>1000,
            Action::PlayLand{..}=>900,
            Action::AnnounceCast{card}|Action::BeginCast{card,..} if main=>cast_score(name(o,*card)),
            Action::Cast{card,target,..} if main && target.is_none_or(|t|t==Target::Player(actor.other()))=>cast_score(name(o,*card)),
            Action::ChooseTarget{target:Target::Player(p)} if *p==actor.other()=>800,
            Action::PayCosts{..}|Action::FinishTargets=>700,
            Action::TapMana{..} if paying=>600,
            Action::Attack{..}=>500,
            Action::FinishAttackers|Action::FinishBlockers=>100,
            Action::Discard{card}=>100+discard_score(name(o,*card)),
            Action::Pass=>0,
            _=>-1000,
        }; (score, std::cmp::Reverse(*i))
    }).map(|(_,a)|a.clone()).expect("legal action")
}
fn game(seed:u64,trace:bool)->GameRecord {
    let mut rng=SplitMix(seed);
    let decks=std::array::from_fn(|seat| {
        let mut permutation:Vec<_>=(0..60).collect(); rng.shuffle(&mut permutation); permutation.reverse();
        invert_order(&draw_order(seed,seat),&permutation).into_iter().map(|i|Card::from_name(NAMES[i]).unwrap()).collect()
    });
    let mut g=Game::new(Config{decks,seed,starting_player:if seed%2==0 {Player::P0}else{Player::P1},deck_rules:DeckRules::Freeform}).unwrap();
    let mut row=record(seed);
    for (seat,p) in [Player::P0,Player::P1].into_iter().enumerate() {
        let o=g.observe(p);
        row.opening_hands[seat]=check_hand(seed,seat,o.objects.iter().filter(|x|x.controller==p&&x.zone==Zone::Hand).map(|x|x.card.name().to_owned()).collect());
    }
    while g.outcome().is_none() {
        assert!(row.decisions<10000,"nonterminal seed={seed}");
        let actor=g.actor().unwrap(); let o=g.observe(actor); let a=choose(&o);
        let label=match &a {
            Action::PlayLand{card}=>Some(format!("land:{}",name(&o,*card))),
            Action::AnnounceCast{card}|Action::Cast{card,..}|Action::BeginCast{card,..}=>Some(format!("cast:{}",name(&o,*card))),
            Action::Attack{card}=>Some(format!("attack:{}",name(&o,*card))),
            Action::Discard{card}=>Some(format!("discard:{}",name(&o,*card))),
            _=>None,
        };
        if let Some(label)=label {event(&mut row,trace,o.turn,actor.index(),label);}
        g.apply(actor,a).unwrap(); row.decisions+=1;
    }
    let final_view=g.observe(Player::P0);
    row.turn=final_view.turn; row.life=final_view.players.map(|p|p.life as i64);
    row.winner=match g.outcome().unwrap(){Outcome::Winner(p)=>Some(p.index()),Outcome::Draw=>None}; row
}
fn main(){run("rustmage",game)}
