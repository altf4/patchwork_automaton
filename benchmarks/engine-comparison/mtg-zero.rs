mod common;
use common::*;
use engine::{Game,GameSpec,Choice,DecisionKind as K,Target};
use engine::db::CardDb;

fn game(db:&'static CardDb,seed:u64,trace:bool)->GameRecord {
    let mut rng=engine::rng::Rng::new(seed);
    let mut decks:[Vec<u16>;2]=Default::default();
    let first=(seed%2) as usize;
    for p in [first,1-first] {
        let mut permutation:Vec<_>=(0..60).collect();rng.shuffle(&mut permutation);
        let mut desired=draw_order(seed,p);desired.reverse();
        decks[p]=invert_order(&desired,&permutation).iter().map(|&i|db.expect_id(NAMES[i]).unwrap()).collect();
    }
    let spec=GameSpec{chooser:Some(first as u8),max_turns:65535,..Default::default()};
    let mut g=Game::new(db,spec,[&decks[0],&decks[1]],seed).unwrap();
    let mut row=record(seed);let mut chance=vec![];let mut legal=vec![];
    while !g.is_over() {
        for p in 0..2 {if row.opening_hands[p].is_empty() && g.hand_sorted(p as u8).len()==7 {
            row.opening_hands[p]=check_hand(seed,p,g.hand_sorted(p as u8).iter().map(|&c|g.name(c).to_owned()).collect());
        }}
        assert!(row.decisions<10000,"nonterminal seed={seed}");
        let d=g.pending_decision().unwrap();let p=d.player;
        std::hint::black_box(g.view_of(p));g.legal_actions(&mut legal);
        let main=g.turn().active==p && g.turn().step.is_main() && g.stack().is_empty();
        let o=d.options.iter().enumerate().max_by_key(|(i,o)|{
            let score=match (d.kind,o.choice) {
                (K::PlayDraw,Choice::Target(Target::Player(q))) if q==first as u8=>1000,
                (K::Priority,Choice::Play(_))=>900,
                (K::Priority,Choice::Cast(c)) if main=>cast_score(g.name(c)),
                (K::Target,Choice::Target(Target::Player(q))) if q==1-p=>1000,
                (K::PayMana,Choice::Card(_))|(K::PayMana,Choice::Ability(..))=>100,
                (K::DeclareAttackers,Choice::Card(_))=>100,
                (K::Discard,Choice::Card(c))=>100+discard_score(g.name(c)),
                (K::ChooseMana|K::ChooseCost|K::PayPool,Choice::Number(_))=>100,
                (_,Choice::Pass)=>0,
                _=>-1000,
            };(score,std::cmp::Reverse(*i))
        }).unwrap().1;
        let label=match(d.kind,o.choice) {
            (K::Priority,Choice::Play(c))=>Some(format!("land:{}",g.name(c))),
            (K::Priority,Choice::Cast(c))=>Some(format!("cast:{}",g.name(c))),
            (K::DeclareAttackers,Choice::Card(c))=>Some(format!("attack:{}",g.name(c))),
            (K::Discard,Choice::Card(c))=>Some(format!("discard:{}",g.name(c))),
            _=>None,
        };
        if let Some(label)=label {event(&mut row,trace,g.turn().number,p as usize,label);}
        let action=o.action;chance.clear();g.apply(action,&mut chance).unwrap();row.decisions+=1;
    }
    let result=g.outcome().unwrap();assert_ne!(result.reason,engine::game::EndReason::TurnLimit);
    row.winner=result.winner.map(|p|p as usize);row.turn=g.turn().number;row.life=[g.life(0) as i64,g.life(1) as i64];row
}
fn main(){
    let doc=card_ir::load_document(include_str!("cards.json")).unwrap();
    let db=CardDb::from_document(&doc).leak();
    run("mtg-zero",|seed,trace|game(db,seed,trace));
}
