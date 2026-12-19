mod common;
use common::*;
use forge_engine::*;
use std::sync::Arc;

fn name(g:&GameState,c:CardId)->&str{g.card(c).def.name()}
// This engine has no native private-view API. Materialize the complete visible
// state needed by this fixture, without opponent hand or library identities.
fn observe(g:&GameState,p:PlayerId){
    let cards:Vec<_>=g.live_cards().filter(|&c|{
        let o=g.card(c);o.zone!=Some(Zone::Library) && (o.zone!=Some(Zone::Hand)||o.owner==p)
    }).map(|c|(g.card(c).clone(),g.chars(c))).collect();
    let players:Vec<_>=g.players.iter().map(|p|(p.id,p.life,p.poison,p.hand.len(),p.library.len(),p.mana_pool.clone(),p.lands_played_this_turn,p.lost.clone())).collect();
    std::hint::black_box((cards,players,g.turn,g.step,g.active,g.stack.clone(),g.combat.clone(),g.effects.clone()));
}
fn choose(g:&GameState,d:&Decision)->Choice{
    let p=d.player();let other=Target::Player(PlayerId(1-p.0));
    match d {
        Decision::Mulligan{..}=>Choice::Keep,
        Decision::Priority{actions,..}=>Choice::Action(*actions.iter().enumerate().max_by_key(|(i,a)|{
            let score=match a {
                Action::PlayLand(_)=>900,
                Action::Cast(c) if g.active==p && g.step.is_main() && g.stack.is_empty()=>cast_score(name(g,*c)),
                Action::Pass=>0,_=>-1000,
            };(score,std::cmp::Reverse(*i))
        }).unwrap().1),
        Decision::ChooseTargets{candidates,..}=>{assert!(candidates.contains(&other));Choice::Targets(vec![other])},
        Decision::PayMana{options,..}=>{assert!(options.contains(&PayAction::AutoPay));Choice::Pay(PayAction::AutoPay)},
        Decision::DeclareAttackers{candidates,..}=>Choice::Attackers(candidates.iter().map(|&c|(c,other)).collect()),
        Decision::DeclareBlockers{..}=>Choice::Blocks(vec![]),
        Decision::ChooseCards{reason:forge_engine::decision::CardChoiceReason::DiscardToHandSize,options,min,..}=>{
            let mut v=options.clone();v.sort_by_key(|&c|std::cmp::Reverse(discard_score(name(g,c))));v.truncate(*min as usize);Choice::Cards(v)
        },
        x=>panic!("unexpected decision {x:?}"),
    }
}
fn game(db:&[Arc<CardDefinition>],seed:u64,trace:bool)->GameRecord{
    let first=(seed%2) as usize;let mut rng=forge_engine::rng::Rng::new(seed);let mut decks:[Vec<Arc<CardDefinition>>;2]=Default::default();
    for p in [first,1-first] {
        let mut perm:Vec<_>=(0..60).collect();rng.shuffle(&mut perm);
        let mut desired=draw_order(seed,p);desired.reverse();
        decks[p]=invert_order(&desired,&perm).iter().map(|&i|db[i].clone()).collect();
    }
    let s=GameState::new(GameRules::default(),decks.into_iter().enumerate().map(|(p,d)|(p.to_string(),d)).collect(),seed,Some(PlayerId(first as u8)));
    let mut e=Engine::new(s);let mut status=e.advance();let mut row=record(seed);
    for p in 0..2 {row.opening_hands[p]=check_hand(seed,p,e.state().players[p].hand.iter().map(|&c|name(e.state(),c).to_owned()).collect());}
    while let Status::NeedsDecision(d)=status {
        assert!(row.decisions<10000,"nonterminal seed={seed}");
        let g=e.state();let p=d.player();observe(g,p);let a=choose(g,&d);
        let mut labels=match &a {
            Choice::Action(Action::PlayLand(c))=>vec![format!("land:{}",name(g,*c))],
            Choice::Action(Action::Cast(c))=>vec![format!("cast:{}",name(g,*c))],
            Choice::Attackers(v)=>v.iter().map(|(c,_)|format!("attack:{}",name(g,*c))).collect(),
            Choice::Cards(v)=>v.iter().map(|c|format!("discard:{}",name(g,*c))).collect(),_=>vec![],
        };labels.sort();for label in labels{event(&mut row,trace,g.turn,p.0 as usize,label);}
        status=e.submit(a).unwrap();row.decisions+=1;
    }
    let Status::GameOver(winner)=status else{unreachable!()};row.winner=winner.map(|p|p.0 as usize);
    row.turn=e.state().turn;row.life=[e.state().players[0].life as i64,e.state().players[1].life as i64];row
}
fn main(){
    let reg=forge_types::TypeRegistry::default();
    let db:Vec<_>=[include_str!("mountain.txt"),include_str!("lightning_bolt.txt"),include_str!("goblin_piker.txt"),include_str!("hill_giant.txt")].iter().map(|s|{
        let def=CardDefinition::compile(forge_script::CardScript::parse(s,&reg).unwrap());assert!(def.is_supported(),"{:?}",def.unsupported);Arc::new(def)
    }).collect();run("forge-rules-rs",|seed,trace|game(&db,seed,trace));
}
