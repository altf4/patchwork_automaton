mod common;
use common::*;
use kiln_engine::*;
use kiln_types::PlayerId;
use std::sync::Arc;
fn game(pool:&Arc<CardPool>,seed:u64,trace:bool)->GameRecord{
    let mut rng=kiln_engine::rng::GameRng::new(seed);
    let decks=(0..2).map(|p|{
        let mut perm:Vec<_>=(0..60).collect();rng.shuffle(&mut perm);
        let mut desired=draw_order(seed,p);desired.reverse();
        invert_order(&desired,&perm).iter().map(|&i|pool.by_name(NAMES[i]).unwrap()).collect()
    }).collect();
    let setup=GameSetup{rules:GameRules{turn_limit:None,log_events:false,..Default::default()},decks,seed,first_player:Some(PlayerId((seed%2) as u8)),commanders:vec![]};
    let mut g=Game::new(pool.clone(),&setup).unwrap();let mut row=record(seed);
    for p in 0..2{row.opening_hands[p]=check_hand(seed,p,g.view(PlayerId(p as u8)).hand().iter().map(|&c|g.object_name(c).unwrap().to_owned()).collect());}
    while !g.is_over(){
        assert!(row.decisions<10000,"nonterminal seed={seed}");
        let d=g.pending().unwrap();let p=d.player;
        let view=g.view(p);std::hint::black_box(view.snapshot());
        let name=|c|g.object_name(c).unwrap();
        let (option,label)=match &d.kind {
            DecisionKind::Mulligan{..}=>(0,None),
            DecisionKind::Priority{actions}=>{
                let i=actions.iter().enumerate().max_by_key(|(i,a)|{
                    let score=match a{
                        Action::PlayLand(_)=>900,
                        Action::Cast(c) if g.turn().active==p && g.turn().step.is_main() && view.stack().is_empty()=>cast_score(name(*c)),
                        Action::Pass=>0,_=>-1000,
                    };(score,std::cmp::Reverse(*i))
                }).unwrap().0;
                let label=match actions[i]{Action::PlayLand(c)=>Some(format!("land:{}",name(c))),Action::Cast(c)=>Some(format!("cast:{}",name(c))),_=>None};(i,label)
            },
            DecisionKind::ChooseTarget{targets,..}=>(targets.iter().position(|t|*t==Some(Target::Player(PlayerId(1-p.0)))).unwrap(),None),
            DecisionKind::PayMana{plans,..}=>{assert!(!plans.is_empty());(0,None)},
            DecisionKind::DeclareAttacker{creature,targets,..}=>(targets.iter().position(|t|*t==Some(PlayerId(1-p.0))).unwrap(),Some(format!("attack:{}",name(*creature)))),
            DecisionKind::DeclareBlocker{..}=>(0,None),
            DecisionKind::AssignDamage{recipients,..}=>(recipients.iter().position(|r|*r==DamageRecipient::Player(PlayerId(1-p.0))).unwrap(),None),
            DecisionKind::Discard{cards,..}=>{
                let i=cards.iter().enumerate().max_by_key(|(i,c)|(discard_score(name(**c)),std::cmp::Reverse(*i))).unwrap().0;
                (i,Some(format!("discard:{}",name(cards[i]))))
            },
            x=>panic!("unexpected decision {x:?}"),
        };
        if let Some(label)=label{event(&mut row,trace,g.turn().number,p.0 as usize,label);}
        g.apply_option(option as u32).unwrap();row.decisions+=1;
    }
    row.winner=match g.result().unwrap(){GameResult::Win{player,..}=>Some(player.0 as usize),GameResult::Draw{..}=>None,x=>panic!("aborted {x:?}")};
    row.turn=g.turn().number;row.life=[g.player_state(PlayerId(0)).life,g.player_state(PlayerId(1)).life];row
}
fn main(){
    let mut pool=CardPool::new();
    // Card characteristics supplied through the public definition constructor.
    // Bolt's effect is the shipped cards/defs/lightning-bolt.yaml, as JSON IR.
    let bolt:ir::FaceIr=serde_json::from_str(r#"{"abilities":[{"spell":{"targets":[{"what":"any"}],"effect":{"deal_damage":{"to":{"target":0},"amount":3}}}}]}"#).unwrap();
    for (name,cost,types,pt,abilities) in [
        ("Mountain",None,"Basic Land — Mountain",None,vec![]),
        ("Lightning Bolt",Some("{R}"),"Instant",None,bolt.abilities),
        ("Goblin Piker",Some("{1}{R}"),"Creature — Goblin Warrior",Some((2,1)),vec![]),
        ("Hill Giant",Some("{3}{R}"),"Creature — Giant",Some((3,3)),vec![]),
    ]{pool.add(CardDef::new(kiln_engine::card::synthetic(name,cost,types,pt),abilities).unwrap());}
    let pool=Arc::new(pool);run("kiln",|seed,trace|game(&pool,seed,trace));
}
