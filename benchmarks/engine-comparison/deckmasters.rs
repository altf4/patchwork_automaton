mod common;
use common::*;
use deckmaste_engine::*;
use deckmaste_card::{Card,CardFace};
use deckmaste_core::{PhaseStep,StatValue,Subtype,Type};
use deckmaste_plugin::plugin::Plugin;
use rand::{SeedableRng,seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::{sync::Arc,path::Path};
fn face(g:&GameState,id:ObjectId)->&CardFace{match g.def(id){Card::Normal(f)|Card::TwoFaced{front:f,..}=>f}}
fn name(g:&GameState,id:ObjectId)->&str{&face(g,id).name}
fn observe(g:&GameState,p:PlayerId){
    let view=g.layers();
    let objects:Vec<_>=g.zones.battlefield.iter().chain(g.zones.graveyards.iter().flatten()).chain(g.zones.exile.iter()).chain(g.zones.hands[p.index()].iter()).map(|&id|(g.objects.obj(id).clone(),view.get(id).clone())).collect();
    let players:Vec<_>=g.players.iter().enumerate().map(|(i,p)|(p.clone(),g.zones.hands[i].len(),g.zones.libraries[i].len())).collect();
    std::hint::black_box((objects,players,g.turn.clone(),g.stack.clone(),g.combat.clone()));
}
fn game(defs:&[Arc<Card>],plugin:&Plugin,seed:u64,trace:bool)->GameRecord{
    let mut rng=ChaCha8Rng::seed_from_u64(seed);let mut players=vec![];
    for p in 0..2{let mut permutation:Vec<_>=(0..60).collect();permutation.shuffle(&mut rng);let input=invert_order(&draw_order(seed,p),&permutation);players.push(PlayerConfig{deck:input.iter().map(|&i|defs[i].clone()).collect()});}
    let mut g=GameState::new(GameConfig{players,seed,starting_life:20,starting_player:StartingPlayer::Fixed(PlayerId((seed%2)as u32)),sba_rules:plugin.sba_rules.clone(),conferral_rules:plugin.conferral_rules.clone(),damage_result_rules:plugin.damage_result_rules.clone(),counter_decls:plugin.counters.clone(),subtypes:plugin.subtypes.clone(),types:plugin.types.clone()});
    let mut row=record(seed);for p in 0..2{row.opening_hands[p]=check_hand(seed,p,g.zones.hands[p].iter().map(|&id|name(&g,id).to_owned()).collect());}
    loop{
        assert!(row.decisions<10000);
        let d=match g.step(){StepOutcome::Progress(_)=>continue,StepOutcome::GameOver(o)=>{row.winner=match o{GameOutcome::Win(p)=>Some(p.index()),GameOutcome::Draw=>None};break;},StepOutcome::NeedsDecision(d)=>d};
        let p=match &d{PendingDecision::Priority(c)=>c.player,PendingDecision::ChooseTargets(c)=>c.player,PendingDecision::PayMana(c)=>c.player,PendingDecision::DeclareAttackers(c)=>c.player,PendingDecision::DeclareBlockers(c)=>c.player,PendingDecision::DiscardToHandSize(c)=>c.player,_=>panic!("unexpected {d:?}")};
        observe(&g,p);row.decisions+=1;let mut log=|s:String|event(&mut row,trace,g.turn.turn_number,p.index(),s);
        let answer=match d{
            PendingDecision::Priority(c)=>{
                let main=g.turn.active_player==p&&matches!(g.turn.current,PhaseStep::PrecombatMain|PhaseStep::PostcombatMain)&&g.stack.is_empty();
                let available=g.players[p.index()].mana_pool.units().len()+c.legal.iter().filter(|a|matches!(a,Action::ActivateAbility{..})).count();
                let desired=if main{g.zones.hands[p.index()].iter().copied().filter(|&id|name(&g,id)!="Mountain"&&face(&g,id).mana_cost.mana_value()as usize<=available).max_by_key(|&id|cast_score(name(&g,id)))}else{None};
                let a=if let Some(a)=c.legal.iter().find(|a|matches!(a,Action::PlayLand{..})){a.clone()}else if let Some(id)=desired{
                    c.legal.iter().find(|a|matches!(a,Action::CastSpell{object} if *object==id)).or_else(||c.legal.iter().find(|a|matches!(a,Action::ActivateAbility{..}))).expect("affordable spell has payment or cast action").clone()
                }else{Action::Pass};
                match a{Action::PlayLand{object}=>log(format!("land:{}",name(&g,object))),Action::CastSpell{object}=>log(format!("cast:{}",name(&g,object))),_=>{}}Decision::Act(a)
            },
            PendingDecision::ChooseTargets(c)=>{let id=g.players[1-p.index()].object;assert!(c.legal[0].contains(&id));Decision::Targets(vec![vec![id]])},
            PendingDecision::PayMana(_)=>Decision::Pay(g.auto_pay_pending()),
            PendingDecision::DeclareAttackers(c)=>{let target=g.players[1-p.index()].object;assert!(c.legal_targets.contains(&target));for &id in &c.legal{log(format!("attack:{}",name(&g,id)));}Decision::Attackers(c.legal.into_iter().map(|id|(id,target)).collect())},
            PendingDecision::DeclareBlockers(_)=>Decision::Blocks(vec![]),
            PendingDecision::DiscardToHandSize(c)=>{let mut ids=g.zones.hands[p.index()].clone();ids.sort_by_key(|&id|std::cmp::Reverse(discard_score(name(&g,id))));ids.truncate(c.count as usize);for &id in &ids{log(format!("discard:{}",name(&g,id)));}Decision::Discard(ids)},
            _=>unreachable!(),
        };g.submit_decision(answer).unwrap();
    }row.turn=g.turn.turn_number;row.life=[g.players[0].life as i64,g.players[1].life as i64];row
}
fn main(){
    let path=Path::new(include_str!("plugin-path.txt"));let canon=Plugin::load_with_sibling_prelude(path.join("canon")).unwrap();let builtin=Plugin::load(path.join("builtin")).unwrap();
    let mut defs=vec![Arc::new(builtin.card("Mountain").unwrap().core),Arc::new(canon.card("Lightning Bolt").unwrap().core)];
    for (name,cost,power,toughness,subtypes) in [("Goblin Piker","{1}{R}",2,1,vec!["Goblin","Warrior"]),("Hill Giant","{3}{R}",3,3,vec!["Giant"]) ]{
        let Card::Normal(mut f)=canon.card("Grizzly Bears").unwrap().core else{panic!()};f.name=name.into();f.mana_cost=cost.parse().unwrap();f.power=Some(StatValue::Number(power));f.toughness=Some(StatValue::Number(toughness));f.subtypes=subtypes.into_iter().map(|s|Subtype{name:s.into(),types:vec![Type::Creature].into(),confers:vec![].into()}).collect();defs.push(Arc::new(Card::Normal(f)));
    }run("deckmasters",|seed,trace|game(&defs,&builtin,seed,trace));
}
