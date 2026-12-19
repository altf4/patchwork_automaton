mod common;
use common::*;
use mtg_kernel::{engine::{self,Action,Decision},state::{GameState,Step,Target},ids::{ObjectId,PlayerId},card_def::{CARD_DEFS,card_id_by_name},event::{self as events,ProposedEvent}};
fn name(g:&GameState,id:ObjectId)->&str{CARD_DEFS[g.objects.get(id).card_def as usize].name}
fn turn(g:&GameState)->u32{2*(g.turn-1)+1+u32::from(g.active_player!=g.starting_player)}
fn game(defs:&[u16],seed:u64,trace:bool)->GameRecord{
    let libs:Vec<Vec<_>>=(0..2).map(|p|draw_order(seed,p).into_iter().map(|i|defs[i]).collect()).collect();
    let mut g=GameState::new_from_libraries_with_starting_player_v1(&libs[0],&libs[1],|id|CARD_DEFS[id as usize].name.to_owned(),seed,PlayerId((seed%2) as u8));
    let mut row=record(seed);
    for p in 0..2{for _ in 0..7{events::propose_and_commit(&mut g,ProposedEvent::draw(PlayerId(p as u8)));}
        row.opening_hands[p]=check_hand(seed,p,g.players[p].hand.iter().map(|&id|name(&g,id).to_owned()).collect());}
    loop{
        assert!(row.decisions<10000);let d=engine::advance_until_decision(&mut g);
        if let Decision::GameOver{winner}=d{row.winner=winner.map(|p|p.index());break;}
        let p=match &d{Decision::CastSpellOrPass{player,..}|Decision::ChooseTargets{player,..}|Decision::DeclareAttackers{player,..}|Decision::DeclareBlockers{player,..}|Decision::Discard{player,..}=>*player,_=>panic!("unexpected {d:?}")};
        std::hint::black_box(mtg_kernel::rl::observe_v1(&g,p,row.decisions as u64).unwrap());row.decisions+=1;
        let mut log=|label:String|event(&mut row,trace,turn(&g),p.index(),label);
        let a=match d{
            Decision::CastSpellOrPass{land_drops,castable_spells,..}=>{
                if let Some(&id)=land_drops.first(){log(format!("land:{}",name(&g,id)));Action::PlayLand(id)}
                else if g.active_player==p&&matches!(g.step,Step::Main1|Step::Main2)&&g.stack.is_empty(){
                    if let Some(&id)=castable_spells.iter().max_by_key(|&&id|cast_score(name(&g,id))){log(format!("cast:{}",name(&g,id)));Action::CastSpell(id)}else{Action::Pass}
                }else{Action::Pass}
            },
            Decision::ChooseTargets{legal_targets,..}=>{let t=Target::Player(p.opponent());assert!(legal_targets.contains(&t));Action::ChooseTarget(t)},
            Decision::DeclareAttackers{eligible,..}=>{for &id in &eligible{log(format!("attack:{}",name(&g,id)));}Action::DeclareAttackers(eligible)},
            Decision::DeclareBlockers{..}=>Action::DeclareBlockers(vec![]),
            Decision::Discard{mut choices,count,..}=>{choices.sort_by_key(|&id|std::cmp::Reverse(discard_score(name(&g,id))));choices.truncate(count as usize);for &id in &choices{log(format!("discard:{}",name(&g,id)));}Action::Discard(choices)},
            _=>unreachable!(),
        };engine::step(&mut g,a).unwrap();
    }
    row.turn=turn(&g);row.life=[g.players[0].life as i64,g.players[1].life as i64];row
}
fn main(){let defs:Vec<_>=NAMES.iter().map(|n|card_id_by_name(n).expect(n)).collect();run("mtg-kernel",|seed,trace|game(&defs,seed,trace));}
