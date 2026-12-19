mod common;
use common::*;
use arcana_core::{Action,CardRegistry,GameState};
use arcana_core::actions::ChoiceAction;
use arcana_core::engine::{new_game_first_player,step,EngineYield};
use arcana_core::registry::build_deck;
use arcana_core::state::GameResult;
use arcana_core::targets::{TargetChoice,ObjectOrPlayer};
use arcana_core::zones::Zone;
use rand::{seq::SliceRandom,SeedableRng};
use rand_chacha::ChaCha8Rng;

fn name<'a>(s:&GameState,r:&'a CardRegistry,id:u32)->&'a str {
    r.interner().resolve(s.objects.get(id).unwrap().characteristics.name).unwrap()
}
fn choose(s:&GameState,r:&CardRegistry,actor:u8,legal:&[Action])->Action {
    let main=actor==s.active_player() && s.turn.is_main_phase() && s.stack.is_empty();
    // Arcana exposes mana activation separately from casting. Tap only when
    // the available Mountains can fund a spell in hand, matching auto-payment
    // in the other engines without introducing gratuitous mana actions.
    let available_mana=s.players[actor as usize].mana_pool.total()+legal.iter().filter_map(|a| {
        match a {
            Action::ActivateAbility{source,..} if name(s,r,*source)=="Mountain"=>Some(*source),
            _=>None,
        }
    }).collect::<std::collections::HashSet<_>>().len();
    let can_fund_spell=main && s.objects.objects_in_zone(Zone::Hand(actor)).any(|o| {
        let cost=match r.interner().resolve(o.characteristics.name).unwrap() {
            "Lightning Bolt"=>1,"Goblin Piker"=>2,"Hill Giant"=>4,_=>usize::MAX,
        };
        cost<=available_mana
    });
    legal.iter().enumerate().max_by_key(|(i,a)| {
        let score=match a {
            Action::MulliganKeep=>1000,
            Action::PlayLand{..}=>900,
            Action::CastSpell{object_id,targets,..} if main && targets.targets.iter().all(|t|matches!(t,TargetChoice::Player(p)|TargetChoice::ObjectOrPlayer(ObjectOrPlayer::Player(p)) if *p==1-actor))=>cast_score(name(s,r,*object_id)),
            Action::ActivateAbility{source,..} if can_fund_spell && name(s,r,*source)=="Mountain"=>150,
            Action::DeclareAttackers{attackers}=>500+attackers.len() as i64,
            Action::DeclareBlockers{blockers} if blockers.is_empty()=>100,
            Action::MakeChoice(ChoiceAction::ChooseObject(id))=>100+discard_score(name(s,r,*id)),
            Action::PassPriority=>0,
            _=>-1000,
        }; (score,std::cmp::Reverse(*i))
    }).map(|(_,a)|a.clone()).unwrap()
}
fn game(r:&CardRegistry,seed:u64,trace:bool)->GameRecord {
    let decks=(0..2).map(|seat|{
        let mut permutation:Vec<_>=(0..60).collect();
        permutation.shuffle(&mut ChaCha8Rng::seed_from_u64(seed+2*seat as u64));
        let order=invert_order(&draw_order(seed,seat),&permutation);
        let entries:Vec<_>=order.iter().map(|&i|(NAMES[i],1)).collect();
        build_deck(&entries,r)
    }).collect();
    let (mut s,mut y)=new_game_first_player(decks,r,seed,(seed%2) as u8);
    let mut row=record(seed);
    for seat in 0..2 {
        row.opening_hands[seat]=check_hand(seed,seat,s.objects.objects_in_zone(Zone::Hand(seat as u8)).map(|o|r.interner().resolve(o.characteristics.name).unwrap().to_owned()).collect());
    }
    loop {
        match y {
            EngineYield::GameOver(result)=>{
                row.winner=match result {GameResult::Win(p)=>Some(p as usize),GameResult::Draw=>None,_=>panic!("non-duel outcome")};break;
            },
            EngineYield::PendingDecision{player,legal_actions,..}=>{
                assert!(row.decisions<10000,"nonterminal seed={seed}");
                let view=arcana_ai::information_set::project(&s,player);
                let a=choose(&view.state,r,player,&legal_actions);
                let mut labels=match &a {
                    Action::PlayLand{object_id,..}=>vec![format!("land:{}",name(&view.state,r,*object_id))],
                    Action::CastSpell{object_id,..}=>vec![format!("cast:{}",name(&view.state,r,*object_id))],
                    Action::DeclareAttackers{attackers}=>attackers.iter().map(|a|format!("attack:{}",name(&view.state,r,a.attacker))).collect(),
                    Action::MakeChoice(ChoiceAction::ChooseObject(id))=>vec![format!("discard:{}",name(&view.state,r,*id))],
                    _=>vec![],
                };
                labels.sort();for label in labels {event(&mut row,trace,s.turn.turn_number,player as usize,label);}
                (s,y)=step(s,a,r);row.decisions+=1;
            }
        }
    }
    row.turn=s.turn.turn_number;row.life=[s.players[0].life as i64,s.players[1].life as i64];row
}
fn main(){let r=arcana_cards::build_catalog();run("arcana",|seed,trace|game(&r,seed,trace));}
