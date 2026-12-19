mod common;
use common::*;
use manabrew_engine::{agent::*,game::GameState,game_loop::GameLoop,card::Card,ids::{CardId,PlayerId},mana::ManaPool,combat::DefenderId,spellability::{self,SpellAbility},player::actions::PlayerAction};
use forge_foundation::{ZoneType,PhaseType};
use rand::{SeedableRng,rngs::StdRng};
use std::{rc::Rc,cell::RefCell,collections::HashMap};
struct Policy{seat:PlayerId,row:Rc<RefCell<GameRecord>>,trace:bool,names:HashMap<CardId,String>,turn:u32,main:bool}
impl Policy{
    fn count(&mut self){let mut r=self.row.borrow_mut();r.decisions+=1;assert!(r.decisions<10000);}
    fn log(&mut self,label:&str,id:CardId){event(&mut self.row.borrow_mut(),self.trace,self.turn,self.seat.index(),format!("{label}:{}",self.names[&id]));}
}
impl PlayerAgent for Policy{
    fn snapshot_state(&mut self,g:&GameState,pools:&[ManaPool]){
        self.turn=g.turn.turn_number;self.main=g.active_player()==self.seat&&matches!(g.turn.phase,PhaseType::Main1|PhaseType::Main2)&&g.stack.is_empty();
        let cards:Vec<_>=g.cards.iter().filter(|c|matches!(c.zone,ZoneType::Battlefield|ZoneType::Graveyard|ZoneType::Exile|ZoneType::Stack)||(c.zone==ZoneType::Hand&&c.controller==self.seat)).cloned().collect();
        self.names=cards.iter().map(|c|(c.id,c.card_name.clone())).collect();
        let players:Vec<_>=g.players.iter().map(|p|(p.id,p.life,g.cards_in_zone(ZoneType::Hand,p.id).len(),g.cards_in_zone(ZoneType::Library,p.id).len())).collect();
        std::hint::black_box((cards,players,pools.to_vec(),g.stack.clone(),g.turn.clone()));
    }
    fn mulligan_decision(&mut self,_:PlayerId,_:&[CardId],_:u32)->bool{self.count();true}
    fn choose_action(&mut self,_:PlayerId,space:Option<&PriorityActionSpace>,request:&mut dyn FnMut()->PriorityActionSpace)->PlayerAction{
        self.count();let owned;let s=if let Some(s)=space{s}else{owned=request();&owned};
        if !self.main{return PlayerAction::PassPriority;}
        if let Some(play)=s.playable.iter().max_by_key(|o|if self.names[&o.card_id]=="Mountain"{900}else{cast_score(&self.names[&o.card_id])}){
            self.log(if self.names[&play.card_id]=="Mountain"{"land"}else{"cast"},play.card_id);PlayerAction::CastSpell(*play)
        }else{PlayerAction::PassPriority}
    }
    fn choose_attackers(&mut self,p:PlayerId,available:&[CardId],targets:&[DefenderId])->Vec<(CardId,DefenderId)>{
        self.count();let t=DefenderId::Player(PlayerId(1-p.0));assert!(targets.contains(&t));available.iter().map(|&id|{self.log("attack",id);(id,t)}).collect()
    }
    fn choose_blockers(&mut self,_:PlayerId,_:&[CardId],_:&[CardId],_:Option<usize>)->Vec<(CardId,CardId)>{self.count();vec![]}
    fn choose_targets_for(&mut self,sa:&mut SpellAbility,g:&GameState,pools:&[ManaPool])->bool{spellability::choose_targets_by_kind(self,sa,g,pools)}
    fn choose_target_player(&mut self,p:PlayerId,valid:&[PlayerId],_:Option<&SpellAbility>)->Option<PlayerId>{self.count();let q=PlayerId(1-p.0);assert!(valid.contains(&q));Some(q)}
    fn choose_target_any(&mut self,p:PlayerId,valid:&[PlayerId],_:&[CardId],_:Option<&SpellAbility>)->TargetChoice{self.count();let q=PlayerId(1-p.0);assert!(valid.contains(&q));TargetChoice::Player(q)}
    fn choose_target_card(&mut self,_:PlayerId,_:&[CardId],_:Option<&SpellAbility>)->Option<CardId>{panic!("unexpected target card")}
    fn choose_sacrifice(&mut self,_:PlayerId,_:&[CardId],_:Option<CardId>)->Option<CardId>{panic!("unexpected sacrifice")}
    fn choose_land_or_spell(&mut self,_:PlayerId)->Option<bool>{None}
    fn pay_mana_cost(&mut self,_:PlayerId,_:CardId,_:&str,_:&str,_:&str,_:&str,_:bool,_:bool,_:&[CardId],_:&[ManaAbilityOption],_:&[CardId],_:&[CardId],_:&ManaPool)->ManaCostAction{self.count();ManaCostAction::Pay{auto:true}}
    fn choose_discard(&mut self,_:PlayerId,hand:&[CardId],num:usize)->Vec<CardId>{self.count();let mut ids=hand.to_vec();ids.sort_by_key(|id|std::cmp::Reverse(discard_score(&self.names[id])));ids.truncate(num);for &id in &ids{self.log("discard",id);}ids}
}
fn game(defs:&[Vec<Card>],seed:u64,trace:bool)->GameRecord{
    let mut g=GameState::new(&["0","1"],20);g.turn.active_player=PlayerId((seed%2)as u32);g.turn.priority_player=g.turn.active_player;
    let mut row=record(seed);
    for p in 0..2{let player=PlayerId(p as u32);for &i in draw_order(seed,p).iter().rev(){let id=g.create_card(defs[p][i].clone());g.move_card(id,ZoneType::Library,player);}
        g.draw_cards(player,7);row.opening_hands[p]=check_hand(seed,p,g.cards_in_zone(ZoneType::Hand,player).iter().map(|&id|g.card(id).card_name.clone()).collect());}
    let shared=Rc::new(RefCell::new(row));let mut agents:Vec<Box<dyn PlayerAgent>>=(0..2).map(|p|Box::new(Policy{seat:PlayerId(p),row:shared.clone(),trace,names:HashMap::new(),turn:1,main:false})as Box<dyn PlayerAgent>).collect();
    let mut driver=GameLoop::new(2);driver.game_log.set_enabled(false);let mut rng=StdRng::seed_from_u64(seed);
    driver.run_opening_hand_actions(&mut g,&mut agents);
    driver.trigger_handler.reset_active_triggers(&g);
    while !g.game_over{assert!(g.turn.turn_number<100);driver.run_turn(&mut g,&mut agents,&mut rng);}
    {let mut r=shared.borrow_mut();r.winner=g.winner.map(|p|p.index());r.turn=g.turn.turn_number;r.life=[g.players[0].life as i64,g.players[1].life as i64];}
    drop(agents);Rc::try_unwrap(shared).ok().unwrap().into_inner()
}
fn main(){
    let texts=[include_str!("mountain.txt"),include_str!("lightning_bolt.txt"),include_str!("goblin_piker.txt"),include_str!("hill_giant.txt")];
    let rules:Vec<_>=texts.iter().map(|s|forge_carddb::parser::parse_card_script(s).unwrap()).collect();
    let defs:Vec<Vec<_>>=(0..2).map(|p|rules.iter().map(|r|Card::from_rules(r,PlayerId(p))).collect()).collect();run("manabrew",|seed,trace|game(&defs,seed,trace));
}
