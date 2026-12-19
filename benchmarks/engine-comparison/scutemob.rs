mod common;
use common::*;
use mtg_engine::*;
use mtg_engine::cards::card_definition::TypeLine;
use mtg_simulator::{bot::Bot,legal_actions::{LegalAction,StubProvider},local_game::{LocalGame,LocalGameLimits,AdvanceOutcome},params::{ActionParams,action_to_command_with_params}};
use mtg_view_model::{StateViewModel,Viewer};
use std::{collections::{HashMap,BTreeSet},sync::{Arc,Mutex}};
fn name(g:&GameState,id:ObjectId)->&str{&g.object(id).unwrap().characteristics.name}
struct Policy{row:Arc<Mutex<GameRecord>>,trace:bool}
impl Bot for Policy{
    fn name(&self)->&str{"matched"}
    fn choose_action(&mut self,g:&GameState,p:PlayerId,legal:&[LegalAction])->Command{
        let mut row=self.row.lock().unwrap();assert!(row.decisions<10000);row.decisions+=1;
        std::hint::black_box(StateViewModel::from_game_state_for(g,&HashMap::new(),Viewer::Seat(p)));
        let main=g.turn().active_player==p&&matches!(g.turn().step,Step::PreCombatMain|Step::PostCombatMain)&&g.stack_objects().is_empty();
        let a=legal.iter().enumerate().max_by_key(|(i,a)|{
            let s=match a{LegalAction::PlayLand{..}=>900,LegalAction::CastSpell{card,..} if main=>cast_score(name(g,*card)),LegalAction::DeclareAttackers{..}|LegalAction::DeclareBlockers{..}|LegalAction::DiscardToHandSize{..}|LegalAction::KeepHand=>1000,LegalAction::PassPriority=>0,_=>-1000};(s,std::cmp::Reverse(*i))
        }).unwrap().1;
        let mut params=ActionParams::default();
        let mut log=|s:String|event(&mut row,self.trace,g.turn().turn_number,p.0 as usize,s);
        match a{
            LegalAction::PlayLand{card}=>log(format!("land:{}",name(g,*card))),
            LegalAction::CastSpell{card,..}=>{log(format!("cast:{}",name(g,*card)));if name(g,*card)=="Lightning Bolt"{params.targets=vec![Target::Player(PlayerId(1-p.0))];}},
            LegalAction::DeclareAttackers{eligible,targets}=>{let target=AttackTarget::Player(PlayerId(1-p.0));assert!(targets.contains(&target));for &id in eligible{log(format!("attack:{}",name(g,id)));params.attackers.push((id,target.clone()));}},
            LegalAction::DiscardToHandSize{hand,count,..}=>{let mut ids=hand.clone();ids.sort_by_key(|&id|std::cmp::Reverse(discard_score(name(g,id))));ids.truncate(*count as usize);for &id in &ids{log(format!("discard:{}",name(g,id)));}params.discard_cards=ids;},
            LegalAction::DeclareBlockers{..}|LegalAction::PassPriority|LegalAction::KeepHand=>{},
            other=>panic!("unexpected {other:?}"),
        }action_to_command_with_params(g,p,a,&params).unwrap()
    }
    fn choose_targets(&mut self,_:&GameState,_:&[ObjectId],_:usize)->Vec<ObjectId>{panic!("unexpected split targets")}
    fn choose_attackers(&mut self,_:&GameState,_:&[ObjectId],_:&[AttackTarget])->Vec<(ObjectId,AttackTarget)>{panic!("unexpected split attackers")}
    fn choose_blockers(&mut self,_:&GameState,_:&[ObjectId],_:&[ObjectId])->Vec<(ObjectId,ObjectId)>{vec![]}
    fn choose_mulligan_bottom(&mut self,_:&[ObjectId],n:usize)->Vec<ObjectId>{assert_eq!(n,0);vec![]}
}
fn game(defs:&HashMap<String,CardDefinition>,registry:Arc<CardRegistry>,seed:u64,trace:bool)->GameRecord{
    let mut b=GameStateBuilder::new().add_player(PlayerId(0)).add_player(PlayerId(1)).player_life(PlayerId(0),20).player_life(PlayerId(1),20).with_registry(registry).active_player(PlayerId((seed%2)as u64)).first_turn_of_game();
    for p in 0..2{for &i in draw_order(seed,p).iter().rev(){let d=&defs[NAMES[i]];b=b.object(enrich_spec_from_def(ObjectSpec::card(PlayerId(p as u64),NAMES[i]).with_card_id(d.card_id.clone()).in_zone(ZoneId::Library(PlayerId(p as u64))),defs));}}
    let mut state=b.build().unwrap();let mut row=record(seed);
    for p in 0..2{for _ in 0..7{mtg_engine::rules::turn_actions::draw_card(&mut state,PlayerId(p as u64)).unwrap();}
        row.opening_hands[p]=check_hand(seed,p,state.objects_in_zone(&ZoneId::Hand(PlayerId(p as u64))).iter().map(|o|o.characteristics.name.clone()).collect());}
    let shared=Arc::new(Mutex::new(row));let bots:HashMap<_,Box<dyn Bot>>=(0..2).map(|p|(PlayerId(p),Box::new(Policy{row:shared.clone(),trace})as Box<dyn Bot>)).collect();
    let (mut game,_)=LocalGame::start(state,seed,StubProvider,bots,BTreeSet::new(),LocalGameLimits{max_turns:100,max_commands:10000,max_consecutive_passes:1000,record_journal:false},false).unwrap();
    let result=match game.advance(){AdvanceOutcome::GameOver(r)=>r,other=>panic!("{other:?}")};assert!(result.error.is_none());assert_eq!(result.rejection_count,0,"{:?}",result.rejections);
    {let mut r=shared.lock().unwrap();r.winner=result.winner.map(|p|p.0 as usize);r.turn=game.state().turn().turn_number;r.life=[game.state().player(PlayerId(0)).unwrap().life_total as i64,game.state().player(PlayerId(1)).unwrap().life_total as i64];}
    drop(game);Arc::try_unwrap(shared).ok().unwrap().into_inner().unwrap()
}
fn main(){
    let mut defs:HashMap<String,CardDefinition>=all_cards().into_iter().map(|d|(d.name.clone(),d)).collect();
    for (name,cost,power,toughness,subs) in [("Goblin Piker",1,2,1,vec!["Goblin","Warrior"]),("Hill Giant",3,3,3,vec!["Giant"]) ]{
        defs.entry(name.into()).or_insert_with(||CardDefinition{card_id:CardId(format!("benchmark-{name}")),name:name.into(),mana_cost:Some(ManaCost{generic:cost,red:1,..Default::default()}),types:TypeLine{card_types:[CardType::Creature].into_iter().collect(),subtypes:subs.iter().map(|s|SubType((*s).into())).collect(),..Default::default()},power:Some(power),toughness:Some(toughness),..Default::default()});
    }
    let registry=CardRegistry::new(defs.values().cloned());run("scutemob",|seed,trace|game(&defs,registry.clone(),seed,trace));
}
