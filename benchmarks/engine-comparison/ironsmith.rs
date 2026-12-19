mod common;
mod basic_mountain;
mod lightning_bolt;
use common::*;
use ironsmith::*;
use ironsmith::game_state::{Phase,Target};
use ironsmith::decisions::{context::*,spec};
fn name(g:&GameState,id:ObjectId)->&str{&g.object(id).unwrap().name}
struct Policy{row:GameRecord,trace:bool}
impl Policy{
    fn observe(&mut self,g:&GameState,p:PlayerId){
        assert!(self.row.decisions<10000);self.row.decisions+=1;
        let ids=g.battlefield.iter().copied().chain(g.players.iter().flat_map(|p|p.graveyard.iter().copied())).chain(g.player(p).unwrap().hand.iter().copied());
        let objects:Vec<_>=ids.filter_map(|id|g.object(id).cloned()).collect();
        let players:Vec<_>=g.players.iter().map(|p|(p.id,p.life,p.hand.len(),p.library.len(),p.mana_pool.clone(),p.has_lost)).collect();
        std::hint::black_box((objects,players,g.stack.clone(),g.turn.clone()));
    }
    fn log(&mut self,g:&GameState,p:PlayerId,label:String){event(&mut self.row,self.trace,g.turn.turn_number,p.index(),label);}
}
impl DecisionMaker for Policy{
    fn on_action_cancelled(&mut self,_g:&GameState,why:&str){panic!("action cancelled: {why}")}
    fn decide_priority(&mut self,g:&GameState,c:&PriorityContext)->LegalAction{
        self.observe(g,c.player);
        let main=g.turn.active_player==c.player&&matches!(g.turn.phase,Phase::FirstMain|Phase::NextMain)&&g.stack.is_empty();
        let a=c.actions.iter().enumerate().max_by_key(|(i,a)|{
            let score=match a{
                LegalAction::PlayLand{..}=>900,
                LegalAction::CastSpell{spell_id,..} if main=>cast_score(name(g,*spell_id)),
                LegalAction::PassPriority=>0,_=>-1000,
            };(score,std::cmp::Reverse(*i))
        }).unwrap().1.clone();
        match a{LegalAction::PlayLand{land_id}=>self.log(g,c.player,format!("land:{}",name(g,land_id))),LegalAction::CastSpell{spell_id,..}=>self.log(g,c.player,format!("cast:{}",name(g,spell_id))),_=>{}}a
    }
    fn decide_targets(&mut self,g:&GameState,c:&TargetsContext)->Vec<Target>{
        self.observe(g,c.player);let t=Target::Player(PlayerId::from_index((1-c.player.index()) as u8));assert!(c.requirements[0].legal_targets.contains(&t));vec![t]
    }
    fn decide_attackers(&mut self,g:&GameState,c:&AttackersContext)->Vec<spec::AttackerDeclaration>{
        self.observe(g,c.player);let target=ironsmith::combat_state::AttackTarget::Player(PlayerId::from_index((1-c.player.index()) as u8));
        c.attacker_options.iter().map(|o|{assert!(o.valid_targets.contains(&target));self.log(g,c.player,format!("attack:{}",name(g,o.creature)));spec::AttackerDeclaration{creature:o.creature,target:target.clone()}}).collect()
    }
    fn decide_blockers(&mut self,g:&GameState,c:&BlockersContext)->Vec<spec::BlockerDeclaration>{self.observe(g,c.player);vec![]}
    fn decide_objects(&mut self,g:&GameState,c:&SelectObjectsContext)->Vec<ObjectId>{
        self.observe(g,c.player);let mut v:Vec<_>=c.candidates.iter().filter(|o|o.legal).map(|o|o.id).collect();v.sort_by_key(|id|std::cmp::Reverse(discard_score(name(g,*id))));v.truncate(c.min);
        for &id in &v{self.log(g,c.player,format!("discard:{}",name(g,id)));}v
    }
    fn decide_options(&mut self,g:&GameState,c:&SelectOptionsContext)->Vec<usize>{
        self.observe(g,c.player);c.options.iter().filter(|o|o.legal).map(|o|o.index).take(c.min).collect()
    }
}
fn game(defs:&[CardDefinition],seed:u64,trace:bool)->GameRecord{
    let mut g=GameState::new(vec!["0".into(),"1".into()],20);g.set_starting_player(PlayerId::from_index((seed%2) as u8));
    let mut policy=Policy{row:record(seed),trace};
    for p in 0..2{let player=PlayerId::from_index(p as u8);
        for &i in draw_order(seed,p).iter().rev(){g.create_object_from_definition(&defs[i],player,Zone::Library);}
        g.draw_cards(player,7);
        policy.row.opening_hands[p]=check_hand(seed,p,g.player(player).unwrap().hand.iter().map(|&id|name(&g,id).to_owned()).collect());
    }
    let mut runner=TurnRunner::new();let mut triggers=ironsmith::triggers::TriggerQueue::new();
    // Drive the public state machines directly so native GameOver results
    // from the priority loop are consumed immediately.
    loop{
        assert!(g.turn.turn_number<100);
        let result=match runner.advance(&mut g,&mut triggers).unwrap(){
            TurnAction::Continue=>continue,
            TurnAction::TurnComplete=>{g.next_turn();runner=TurnRunner::new();continue;},
            TurnAction::GameOver(r)=>Some(r),
            TurnAction::RunPriority=>{
                match ironsmith::game_loop::run_priority_loop_with(&mut g,&mut triggers,&mut policy).unwrap(){
                    GameProgress::GameOver(r)=>Some(r),
                    _=>{runner.priority_done();None},
                }
            },
            TurnAction::Decision(c)=>{match c{
                DecisionContext::Attackers(c)=>runner.respond_attackers(policy.decide_attackers(&g,&c).into_iter().map(|d|ironsmith::decision::AttackerDeclaration{creature:d.creature,target:d.target}).collect()),
                DecisionContext::Blockers(c)=>runner.respond_blockers(policy.decide_blockers(&g,&c).into_iter().map(|d|ironsmith::decision::BlockerDeclaration{blocker:d.blocker,blocking:d.blocking}).collect(),c.player),
                DecisionContext::SelectObjects(c)=>runner.respond_discard(policy.decide_objects(&g,&c)),
                other=>panic!("unexpected runner choice {other:?}"),
            }None},
        };
        if let Some(r)=result{policy.row.winner=match r{GameResult::Winner(p)=>Some(p.index()),GameResult::Draw=>None,other=>panic!("{other:?}")};break;}
    }
    let mut row=policy.row;row.turn=g.turn.turn_number;row.life=[g.players[0].life as i64,g.players[1].life as i64];row
}
fn main(){
    use basic_mountain::basic_mountain;
    use lightning_bolt::lightning_bolt;
    use ironsmith::cards::builders::CardDefinitionBuilder;
    let vanilla=|name:&str,generic,power,toughness,subtypes|CardDefinitionBuilder::new(CardId::new(),name)
        .mana_cost(ManaCost::from_pips(vec![vec![ManaSymbol::Generic(generic)],vec![ManaSymbol::Red]]))
        .card_types(vec![CardType::Creature]).subtypes(subtypes).power_toughness(PowerToughness::fixed(power,toughness)).build();
    let defs=vec![basic_mountain(),lightning_bolt(),vanilla("Goblin Piker",1,2,1,vec![Subtype::Goblin,Subtype::Warrior]),vanilla("Hill Giant",3,3,3,vec![Subtype::Giant])];
    run("ironsmith",|seed,trace|game(&defs,seed,trace));
}
