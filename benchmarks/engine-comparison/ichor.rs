mod common;
use common::*;
use std::{cell::RefCell,sync::Arc};
use mtgsim::state::game::{Game,Deck};
use mtgsim::state::game_state::{GameState,GameResult,PhaseType};
use mtgsim::state::game_config::GameConfig;
use mtgsim::state::battlefield::AttackTarget;
use mtgsim::ui::choice_types::{ChoiceContext,ChoiceKind as K,ChoiceOption as O};
use mtgsim::ui::decision::{DecisionProvider,PriorityAction as A};
use mtgsim::types::{ids::{ObjectId,PlayerId},zones::Zone};
use rand::{SeedableRng,seq::SliceRandom};
fn name(g:&GameState,c:ObjectId)->&str{&g.get_object(c).unwrap().card_data.name}
struct Policy{row:RefCell<GameRecord>,trace:bool}
impl Policy{
    fn observe(&self,g:&GameState,p:PlayerId){
        let mut row=self.row.borrow_mut();assert!(row.decisions<10000);row.decisions+=1;
        let objects:Vec<_>=g.objects.values().filter(|o|o.zone.is_public()||(o.zone==Zone::Hand&&o.owner==p)).cloned().collect();
        let players:Vec<_>=g.players.iter().map(|p|(p.life_total,p.hand.len(),p.library.len(),p.mana_pool.clone(),p.lands_played_this_turn,p.counters.clone())).collect();
        std::hint::black_box((objects,players,g.battlefield.clone(),g.stack.clone(),g.stack_entries.clone(),g.turn_number,g.active_player,g.phase.clone()));
    }
}
impl DecisionProvider for Policy{
    fn pick_n(&self,g:&GameState,p:PlayerId,c:&ChoiceContext,options:&[O],bounds:(usize,usize))->Vec<usize>{
        self.observe(g,p);assert!(c.rejected.is_none(),"rejected {:?}",c.rejected);
        let picks=match &c.kind{
            K::PriorityAction=>{
                let main=g.active_player==p&&matches!(g.phase.phase_type,PhaseType::Precombat|PhaseType::Postcombat)&&g.stack.is_empty();
                let mana=g.players[p].mana_pool.total() as usize+g.battlefield.iter().filter(|(id,b)|b.controller==p&&!b.tapped&&name(g,*id)=="Mountain").count();
                vec![options.iter().enumerate().max_by_key(|(i,o)|{
                    let score=match o{
                        O::Action(A::PlayLand(_))=>900,
                        O::Action(A::CastSpell(id)) if main=>{
                            let cost=match name(g,*id){"Lightning Bolt"=>1,"Goblin Piker"=>2,"Hill Giant"=>4,_=>usize::MAX};
                            if cost<=mana{cast_score(name(g,*id))}else{-1000}
                        },
                        O::Action(A::Pass)=>0,_=>-1000,
                    };(score,std::cmp::Reverse(*i))
                }).unwrap().0]
            },
            K::DeclareAttackers=>options.iter().enumerate().filter_map(|(i,o)|matches!(o,O::AttackerTarget(_,AttackTarget::Player(q)) if *q==1-p).then_some(i)).collect(),
            K::DeclareBlockers=>vec![],
            K::SelectRecipients{..}=>vec![options.iter().position(|o|*o==O::Player(1-p)).expect("opponent target")],
            K::ManaAbilityWindow{remaining_cost,..}=>if remaining_cost.symbols.is_empty(){vec![]}else{vec![0]},
            K::ChooseAlternativeCost{..}=>vec![options.iter().position(|o|*o==O::NormalCost).unwrap()],
            K::Discard{..}=>{
                let mut v:Vec<_>=(0..options.len()).collect();v.sort_by_key(|&i|std::cmp::Reverse(match options[i]{O::Object(id)=>discard_score(name(g,id)),_=>panic!("discard option")}));v.truncate(bounds.0);v
            },
            x=>panic!("unexpected pick {x:?} {options:?}"),
        };
        let mut labels=vec![];
        for &i in &picks{match options[i]{
            O::Action(A::PlayLand(id))=>labels.push(format!("land:{}",name(g,id))),
            O::Action(A::CastSpell(id))=>labels.push(format!("cast:{}",name(g,id))),
            O::AttackerTarget(id,_)=>labels.push(format!("attack:{}",name(g,id))),
            O::Object(id) if matches!(c.kind,K::Discard{..})=>labels.push(format!("discard:{}",name(g,id))),_=>{},
        }}
        labels.sort();for label in labels{event(&mut self.row.borrow_mut(),self.trace,g.turn_number,p,label);}picks
    }
    fn pick_number(&self,g:&GameState,p:PlayerId,c:&ChoiceContext,_min:u64,_max:u64)->u64{self.observe(g,p);panic!("unexpected number {:?}",c.kind)}
    fn allocate(&self,g:&GameState,p:PlayerId,_c:&ChoiceContext,total:u64,buckets:&[O],mins:&[u64],maxs:Option<&[u64]>)->Vec<u64>{
        self.observe(g,p);let mut out=mins.to_vec();let mut left=total-out.iter().sum::<u64>();
        for i in 0..buckets.len(){let n=left.min(maxs.map_or(u64::MAX,|m|m[i])-out[i]);out[i]+=n;left-=n;}assert_eq!(left,0);out
    }
    fn choose_ordering(&self,g:&GameState,p:PlayerId,_c:&ChoiceContext,items:&[O])->Vec<usize>{self.observe(g,p);(0..items.len()).collect()}
}
fn game(cards:&[Arc<mtgsim::objects::card_data::CardData>],seed:u64,trace:bool)->GameRecord{
    let mut rng=rand::rngs::StdRng::seed_from_u64(seed);
    let decks:Vec<Deck>=(0..2).map(|p|{
        let mut perm:Vec<_>=(0..60).collect();perm.shuffle(&mut rng);let mut desired=draw_order(seed,p);desired.reverse();
        invert_order(&desired,&perm).iter().map(|&i|cards[i].clone()).collect()
    }).collect();
    let mut g=Game::new(GameConfig::unrestricted(),decks).unwrap();g.reseed(seed);g.state.active_player=(seed%2) as usize;g.state.turn_rotation=(seed%2) as usize;
    let policy=Policy{row:RefCell::new(record(seed)),trace};g.setup(&policy).unwrap();
    for p in 0..2{policy.row.borrow_mut().opening_hands[p]=check_hand(seed,p,g.state.players[p].hand.iter().map(|&id|name(&g.state,id).to_owned()).collect());}
    while !g.is_over(){assert!(g.state.turn_number<100);g.run_turn(&policy).unwrap();}
    let mut row=policy.row.into_inner();row.winner=match g.result().unwrap(){GameResult::Winner(p)=>Some(p),GameResult::Draw=>None};
    row.turn=g.state.turn_number;row.life=[g.state.players[0].life_total,g.state.players[1].life_total];row
}
fn main(){
    use mtgsim::{objects::card_data::CardDataBuilder,types::{card_types::{CardType,Subtype,CreatureType},colors::Color,mana::{ManaCost,ManaType}}};
    let r=mtgsim::cards::registry::CardRegistry::default_registry();
    let piker=CardDataBuilder::new("Goblin Piker").card_type(CardType::Creature).subtype(Subtype::Creature(CreatureType::Goblin)).subtype(Subtype::Creature(CreatureType::Warrior)).color(Color::Red).mana_cost(ManaCost::build(&[ManaType::Red],1)).power_toughness(2,1).build();
    let cards=vec![r.create("Mountain").unwrap(),r.create("Lightning Bolt").unwrap(),piker,r.create("Hill Giant").unwrap()];
    run("ichor",|seed,trace|game(&cards,seed,trace));
}
