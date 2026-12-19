mod common;
use common::*;
use engine::database::CardDatabase;
use engine::game::{deck_loading::{DeckPayload,PlayerDeckPayload,DeckEntry,load_and_hydrate_decks},
    engine::{new_game,start_game_with_starting_player,apply},visibility::filter_state_for_viewer,
    turn_control::authorized_submitters};
use engine::types::{game_state::{GameState,RandomDraw,WaitingFor},actions::{GameAction,MulliganChoice},
    identifiers::ObjectId,player::PlayerId,phase::Phase,ability::TargetRef};
use std::collections::BTreeMap;

fn name(s:&GameState,id:ObjectId)->&str { &s.objects.get(&id).unwrap().name }
fn choose(s:&GameState,actor:PlayerId,legal:&[GameAction])->GameAction {
    let main=actor==s.active_player&&matches!(s.phase,Phase::PreCombatMain|Phase::PostCombatMain)&&s.stack.is_empty();
    legal.iter().enumerate().max_by_key(|(i,a)|{
        let score=match a {
            GameAction::MulliganDecision{choice:MulliganChoice::Keep}=>1000,
            GameAction::PlayLand{..}=>900,
            GameAction::CastSpell{object_id,..} if main=>cast_score(name(s,*object_id)),
            GameAction::ChooseTarget{target:Some(TargetRef::Player(p))} if p.0!=actor.0=>800,
            GameAction::SelectTargets{targets} if targets.iter().all(|t|matches!(t,TargetRef::Player(p) if p.0!=actor.0))=>800,
            GameAction::DeclareAttackers{attacks,..}=>500+attacks.len() as i64,
            GameAction::DeclareBlockers{assignments} if assignments.is_empty()=>100,
            GameAction::SelectCards{cards}=>100+cards.iter().map(|&id|discard_score(name(s,id))).sum::<i64>(),
            GameAction::PassPriority=>0,
            _=>-1000,
        };(score,std::cmp::Reverse(*i))
    }).map(|(_,a)|a.clone()).unwrap_or_else(||panic!("empty {:?}",s.waiting_for))
}
fn game(db:&CardDatabase,payload:&DeckPayload,seed:u64,trace:bool)->GameRecord {
    let mut s=new_game(seed);
    load_and_hydrate_decks(&mut s,payload,Some(db));
    // Reorder the initial libraries to compensate for the engine's upcoming
    // opening-hand shuffle. The shuffle itself still runs normally and its RNG
    // advances normally. No card or rule behavior is changed.
    let mut rng=s.rng.clone();
    for seat in 0..2 {
        let mut perm:engine::im::Vector<_>=(0..60).collect();
        engine::util::im_ext::shuffle_vector(&mut perm,rng.draw(RandomDraw::Placement));
        let input=invert_order(&draw_order(seed,seat),&perm.iter().copied().collect::<Vec<_>>());
        let mut ids:BTreeMap<usize,Vec<ObjectId>>=BTreeMap::new();
        for &id in &s.players[seat].library {ids.entry(card_index(name(&s,id))).or_default().push(id);}
        s.players[seat].library=input.into_iter().map(|i|ids.get_mut(&i).unwrap().pop().unwrap()).collect();
    }
    start_game_with_starting_player(&mut s,PlayerId((seed%2) as u8));
    let mut row=record(seed);
    for seat in 0..2 {
        row.opening_hands[seat]=check_hand(seed,seat,s.players[seat].hand.iter().map(|&id|name(&s,id).to_owned()).collect());
    }
    loop {
        if let Some(end)=s.game_end {row.winner=end.winner.map(|p|p.0 as usize);break;}
        if let WaitingFor::GameOver{winner,..}=s.waiting_for {row.winner=winner.map(|p|p.0 as usize);break;}
        assert!(row.decisions<10000,"nonterminal seed={seed} {:?}",s.waiting_for);
        let actor=*authorized_submitters(&s).first().expect("actor");
        let legal=engine::ai_support::legal_actions_for_viewer(&s,actor).0;
        let view=filter_state_for_viewer(&s,actor);
        let a=choose(&view,actor,&legal);
        let mut labels=match &a {
            GameAction::PlayLand{object_id,..}=>vec![format!("land:{}",name(&view,*object_id))],
            GameAction::CastSpell{object_id,..}=>vec![format!("cast:{}",name(&view,*object_id))],
            GameAction::DeclareAttackers{attacks,..}=>attacks.iter().map(|(id,_)|format!("attack:{}",name(&view,*id))).collect(),
            GameAction::SelectCards{cards}=>cards.iter().map(|&id|format!("discard:{}",name(&view,id))).collect(),
            _=>vec![],
        };
        labels.sort();for label in labels {event(&mut row,trace,s.turn_number,actor.0 as usize,label);}
        apply(&mut s,actor,a.clone()).unwrap_or_else(|e|panic!("seed={seed}, decision={}, action={a:?}: {e:?}",row.decisions));
        row.decisions+=1;
    }
    row.turn=s.turn_number;row.life=[s.players[0].life as i64,s.players[1].life as i64];row
}
fn main(){
    let path=std::env::var("PHASE_BENCH_CARDS").unwrap_or("/tmp/mtg-engine-benchmark-build/phase-cards.json".into());
    let db=CardDatabase::from_json_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let deck=||PlayerDeckPayload{main_deck:NAMES.iter().zip([24,20,12,4]).map(|(name,count)|DeckEntry::from_resolved_face(&db,db.get_face_by_name(name).unwrap(),count)).collect(),..Default::default()};
    let payload=DeckPayload{booster_pack_pool:None,player:deck(),opponent:deck(),ai_decks:vec![],ai_difficulties:vec![]};
    run("phase",|seed,trace|game(&db,&payload,seed,trace));
}
