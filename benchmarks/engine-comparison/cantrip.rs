mod common;
use common::*;
use cantrip_engine::*;
use cantrip_ai::{Knowledge, observe};
use cantrip_obs::InfoMode;

fn name(g:&Game,id:ObjectId)->&str { g.cards.get(g.state.obj(id).card).name }
fn choose(g:&Game,r:&Request)->Answer {
    let actor=r.player;
    match &r.kind {
        RequestKind::ChooseStartingPlayer{..}=>Answer::Player(actor),
        RequestKind::Mulligan{..}=>Answer::No,
        RequestKind::Priority{options}=>{
            let main=g.state.turn.active==actor && matches!(g.state.turn.step(),Step::PrecombatMain|Step::PostcombatMain) && g.state.stack.is_empty();
            let mana=g.state.player(actor).pool.0.iter().sum::<u32>() as usize + options.iter().filter(|o|o.kind==ActionKind::ActivateAbility && o.source.is_some_and(|id|name(g,id)=="Mountain")).count();
            let best=options.iter().filter_map(|o|{
                let id=o.source?;
                let score=match o.kind {
                    ActionKind::PlayLand=>900,
                    ActionKind::CastSpell if main=>{
                        let cost=match name(g,id){"Lightning Bolt"=>1,"Goblin Piker"=>2,"Hill Giant"=>4,_=>usize::MAX};
                        if cost>mana{return None;} cast_score(name(g,id))
                    },
                    _=>return None,
                };
                Some((score,o))
            }).max_by_key(|(s,_)|*s);
            best.map_or(Answer::Pass,|(_,o)|{
                let mut a=Action::of(o);
                if o.targets_required>0{let target=Target::Player(PlayerId(1-actor.0));assert!(o.target_candidates.contains(&target));a.targets=vec![target];}
                Answer::Act(a)
            })
        },
        RequestKind::PayCosts{..}=>cantrip_ai::pay::pay(g,r,None).expect("payable cast"),
        RequestKind::ChooseCostPayment{..}=>Answer::CostPayment(0),
        RequestKind::ChooseTarget{candidates,..}=>{
            let target=Target::Player(PlayerId(1-actor.0));assert!(candidates.contains(&target));Answer::Targets(vec![target])
        },
        RequestKind::DeclareAttackers{eligible,..}=>Answer::Attack(eligible.iter().map(|&id|(id,Target::Player(PlayerId(1-actor.0)))).collect()),
        RequestKind::DeclareBlockers{..}=>Answer::Block(vec![]),
        RequestKind::AssignCombatDamage{divisions}=>Answer::Shares(DamageDivision::suggested_shares(divisions)),
        RequestKind::DiscardToHandSize{count,hand}=>{
            let mut cards=hand.clone();cards.sort_by_key(|&id|std::cmp::Reverse(discard_score(name(g,id))));cards.truncate(*count as usize);Answer::Cards(cards)
        },
        other=>panic!("unexpected request {other:?}"),
    }
}
fn game(seed:u64,trace:bool)->GameRecord {
    let decks:Vec<Vec<String>>=(0..2).map(|p|draw_order(seed,p).iter().map(|&i|NAMES[i].to_owned()).collect()).collect();
    let mut g=deal(&decks,seed,false,Some(PlayerId((seed%2) as u8))).unwrap();
    let mut knowledge=[Knowledge::new(PlayerId(0)),Knowledge::new(PlayerId(1))];
    let mut row=record(seed);
    while !g.is_over() {
        for p in 0..2 { if row.opening_hands[p].is_empty() && g.state.zone(Zone::hand(PlayerId(p as u8))).len()==7 {
            row.opening_hands[p]=check_hand(seed,p,g.state.zone(Zone::hand(PlayerId(p as u8))).iter().map(|&id|name(&g,id).to_owned()).collect());
        }}
        assert!(row.decisions<10000,"nonterminal seed={seed}");
        let r=g.pending().expect("pending decision");let actor=r.player;
        knowledge[actor.0 as usize].update(&g);
        std::hint::black_box(observe(&g,&knowledge[actor.0 as usize],actor,InfoMode::Hidden));
        let a=choose(&g,r);
        let mut labels=match &a {
            Answer::Act(a) if a.kind==ActionKind::PlayLand=>vec![format!("land:{}",name(&g,a.source.unwrap()))],
            Answer::Act(a) if a.kind==ActionKind::CastSpell=>vec![format!("cast:{}",name(&g,a.source.unwrap()))],
            Answer::Attack(v)=>v.iter().map(|(id,_)|format!("attack:{}",name(&g,*id))).collect(),
            Answer::Cards(v) if matches!(r.kind,RequestKind::DiscardToHandSize{..})=>v.iter().map(|id|format!("discard:{}",name(&g,*id))).collect(),
            _=>vec![],
        };
        labels.sort();for label in labels {event(&mut row,trace,g.state.turn.number,actor.0 as usize,label);}
        let id=r.id;g.answer(id,actor,a).unwrap();row.decisions+=1;
    }
    row.winner=match g.state.outcome{Outcome::Won(p)=>Some(p.0 as usize),Outcome::Draw=>None,_=>panic!("not terminal")};
    row.turn=g.state.turn.number;row.life=[g.state.player(PlayerId(0)).life as i64,g.state.player(PlayerId(1)).life as i64];row
}
fn main(){let _=cards();run("cantrip",game);}
