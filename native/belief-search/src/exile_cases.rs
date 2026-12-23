//! Legal Mind-Meld games. Each twin has the same registered multisets,
//! public actions and P1 observations, but a different card hidden from P1.
use super::*;
use rustmage_core::engine::ExilePlayExpiry;

const MELD: &str = "Vulcan Mind-Meld";

fn target(v: &Observation) -> Option<Action> {
    take(v, |x| {
        matches!(
            x,
            ChooseTarget {
                target: Target::Player(P1)
            }
        )
    })
    .or_else(|| take(v, |x| *x == FinishTargets))
}

fn resolve(a: &Loaded, f: &mut Rig, v: &Observation) -> Result<Observation> {
    f.apply(v, play(v, MELD).ok_or("missing Mind-Meld")?)?;
    f.reach(a, |v| main(v, P0), target)
}

fn deal(a: &Loaded, swap: bool) -> Result<Rig> {
    let decks = [
        main_deck("Island", &[MELD]),
        main_deck("Mountain", &["Shock", "Temple of Mystery"]),
    ];
    // With this shuffle, P0 draws a second copy on turn three. The
    // optional exchange swaps P1's ninth and last cards before dealing.
    let mut order = decks.clone();
    order[0].swap(0, 34);
    if swap {
        order[1].swap(0, 57);
    }
    let g = Game::new_with_proposal_affordability(Config {
        decks: order.clone(),
        seed: 274,
        starting_player: P0,
        deck_rules: DeckRules::Constructed,
    })
    .map_err(|e| format!("Mind-Meld registration {e:?}"))?;
    let mut f = Rig {
        g,
        decks: order,
        pilot: Pilot::new(123),
        track: [Knowledge::new(P0), Knowledge::new(P1)],
        seen: None,
        scratch: Scratch::default(),
    };
    let before = f.reach(
        a,
        |v| main(v, P0) && v.turn == 3 && v.players[0].lands_entered_this_turn == 1,
        |v| play(v, if v.viewer == P0 { "Island" } else { "Mountain" }),
    )?;
    let v = resolve(a, &mut f, &before)?;
    if v.objects
        .iter()
        .any(|o| o.zone == Zone::Exile && o.card == card("Shock"))
        == swap
        || !f
            .g
            .observe(P1)
            .objects
            .iter()
            .any(|o| o.zone == Zone::Exile && o.card == card("Island"))
    {
        return Err("wrong Mind-Meld fixture deal".into());
    }
    permissions(&f.g, [2, 1])?;
    Ok(f)
}

fn permissions(g: &Game, counts: [usize; 2]) -> Result<()> {
    for seat in [P0, P1] {
        let v = g.observe(seat);
        let visible: Vec<_> = v.objects.iter().filter(|o| o.zone == Zone::Exile).collect();
        if visible.len() != counts[seat.index()]
            || visible.len() != v.exile_permissions.len()
            || visible.iter().any(|o| {
                o.owner != seat.other()
                    || !v.exile_permissions.iter().any(|p| {
                        p.object == o.reference
                            && p.player == seat
                            && p.expiry == ExilePlayExpiry::WhileExiled
                            && p.spend_any_mana
                    })
            })
        {
            return Err(format!("wrong exile objects or grants for {seat:?}"));
        }
    }
    Ok(())
}

fn score(
    a: &Loaded,
    f: &mut Rig,
    v: &Observation,
    action: Action,
) -> Result<(Game, crate::planner::Estimate)> {
    let i = v.viewer.index();
    let before = f.g.snapshot();
    let draws = f.pilot.probe();
    let mut pilot = f.pilot.clone();
    let Event::Choice(mut menu) =
        pilot.next(&mut f.g, v, &a.core.policy, &mut f.scratch, false, LIMIT)?
    else {
        return Err("expected Mind-Meld priority".into());
    };
    menu.base = menu.find(&action)?;
    let k = &mut f.track[i];
    let pos = f.g.search_position(v.viewer, v.revision)?;
    if k.evidence.size() != 60
        || k.exiles() != pos.exiles()
        || k.evidence.slots.len() != [2, 1][i]
        || k.evidence
            .slots
            .iter()
            .any(|s| s.kind != 3 || s.known.is_none())
        || k.own_exiles().len() != [1, 2][i]
        || k.own_exiles().iter().any(|(_, c)| c.is_some())
    {
        return Err("Mind-Meld knowledge mismatch".into());
    }
    let worlds = crate::world::Worlds::new(&a.belief, k, v, &f.decks[i], pos)?;
    let sample = worlds.build(42, false)?;
    permissions(&sample, [2, 1])?;
    let search = crate::planner::Search {
        core: &a.core,
        models: &a.models,
        cfg: &crate::SearchConfig {
            width: 2,
            worlds: 2,
            max_worlds: 2,
            depth: 1,
            tree_rounds: 1,
            ..Default::default()
        },
        seed: 42,
        cancel: None,
        trace: true,
        reverse: false,
    };
    let estimate = search
        .run(
            &worlds,
            &pilot.simulation(v.viewer, 0),
            &menu,
            std::time::Instant::now(),
        )?
        .estimate;
    if estimate.worlds != 2
        || estimate.choices.len() != 2
        || estimate
            .choices
            .iter()
            .any(|c| c.scores.len() != 2 || c.scores.iter().any(|x| !x.is_finite()))
        || f.g.snapshot() != before
        || f.g.revision() != v.revision
        || f.pilot.probe() != draws
    {
        return Err("incomplete or mutating Mind-Meld search".into());
    }
    Ok((sample, estimate))
}

// Import an explicit completion from P1's perspective. The simulated P0
// must be able to spend blue mana on a red spell that P1 cannot inspect.
fn use_hidden(a: &Loaded, f: &Rig, v: &Observation) -> Result<()> {
    let pos = f.g.search_position(P1, v.revision)?;
    let mut c = f.complete(v, "Island", &[], &[])?;
    for ((marker, _), name) in f.track[1]
        .own_exiles()
        .into_iter()
        .zip(["Shock", "Mountain"])
    {
        let library = &mut c.seats[1].library;
        let j = library
            .iter()
            .position(|x| *x == card(name))
            .ok_or("fixture exile inventory")?;
        c.exiled.push((marker, library.swap_remove(j)));
    }
    let mut missing = c.clone();
    missing.exiled.pop();
    let mut duplicate = c.clone();
    duplicate.exiled[1].0 = c.exiled[0].0;
    let mut unknown = c.clone();
    unknown.exiled[0].0 = u64::MAX;
    let mut excess = c.clone();
    excess.exiled[0].1 = card("Forest");
    for bad in [missing, duplicate, unknown, excess] {
        if Game::from_hypothesis(&pos, bad).is_ok() {
            return Err("invalid exile completion admitted".into());
        }
    }
    let mut branch = f.from(Game::from_hypothesis(&pos, c)?);
    permissions(&branch.g, [2, 1])?;
    let before = branch.reach(a, |v| v.viewer == P0 && v.decision == "priority", |_| None)?;
    let shock = before
        .objects
        .iter()
        .find(|o| o.zone == Zone::Exile && o.card == card("Shock"))
        .ok_or("sampled Shock missing")?
        .reference;
    let mut survivors = branch.g.search_exiles(P0)?;
    survivors.retain(|x| x.visible != Some(shock));
    branch.apply(&before, AnnounceExile { card: shock.card })?;
    let after = branch.reach(
        a,
        |v| v.decision == "priority" && v.stack.is_empty(),
        target,
    )?;
    permissions(&branch.g, [1, 1])?;
    if after.players[1].life != 18
        || !after
            .objects
            .iter()
            .any(|o| o.zone == Zone::Graveyard && o.card == card("Shock") && o.owner == P1)
        || branch.g.search_exiles(P0)? != survivors
    {
        return Err("off-color exile play or permission cleanup failed".into());
    }
    branch.g.search_position(after.viewer, after.revision)?;
    Ok(())
}

pub(super) fn run(a: &Loaded) -> Result<()> {
    let mut f = deal(a, false)?;
    let mut twin = deal(a, true)?;
    let ours = f.see(a)?;
    let cast = take(&ours, |x| matches!(x, AnnounceExile { .. })).ok_or("no exile cast")?;
    let (sample, _) = score(a, &mut f, &ours, cast)?;
    let first = sample.search_exiles(P0)?;
    let mut repeat = f.from(sample);
    let root = repeat.g.observe(P0);
    let again = resolve(a, &mut repeat, &root)?;
    permissions(&repeat.g, [4, 2])?;
    if !repeat.g.search_exiles(P0)?.starts_with(&first) {
        return Err("repeated Mind-Meld changed prior markers".into());
    }
    repeat.g.search_position(P0, again.revision)?;

    f.apply(&ours, Pass)?;
    twin.apply(&twin.g.observe(P0), Pass)?;
    let v = f.see(a)?;
    let other = twin.see(a)?;
    if v.viewer != P1
        || json!(v) != json!(other)
        || f.g.search_exiles(P1)? != twin.g.search_exiles(P1)?
        || f.track[1].events != twin.track[1].events
        || f.track[1].evidence.board != twin.track[1].evidence.board
    {
        return Err("unseen exile changed search inputs".into());
    }
    let action = play(&v, "Shock").ok_or("missing hand Shock")?;
    let (world, scores) = score(a, &mut f, &v, action.clone())?;
    let (mirror, other_scores) = score(a, &mut twin, &other, action)?;
    if world.snapshot() != mirror.snapshot() || scores != other_scores {
        return Err("unseen exile changed sampled world or paired scores".into());
    }
    use_hidden(a, &twin, &other)?;

    let pending = f.reach(
        a,
        |s| s.library_choice.is_some(),
        |s| play(s, "Temple of Mystery"),
    )?;
    if f.g.search_exiles(P1)?.len() != 3 || f.g.search_position(P1, pending.revision).is_ok() {
        return Err("private scry should still suspend search".into());
    }
    Ok(())
}
