//! Paired fixed-phase and tap-feature tests for the offline attack audit.
use super::*;

fn check(x: &leaf::Pair, v: &Observation) -> Result<()> {
    for i in 0..2 {
        let who = seat(i);
        let n = v
            .objects
            .iter()
            .filter(|o| {
                o.controller == who
                    && o.zone == Zone::Battlefield
                    && o.kinds & 1 != 0
                    && !o.tapped
                    && !o.keywords.contains(Keywords::CANT_BLOCK)
            })
            .count()
            .min(250);
        if x[i][23] != n as f32
            || x[i][31] != u8::from(v.active == who) as f32
            || x[i][32] != u8::from(v.actor == Some(who)) as f32
            || x[i][33] != v.turn as f32
            || x[i][43 + v.step as usize] != 1.
            || x[i][43..57].iter().sum::<f32>() != 1.
        {
            return Err("stale phase, seat or blocker count".into());
        }
    }
    Ok(())
}

// Split exactly the differences produced by setting the proposed creature
// untapped into general untapped power, attack readiness and blocking.
// [40] is ready lethal for us, loss of unopposed lethal for the opponent.
fn variants(orig: leaf::Pair, ready: leaf::Pair, hero: usize) -> Result<[leaf::Pair; 8]> {
    let mut variants = [orig; 8];
    for i in 0..2 {
        for j in 0..leaf::WIDTH {
            if orig[i][j] == ready[i][j] {
                continue;
            }
            let bit = match (i == hero, j) {
                (true, 7 | 20) => 1,
                (true, 21 | 22 | 40) => 2,
                (true, 23 | 24 | 60 | 61) | (false, 40 | 41) => 4,
                _ => {
                    return Err(format!(
                        "unexpected change from untapping seat {i} feature {j}"
                    ));
                }
            };
            for (mask, v) in variants.iter_mut().enumerate() {
                if mask & bit != 0 {
                    v[i][j] = ready[i][j];
                }
            }
        }
    }
    Ok(variants)
}

struct Snapshot {
    x: Option<leaf::Pair>,
    ready: Option<leaf::Pair>,
    tapped: Option<bool>,
    values: [f64; 8],
    old: [f64; 2],
    phase: String,
}

fn snapshot(
    line: &Line,
    view: Option<Observation>,
    root: &Observation,
    source: rustmage::ObjectRef,
    assets: &Loaded,
    old: &ValueNet,
) -> Result<Snapshot> {
    let Some(mut view) = view else {
        let z = line.terminal()?;
        return Ok(Snapshot {
            x: None,
            ready: None,
            tapped: None,
            values: [z; 8],
            old: [z; 2],
            phase: "terminal".into(),
        });
    };
    let hero = line.hero;
    if view.revision != line.game.revision() {
        return Err("wrong leaf revision".into());
    }
    let core = &assets.core;
    let x = core.projection.pair(&line.game, &view);
    check(&x, &view)?;
    let tapped = view
        .objects
        .iter_mut()
        .find(|o| {
            o.reference == source
                && o.controller == hero
                && o.zone == Zone::Battlefield
                && o.kinds & 1 != 0
        })
        .map(|o| {
            let b = o.tapped;
            o.tapped = false;
            b
        });
    let ready = if tapped == Some(true) {
        core.projection.pair(&line.game, &view)
    } else {
        x
    };
    let inputs = variants(x, ready, hero.index())?;
    let net = &assets.models.sampled;
    let values = if x != ready {
        net.batch(&inputs, hero)?
            .try_into()
            .map_err(|_| "missing values")?
    } else {
        [net.batch(&[x], hero)?[0]; 8]
    };
    let scores = old.batch(&[x, ready], hero)?;
    Ok(Snapshot {
        x: Some(x),
        ready: Some(ready),
        tapped,
        values,
        old: [scores[0], scores[1]],
        phase: format!("+{} {:?}", view.turn - root.turn, view.step),
    })
}

// On the attack side, make a third input with the tap features of a
// vigilant attacker. Keep a pair only if all remaining feature differences
// are opposing life, life lost, and thresholds derived from that life.
fn trade(attack: &Snapshot, hold: &Snapshot, hero: usize) -> Option<Value> {
    let a = attack.ready?;
    let h = hold.x?;
    if attack.tapped != Some(true) || hold.tapped != Some(false) {
        return None;
    }
    let damage = h[1 - hero][0] - a[1 - hero][0];
    if damage <= 0. || a[1 - hero][36] - h[1 - hero][36] != damage {
        return None;
    }
    for i in 0..2 {
        for j in 0..leaf::WIDTH {
            if a[i][j] != h[i][j]
                && !matches!(
                    (i == hero, j),
                    (false, 0 | 36 | 37 | 38) | (true, 40 | 41 | 42 | 63)
                )
            {
                return None;
            }
        }
    }
    Some(
        json!({"life":damage,"held":hold.values[0],"attack":attack.values[0],"untapped":attack.values[7],
        "former":[hold.old[0],attack.old[0],attack.old[1]],"subgroups":attack.values}),
    )
}

// Capture public consequences from the attacking player's view. A block
// alone cannot establish a trade: damage, death triggers and token copies
// can leave very different boards by the second main phase.
pub(super) fn board(view: &Observation) -> Value {
    let objects: Vec<_> = view
        .objects
        .iter()
        .filter(|o| matches!(o.zone, Zone::Battlefield | Zone::Graveyard))
        .map(|o| {
            let hidden = view
                .face_down_permanents
                .iter()
                .any(|x| x.object == o.reference);
            json!({
                "name": if hidden { "Face down" } else { o.name },
                "id": o.id, "zone": o.zone, "owner": o.owner.index(),
                "controller": o.controller.index(), "token": o.token.is_some(),
                "creature": o.kinds & 1 != 0, "power": o.power, "toughness": o.toughness,
                "tapped": o.tapped, "sick": o.summoning_sick, "damage": o.damage,
            })
        })
        .collect();
    json!({"turn":view.turn, "step":view.step, "objects":objects,
           "life":view.players.each_ref().map(|p| p.life)})
}

struct Stage {
    rows: Vec<Vec<Snapshot>>,
    errors: Vec<String>,
}
impl Stage {
    fn record(
        &mut self,
        world: &[Line],
        view: Vec<Option<Observation>>,
        root: &Observation,
        source: rustmage::ObjectRef,
        assets: &Loaded,
        old: &ValueNet,
    ) -> Result<()> {
        self.rows.push(
            world
                .iter()
                .zip(view)
                .map(|(line, v)| snapshot(line, v, root, source, assets, old))
                .collect::<Result<_>>()?,
        );
        Ok(())
    }
    fn report(&self, case: &Case, compare: bool) -> Result<Value> {
        let k = case.cfg.search.worlds;
        if self.rows.len() != k {
            return Ok(json!({"complete":self.rows.len(),"errors":self.errors}));
        }
        let to_scores = |f: &dyn Fn(&Snapshot) -> f64| -> Vec<Vec<f64>> {
            (0..case.ids.len())
                .map(|j| self.rows.iter().map(|row| f(&row[j])).collect())
                .collect()
        };
        let baseline = to_scores(&|x| x.values[0]);
        let old = case.decide(&to_scores(&|x| x.old[0]))?;
        let verdict = case.decide(&baseline)?;
        let mut variants = vec![];
        for i in 0..8 {
            let r = case.decide(&to_scores(&|x| x.values[i]))?;
            variants.push(json!({"pick":r.chosen,"gap":r.q[1]-r.q[0]}));
        }
        let mut trades = vec![];
        for (j, row) in self.rows.iter().enumerate() {
            if compare && let Some(mut value) = case.scored_trade(row)? {
                value["world"] = json!(j);
                trades.push(value);
            }
        }
        let phases: Vec<_> = self
            .rows
            .iter()
            .map(|r| [&r[0].phase, &r[1].phase])
            .collect();
        Ok(
            json!({"complete":k,"gap":verdict.q[1]-verdict.q[0],"pick":verdict.chosen,
            "original_gap":old.q[1]-old.q[0],"original_pick":old.chosen,
            "scores":baseline,"variants":variants,"trades":trades,"phases":phases}),
        )
    }
}
impl Case<'_, '_> {
    /// After accepting a matched pair, isolate the contribution of
    /// "life lost this turn". Keep the new life total and threshold flags.
    fn scored_trade(&self, row: &[Snapshot]) -> Result<Option<Value>> {
        let hero = self.menu.actor;
        let Some(mut sample) = trade(&row[0], &row[1], hero.index()) else {
            return Ok(None);
        };
        let i = hero.other().index();
        let mut life = row[0].ready.unwrap();
        let held = row[1].x.unwrap();
        life[i][36] = held[i][36];
        sample["held_life"] = json!(held[i][0]);
        sample["total_only"] = json!(self.assets.models.sampled.batch(&[life], hero)?[0]);
        sample["former_total_only"] = json!(self.old.batch(&[life], hero)?[0]);
        Ok(Some(sample))
    }

    /// The comparison sample includes *every proposal*, even if search
    /// did not run. The player is never given a peek at registered hands.
    pub(super) fn immediate(&self, stopped: bool) -> Result<Value> {
        let cfg = &self.cfg.search;
        let root = self.worlds.view();
        let hero = self.menu.actor;
        let proposed = root
            .objects
            .iter()
            .find(|o| o.id == self.attacker)
            .ok_or("missing proposed attacker")?;
        let core = &self.assets.core;
        let mut scratch = Scratch::default();
        let mut queue = Batch::default();
        let budget = Budget {
            depth: cfg.depth,
            horizon: cfg.horizon,
            steps: cfg.steps,
            deadline: None,
            cancelled: None,
        };
        let mut trades = vec![];
        let mut errors = vec![];
        for k in 0..cfg.worlds {
            let trial = catch_engine(|| {
                let seed = stream(self.stream, k as u64);
                let (game, deck) = self.worlds.build_with_deck(stream(seed, 0), false)?;
                let mut lines = vec![];
                for &id in &self.ids[..2] {
                    let mut l = Line::start(
                        &game,
                        root,
                        self.simulation,
                        &self.menu.actions[id],
                        stream(seed, 1),
                    )?;
                    l.names = self.worlds.line_names(deck);
                    l.until = Some((root.turn, Step::Main2));
                    lines.push(l);
                }
                let views = rollout::batch(
                    &mut lines,
                    &mut [Flat, Flat],
                    core,
                    &mut scratch,
                    &mut queue,
                    budget,
                    false,
                )?;
                if views.iter().flatten().any(|v| {
                    v.turn != root.turn
                        || v.step != Step::Main2
                        || v.active != hero
                        || v.actor != Some(hero)
                        || !v.stack.is_empty()
                        || !leaf::boundary(v)
                }) {
                    return Err("missing postcombat boundary".into());
                }
                let pair = lines
                    .iter()
                    .zip(views)
                    .map(|(l, v)| snapshot(l, v, root, proposed.reference, self.assets, self.old))
                    .collect::<Result<Vec<_>>>()?;
                self.scored_trade(&pair)
            });
            match trial {
                Ok(Some(mut entry)) => {
                    entry["world"] = json!(k);
                    trades.push(entry);
                }
                Ok(None) => {}
                Err(reason) => errors.push(json!({"world":k,"reason":reason})),
            }
        }
        Ok(
            json!({"revision":self.menu.revision,"turn":root.turn,"seat":hero.index(),"attacker":proposed.name,
            "power":proposed.power,"toughness":proposed.toughness,"life":[root.players[hero.index()].life,root.players[hero.other().index()].life],
            "stopped":stopped,"trades":trades,"errors":errors,"complete":cfg.worlds-errors.len()}),
        )
    }

    pub(super) fn timing(&self, gap: f64, include_boards: bool) -> Result<Value> {
        let cfg = &self.cfg.search;
        let root = self.worlds.view();
        let hero = self.menu.actor;
        let proposal = root
            .objects
            .iter()
            .find(|o| o.id == self.attacker)
            .ok_or("missing proposal")?;
        if proposal.tapped
            || root.objects.iter().any(|o| {
                o.controller != hero
                    && !o.phased_out
                    && o.zone == Zone::Battlefield
                    && o.kinds & 1 != 0
            })
        {
            return Err("unexpected root board".into());
        }
        let source = proposal.reference;
        let stages = [
            ("normal", None),
            ("postcombat", Some((root.turn, Step::Main2))),
            ("reply", Some((root.turn + 1, Step::Main1))),
            ("reply_end", Some((root.turn + 1, Step::End))),
            ("untap", Some((root.turn + 2, Step::Main1))),
        ];
        let mut boards = Vec::new();
        let mut panels = stages.each_ref().map(|_| Stage {
            rows: vec![],
            errors: vec![],
        });
        let core = &self.assets.core;
        let mut scratch = Scratch::default();
        let mut queue = Batch::default();
        let budget = Budget {
            depth: cfg.depth,
            horizon: cfg.horizon,
            steps: cfg.steps,
            deadline: None,
            cancelled: None,
        };
        for k in 0..cfg.worlds {
            let seed = stream(self.stream, k as u64);
            let (game, deck) = self.worlds.build_with_deck(stream(seed, 0), false)?;
            let mut replay = Vec::new();
            for &id in &self.ids {
                let mut line = Line::start(
                    &game,
                    root,
                    self.simulation,
                    &self.menu.actions[id],
                    stream(seed, 1),
                )?;
                line.names = self.worlds.line_names(deck);
                replay.push(line);
            }
            let mut normal = replay.clone();
            let mut controls: Vec<_> = replay.iter().map(|_| Flat).collect();
            for (idx, (_, target)) in stages.iter().copied().enumerate() {
                let lines = if idx == 0 { &mut normal } else { &mut replay };
                for line in lines.iter_mut() {
                    line.until = target;
                }
                let result = catch_engine(|| {
                    let views = rollout::batch(
                        lines,
                        &mut controls,
                        core,
                        &mut scratch,
                        &mut queue,
                        budget,
                        false,
                    )?;
                    if let Some((turn, step)) = target {
                        let active = if turn == root.turn + 1 {
                            hero.other()
                        } else {
                            hero
                        };
                        if views.iter().flatten().any(|v| {
                            v.turn != turn
                                || v.step != step
                                || v.active != active
                                || v.actor != Some(active)
                                || !v.stack.is_empty()
                                || !leaf::boundary(v)
                        }) {
                            return Err("could not match requested boundary".into());
                        }
                    }
                    Ok(views)
                });
                let v = match result {
                    Ok(v) => v,
                    Err(e) if idx != 0 => {
                        for s in &mut panels[idx..] {
                            s.errors.push(format!("world {k}: {e}"));
                        }
                        break;
                    }
                    Err(e) => return Err(e),
                };
                if include_boards {
                    let pair: Vec<_> = lines
                        .iter()
                        .take(2)
                        .map(|line| board(&line.game.observe(hero)))
                        .collect();
                    boards.push(json!({"world": k, "cutoff": stages[idx].0,
                            "attack": pair[0], "hold": pair[1]}));
                }
                panels[idx].record(lines, v, root, source, self.assets, self.old)?;
            }
        }
        let mut rows = BTreeMap::new();
        for ((name, _), panel) in stages.iter().zip(&panels) {
            rows.insert(*name, panel.report(self, *name == "postcombat")?);
        }
        if rows["normal"]["pick"] != 1
            || (rows["normal"]["gap"].as_f64().ok_or("score missing")? - gap).abs() > 1e-12
        {
            return Err("timing comparison failed to match the original decision".into());
        }
        let mut out = json!({"turn":root.turn,"revision":self.menu.revision,"seat":hero.index(),"attacker":proposal.name,
            "power":proposal.power,"toughness":proposal.toughness,"gap":gap,
            "original_pick":rows["normal"]["original_pick"],"timing":rows});
        if include_boards {
            out["board_at_proposal"] = board(root);
            out["attacker_id"] = json!(self.attacker);
            out["boards"] = Value::Array(boards);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tap_feature_importance_keeps_attack_and_defense_separate() {
        let x = [[0.; leaf::WIDTH]; 2];
        let mut y = x;
        y[1][20] = 2.;
        y[1][22] = 1.;
        y[1][40] = 1.;
        y[1][61] = 3.;
        y[0][40] = 1.;
        let all = variants(x, y, 1).unwrap();
        assert_eq!(all[0], x);
        assert_eq!(all[7], y);
        assert_eq!(all[2][1][40], 1.);
        assert_eq!(all[2][0][40], 0.);
        assert_eq!(all[4][0][40], 1.);
        assert_eq!(all[4][1][22], 0.);
        y[1][0] = 1.;
        assert!(variants(x, y, 1).is_err());
    }
    #[test]
    fn rejects_different_cards_or_life_totals_without_matching_loss() {
        let make = |tapped| Snapshot {
            x: Some([[0.; leaf::WIDTH]; 2]),
            ready: Some([[0.; leaf::WIDTH]; 2]),
            tapped: Some(tapped),
            values: [0.; 8],
            old: [0.; 2],
            phase: "".into(),
        };
        let mut a = make(true);
        let mut b = make(false);
        b.x.as_mut().unwrap()[1][0] = 1.;
        assert!(trade(&a, &b, 0).is_none());
        a.ready.as_mut().unwrap()[1][36] = 1.;
        assert!(trade(&a, &b, 0).is_some());
        b.x.as_mut().unwrap()[1][leaf::HAND] = 1.;
        assert!(trade(&a, &b, 0).is_none());
    }
}
