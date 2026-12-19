//! Rebuild the learning curves from accepted round receipts. Missing
//! holdouts remain blank and percentages are fractions in both data files.
use crate::{Result, io};
use serde_json::{Value, json};
use std::{fmt::Write, fs, path::Path};

fn ratio(a: &Value, b: &Value) -> Option<f64> {
    let (a, b) = (a.as_f64()?, b.as_f64()?);
    (b > 0.).then(|| a / b)
}

fn metrics(receipt: &Value, round: u64, games: u64) -> Value {
    let col = &receipt["collection"];
    let ppo = &receipt["learn"]["ppo"];
    let epoch = ppo["epochs"]
        .as_array()
        .and_then(|a| a.last())
        .unwrap_or(&Value::Null);
    let belief = &receipt["learn"]["belief"];
    let leaf = &receipt["value"];
    let mut row = json!({
        "round":round, "games":games,
        "starts":col["starts"], "finished":col["finished"],
        "decisions":ppo["decisions"], "factors":ppo["factors"],
        "collection_seconds":col["seconds"], "ppo_seconds":ppo["seconds"], "belief_seconds":belief["seconds"],
        "belief_loss":belief["loss"], "belief_lr":belief["learning_rate"],
        "games_min":ratio(&col["finished"],&col["seconds"]).map(|x|60.*x),
        "unfinished":ratio(&col["finished"],&col["starts"]).map(|x|1.-x),
        "attempts":col["attempts"], "overrides":col["overrides"],
        "attempt_rate":ratio(&col["attempts"],&col["decisions"]),
        "completion_rate":ratio(&ppo["completed"],&ppo["attempts"]),
        "override_rate":ratio(&col["overrides"],&col["decisions"]),
        "override_advantage":ppo["mean_override_advantage"], "retain_advantage":ppo["mean_retain_advantage"],
        "critic_mse_before":ppo["parity"]["pre_value_mse"],
        "explained_variance":ppo["parity"]["pre_explained_variance"],
        "max_probability_error":ppo["parity"]["max_abs_probability"],
        "native_exact_options":ppo["parity"]["cpu_bit_exact_options"],
        "raw_gpu_probability_error":ppo["parity"]["raw_gpu_abs_probability"],
        "raw_gpu_logp_error":ppo["parity"]["raw_gpu_abs_all_log"],
        "max_logp_error":ppo["parity"]["max_abs_logp"],
        "leaf_temperature":leaf["temperature"], "leaf_ece":leaf["validation"]["ece"],
    });
    for key in [
        "actor_loss",
        "critic_loss",
        "entropy",
        "clip_fraction",
        "mean_kl",
        "max_kl",
        "kl_from_control",
        "actor_lr",
        "critic_lr",
    ] {
        row[key] = epoch[key].clone();
    }
    for key in ["brier", "accuracy", "log_loss"] {
        for (name, source) in [("candidate", "validation"), ("live", "current")] {
            row[format!("leaf_{name}_{key}")] = leaf[source]["combined"][key].clone();
        }
    }
    for key in [
        "count_brier",
        "hand_nll",
        "uniform_nll",
        "copy_ce",
        "family_ce",
        "slot_ce",
    ] {
        row[format!("self_play_{key}")] = belief["self_play"]["after"]["all"][key].clone();
    }
    for (name, arm) in [
        ("candidate", "adapted"),
        ("uniform", "uniform"),
        ("live", "old"),
    ] {
        let test = &receipt["reader_test"]["self_play"]["strata"]["all"][arm];
        row[format!("self_play_{name}_hand")] = test[0].clone();
        row[format!("self_play_{name}_deck")] = test[2].clone();
    }
    for source in ["control", "swap", "actor"] {
        let report = &receipt[if source == "actor" {
            "actor_only"
        } else {
            source
        }];
        for (i, k) in ["score", "low", "high"].iter().enumerate() {
            row[format!("{source}_{k}")] = report["score_and_95pct"][i].clone();
        }
        for k in [
            "games",
            "wins",
            "losses",
            "draws",
            "unfinished",
            "natural_score",
        ] {
            row[format!("{source}_{k}")] = report["results"][k].clone();
        }
    }
    row
}

const BLUE: &str = "#145fab";
const ORANGE: &str = "#b85819";
const TEAL: &str = "#00796b";
const INK: &str = "#182f47";

struct Panel<'a> {
    title: &'a str,
    note: &'a str,
    key: &'a str,
    compare: Option<&'a str>,
    percent: bool,
}

fn draw_panel(svg: &mut String, rows: &[Value], index: usize, p: Panel<'_>) {
    let x = 32 + index % 3 * 390;
    let y = 130 + index / 3 * 208;
    let xmax = rows.last().unwrap()["games"].as_f64().unwrap();
    let interval = p.key == "control_score";
    let value = |r: &Value, key: &str| r[key].as_f64().filter(|x| x.is_finite());
    let points = |key: &str| {
        rows.iter()
            .filter_map(|r| Some((r["games"].as_f64()?, value(r, key)?)))
            .collect::<Vec<_>>()
    };
    let main = points(p.key);
    let other = p.compare.map(points).unwrap_or_default();
    write!(svg,r#"<g transform="translate({x},{y})"><rect width="374" height="192" rx="10" fill="white"/><text x="16" y="26" font-size="15" font-weight="700" fill="{INK}">{}</text><text x="16" y="46" font-size="11">{}</text>"#,p.title,p.note).unwrap();
    let Some(&(at, last)) = main.last() else {
        svg.push_str(r#"<text x="187" y="120" text-anchor="middle" font-size="13">Awaiting first measurement</text></g>"#);
        return;
    };
    let mut bounds = (last, last);
    for &(_, v) in main.iter().chain(&other) {
        bounds = (bounds.0.min(v), bounds.1.max(v));
    }
    if interval {
        bounds = (bounds.0.min(0.5), bounds.1.max(0.5));
        for (_, v) in points("control_low")
            .into_iter()
            .chain(points("control_high"))
        {
            bounds = (bounds.0.min(v), bounds.1.max(v));
        }
    }
    let gap = (bounds.1 - bounds.0).max(0.001).max(last.abs() * 0.01);
    let (lo, hi) = (bounds.0 - gap * 0.1, bounds.1 + gap * 0.1);
    let px = |v: f64| 72. + 282. * v / xmax;
    let py = |v: f64| 154. - 88. * (v - lo) / (hi - lo);
    let label = |v: f64| {
        if p.percent {
            // Round in basis points before formatting half-point match scores.
            format!("{:.2}%", (10_000. * v).round() / 100.)
        } else if v.abs() >= 10. {
            format!("{v:.1}")
        } else if v.abs() >= 0.01 {
            format!("{v:.3}")
        } else {
            format!("{v:.5}")
        }
    };
    let color = if interval { TEAL } else { BLUE };
    write!(svg,r#"<text x="356" y="26" font-size="14" font-weight="700" text-anchor="end" fill="{color}">{}</text>"#,label(last)).unwrap();
    for v in [lo, (lo + hi) * 0.5, hi] {
        let h = py(v);
        write!(svg,r##"<path stroke="#e0e8ed" d="M72 {h:.1}h282"/><text x="64" y="{:.1}" text-anchor="end">{}</text>"##,h+4.,label(v)).unwrap();
    }
    if interval {
        write!(
            svg,
            r##"<path stroke="#687883" stroke-dasharray="4 3" d="M72 {:.1}h282"/>"##,
            py(0.5)
        )
        .unwrap();
        for r in rows {
            if let (Some(a), Some(b)) = (value(r, "control_low"), value(r, "control_high")) {
                let x = px(r["games"].as_f64().unwrap());
                write!(svg,r#"<path d="M{x:.1} {:.1}V{:.1}" stroke="{TEAL}" stroke-width="3" opacity=".45"/>"#,py(a),py(b)).unwrap();
            }
        }
    }
    for (samples, c, dash) in [(&other, ORANGE, "5 3"), (&main, color, "none")] {
        if samples.is_empty() {
            continue;
        }
        write!(svg,r#"<polyline fill="none" stroke="{c}" stroke-width="1.8" stroke-dasharray="{dash}" stroke-linejoin="round" points=""#).unwrap();
        for &(game, v) in samples {
            write!(svg, "{:.1},{:.1} ", px(game), py(v)).unwrap();
        }
        svg.push_str("\"/>");
        for &(game, v) in samples {
            let radius = if samples.len() > 25 { 1.5 } else { 3. };
            write!(svg,r#"<circle cx="{:.1}" cy="{:.1}" r="{radius}" fill="{c}"><title>{game} games · {}</title></circle>"#,px(game),py(v),label(v)).unwrap();
        }
    }
    write!(svg,r#"<text x="72" y="177">0</text><text x="354" y="177" text-anchor="end">{xmax} games</text>"#).unwrap();
    if at < xmax {
        write!(
            svg,
            r#"<text x="203" y="177" text-anchor="middle">Last at {at}</text>"#
        )
        .unwrap();
    }
    svg.push_str("</g>");
}

fn curves(rows: &[Value]) -> String {
    let end = rows.last().unwrap();
    let panels = [
        (
            "Score vs Control",
            "95% intervals by deal · parity at 50%",
            "control_score",
            None,
            true,
        ),
        (
            "Policy loss",
            "PPO objective · final accepted epoch",
            "actor_loss",
            None,
            false,
        ),
        (
            "Critic loss",
            "Mean squared error · final accepted epoch",
            "critic_loss",
            None,
            false,
        ),
        (
            "Policy change",
            "Mean KL from the previous actor",
            "mean_kl",
            None,
            false,
        ),
        (
            "Policy entropy",
            "Nats per proposal",
            "entropy",
            None,
            false,
        ),
        (
            "Clipped proposals",
            "Fraction outside the PPO clip range",
            "clip_fraction",
            None,
            true,
        ),
        (
            "Explained variance",
            "Critic before the update",
            "explained_variance",
            None,
            true,
        ),
        (
            "Search evaluator",
            "Validation Brier score · dashed live evaluator",
            "leaf_candidate_brier",
            Some("leaf_live_brier"),
            false,
        ),
        (
            "Outcome accuracy",
            "Validation · dashed live evaluator",
            "leaf_candidate_accuracy",
            Some("leaf_live_accuracy"),
            true,
        ),
        (
            "Reader loss",
            "Training objective per self-play position",
            "belief_loss",
            None,
            false,
        ),
        (
            "Self-play hand prediction",
            "Hand log loss · dashed uniform allocation",
            "self_play_hand_nll",
            Some("self_play_uniform_nll"),
            false,
        ),
        (
            "Deck counts",
            "Self-play Brier score",
            "self_play_count_brier",
            None,
            false,
        ),
        (
            "Deck family prediction",
            "Validation cross entropy on self-play games",
            "self_play_family_ce",
            None,
            false,
        ),
        (
            "Self-play hand recovery",
            "Overlap by card name · dashed uniform",
            "self_play_candidate_hand",
            Some("self_play_uniform_hand"),
            true,
        ),
        (
            "Deck recovery",
            "Self-play overlap · dashed live reader",
            "self_play_candidate_deck",
            Some("self_play_live_deck"),
            true,
        ),
        (
            "Search overrides",
            "Per trainable decision",
            "override_rate",
            None,
            true,
        ),
        (
            "Unfinished games",
            "Fraction of training starts",
            "unfinished",
            None,
            true,
        ),
        (
            "Collection speed",
            "Finished training games per minute",
            "games_min",
            None,
            false,
        ),
    ];
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1218 1410" width="1218" height="1410" font-family="system-ui, sans-serif" fill="#506478" font-size="11">
        <title>Belief search learning curves, Raytracer</title><rect width="1218" height="1410" fill="#eef3f6"/>
        <text x="34" y="48" fill="{INK}" font-size="28" font-weight="700">Belief search · self-play training</text>
        <text x="1180" y="46" text-anchor="end" font-size="20" fill="{TEAL}" font-weight="700">{} training games</text>
        <text x="34" y="78" font-size="14">Raytracer · round {} · shared horizontal axis shows completed training games</text>
        <text x="34" y="103" font-size="12">Values show the latest measurement. Dashed orange lines are comparisons. Holdout points appear only when evaluated.</text>"##,
        end["games"], end["round"]
    );
    for (index, (title, note, key, compare, percent)) in panels.into_iter().enumerate() {
        draw_panel(
            &mut svg,
            rows,
            index,
            Panel {
                title,
                note,
                key,
                compare,
                percent,
            },
        );
    }
    svg.push_str("</svg>\n");
    svg
}

fn publish(work: &Path, name: &str, bytes: impl AsRef<[u8]>) -> Result<()> {
    let stage = work.join(format!(".{name}.{}.tmp", std::process::id()));
    fs::write(&stage, bytes).map_err(io)?;
    fs::rename(stage, work.join(name)).map_err(io)
}

// A resumed learner can reuse an entire collection from a prior run.
// In that case the retry timer only measures reopening the existing files.
// Use the preserved duration only if schedule and all counts agree.
fn collection_time(receipt: &mut Value, record: &Value) -> Result<()> {
    let old = &record["collection"];
    if old.is_null() {
        return Ok(());
    }
    if !record["schedule"].is_string() || record["schedule"] != receipt["schedule"] {
        return Err("continuation schedule does not match round".into());
    }
    let current = &mut receipt["collection"];
    for k in [
        "finished",
        "starts",
        "decisions",
        "attempts",
        "completed",
        "overrides",
        "per_seat",
        "reasons",
        "steps",
        "bytes",
    ] {
        if current[k].is_null() || old[k] != current[k] {
            return Err(format!("continuation collection count mismatch: {k}"));
        }
    }
    let previous = old["seconds"]
        .as_f64()
        .filter(|t| t.is_finite() && *t > 0.)
        .ok_or("missing original collection time")?;
    if previous > current["seconds"].as_f64().unwrap_or(0.) {
        current["seconds"] = old["seconds"].clone();
    }
    Ok(())
}

pub(crate) fn chart(work: &Path) -> Result<()> {
    chart_to(work, work)
}

pub(crate) fn chart_to(work: &Path, out: &Path) -> Result<()> {
    let continuation = work.join("continuation.json");
    let prior: Value = if continuation.try_exists().map_err(io)? {
        crate::net::json(continuation)?
    } else {
        Value::Null
    };
    let mut games = 0u64;
    let mut rows = vec![];
    for round in 1..=125u64 {
        let path = work.join(format!("round-{round:03}/receipt.json"));
        if !path.try_exists().map_err(io)? {
            break;
        }
        let mut receipt: Value = crate::net::json(path)?;
        collection_time(&mut receipt, &prior["rounds"][round.to_string()])?;
        if receipt["round"].as_u64() != Some(round) {
            return Err(format!("misnumbered round receipt {round}"));
        }
        games += receipt["training_games"]
            .as_u64()
            .filter(|&k| k > 0)
            .ok_or("missing training game count")?;
        rows.push(metrics(&receipt, round, games));
    }
    if rows.is_empty() {
        return Ok(());
    }
    let mut keys = vec!["round", "games"];
    keys.extend(
        rows[0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .filter(|k| !matches!(*k, "round" | "games")),
    );
    let mut csv = keys.join(",");
    csv.push('\n');
    for r in &rows {
        for (i, key) in keys.iter().enumerate() {
            if i != 0 {
                csv.push(',');
            }
            if r[*key].is_number() {
                write!(csv, "{}", r[*key]).unwrap();
            }
        }
        csv.push('\n');
    }
    fs::create_dir_all(out).map_err(io)?;
    publish(out, "metrics.csv", csv)?;
    publish(
        out,
        "metrics.json",
        serde_json::to_vec(&rows).map_err(|e| e.to_string())?,
    )?;
    publish(out, "curves.svg", curves(&rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_uses_matching_recovered_batch_only() {
        let mut receipt = json!({"schedule":"same","collection":{"finished":800,"starts":827,"decisions":1100,"attempts":560,"completed":500,"overrides":25,"per_seat":[240,320],"reasons":{"timeout":27},"steps":1200,"bytes":13800,"seconds":0.016}});
        let mut earlier = receipt.clone();
        earlier["collection"]["seconds"] = json!(1200.);
        collection_time(&mut receipt, &earlier).unwrap();
        assert_eq!(metrics(&receipt, 3, 2400)["games_min"], 40.);
        earlier["collection"]["decisions"] = json!(1099);
        assert!(collection_time(&mut receipt, &earlier).is_err());
        earlier["schedule"] = json!("other");
        assert!(collection_time(&mut receipt, &earlier).is_err());
    }

    #[test]
    fn half_points_round_at_the_requested_precision() {
        let svg = curves(&[json!({"games":100000,"round":125,"control_score":0.70675,
            "control_low":0.69865,"control_high":0.7151})]);
        assert!(svg.contains(">70.68%</text>"));
    }

    #[test]
    fn learning_curves_do_not_impute_missing_holdouts() {
        let mut receipt = json!({
            "collection":{"seconds":120.,"starts":120,"finished":100,"decisions":800,"overrides":40},
            "learn":{
                "ppo":{"epochs":[{"actor_loss":0.25},{"actor_loss":0.125}]},
                "belief":{"loss":1.25,"self_play":{"after":{"all":{"family_ce":0.75}}}}
            },
            "reader_test":{"self_play":{"strata":{"all":{"adapted":[0.25,0.7,0.65,0.8]}}}}
        });
        let first = metrics(&receipt, 1, 100);
        assert!(first["control_score"].is_null());
        assert_eq!(first["actor_loss"], 0.125);
        assert_eq!(first["games_min"], 50.);
        assert_eq!(first["override_rate"], 0.05);
        assert_eq!(first["belief_loss"], 1.25);
        assert_eq!(first["self_play_family_ce"], 0.75);
        assert!(first["self_play_hand_nll"].is_null());
        assert_eq!(first["self_play_candidate_deck"], 0.65);
        receipt["control"] = json!({"score_and_95pct":[0.55,0.5,0.59]});
        receipt["actor_only"] = json!({"score_and_95pct":[0.48,0.46,0.5],"results":{"games":5000}});
        let second = metrics(&receipt, 2, 200);
        assert_eq!(second["actor_score"], 0.48);
        assert_eq!(second["actor_games"], 5000);
        let svg = curves(&[first, second]);
        assert!(svg.contains(">55.00%</text>"));
        assert!(!svg.contains("NaN"));
        assert!(svg.ends_with("</svg>\n"));
    }
}
