//! Small export files retain the keys linking each aggregate to its setting.
use super::*;

fn triplet(a: &V, mult: f64) -> String {
    if a.is_null() {
        return ",,".to_string();
    }
    (0..3)
        .map(|i| format!("{:.5}", mult * a[i].as_f64().unwrap()))
        .collect::<Vec<_>>()
        .join(",")
}
fn rate(a: &V, b: &V, mult: f64) -> Check<f64> {
    Ok(mult * num(a)? as f64 / num(b)?.max(1) as f64)
}

pub(super) fn export(out: &Path, panels: &[Panel]) -> Check<()> {
    let costs = if out.join("cost.json").exists() {
        read(&out.join("cost.json"))?
    } else {
        V::Null
    };
    let table = |name: &str| -> Check<_> { Ok(BufWriter::new(fs::File::create(out.join(name))?)) };
    let mut s = table("scores.csv")?;
    let mut f = table("failures.csv")?;
    let mut p = table("activity.csv")?;
    let mut h = table("hashes.csv")?;
    let mut g = table("blunders.csv")?;
    let mut worlds = table("worlds.csv")?;
    writeln!(worlds, "id,worlds,completed_searches,fraction_pct")?;
    writeln!(
        s,
        "id,N,M,K,Kmax,wins,losses,draws,unfinished,score_pct,lo95_pct,hi95_pct,paired_pp,paired_lo95,paired_hi95,cost_x,cost_lo95,cost_hi95,measured_games,search_cpu_s_per_measured_game,opponent_search_cpu_s_per_measured_game,total_cpu_s_per_measured_game,median_ms,p95_ms,p99_ms,peak_mib,attempts,completed,overrides,open_proposals,open_canceled,open_added,lines,terminals,steps,autotap_dispatches,autotap_primitives"
    )?;
    writeln!(f, "id,group,reason,count")?;
    writeln!(p, "id,group,attempts,completed,overrides,search_cpu_s")?;
    writeln!(
        h,
        "id,protocol_sha256,games_sha256,result_sha256,v7_evidence_sha256"
    )?;
    writeln!(
        g,
        "id,side,games,policy_actions,flags,flags_per_1000_actions,decisions_changed,flags_at_changed_decisions"
    )?;
    for (j, x) in panels.iter().enumerate() {
        let a = &x.stats;
        let k = &a["settings"];
        let r = &a["results"];
        let w = &a["work_completed"];
        let search = &a["search"];
        for (k, v) in a["worlds"].as_object().context("missing world counts")? {
            writeln!(
                worlds,
                "{j},{k},{v},{:.5}",
                rate(v, &search["completed"], 100.)?
            )?;
        }
        let attacks = &a["open_attacks"];
        let lat = &a["latency_us"];
        let n = &a["cpu_rows"];
        let cost = &costs["timings"][j]["cost"];
        let direct = triplet(&a["score_and_95pct"], 100.);
        let paired = if j == 0 {
            "0,0,0".into()
        } else {
            triplet(&a["paired"], 1.)
        };
        write!(
            s,
            "{j},{},{},{},{},{},{},{},{},{direct},{paired},{},{n}",
            k[0],
            k[1],
            k[2],
            k[3],
            r["wins"],
            r["losses"],
            r["draws"],
            r["unfinished"],
            triplet(cost, 1.)
        )?;
        for key in ["cpu_us", "opponent_cpu_us", "game_cpu_us"] {
            write!(s, ",{:.5}", rate(&a[key], n, 1e-6)?)?;
        }
        for key in ["median", "p95", "p99"] {
            write!(s, ",{:.3}", num(&lat[key])? as f64 * 0.001)?;
        }
        write!(s, ",{:.2}", num(&a["peak_kib_max_child"])? as f64 / 1024.)?;
        for value in [
            &search["attempts"],
            &search["completed"],
            &search["changed"],
            &attacks["baseline_attacks"],
            &attacks["stopped"],
            &attacks["started"],
            &w["lines"],
            &w["terminal"],
            &w["steps"],
            &a["autotap_dispatches"],
            &a["autotap_primitives"],
        ] {
            write!(s, ",{}", num(value)?)?;
        }
        writeln!(s)?;
        for (kind, map) in [("game", &a["unfinished"]), ("search", &search["fallbacks"])] {
            for (reason, v) in map.as_object().context("no failures map")? {
                writeln!(
                    f,
                    "{j},{kind},\"{}\",{}",
                    reason.replace('"', "\"\""),
                    num(v)?
                )?;
            }
        }
        for (group, t) in a["phase_stats"].as_object().context("missing strata")? {
            writeln!(
                p,
                "{j},{group},{},{},{},{:.4}",
                t[0],
                t[1],
                t[2],
                num(&t[3])? as f64 * 1e-6
            )?;
        }
        writeln!(
            h,
            "{j},{},{},{},{}",
            string(&a["protocol_sha256"])?,
            string(&a["games_sha256"])?,
            string(&a["result_sha256"])?,
            a["evidence_sha256"].as_str().unwrap_or_default()
        )?;
        if !a["v7"].is_null() {
            for side in ["learner", "opponent"] {
                let e = &a["v7"]["exposure"][side];
                let m = &a["v7"]["metrics"][side];
                writeln!(
                    g,
                    "{j},{side},{},{},{},{:.6},{},{}",
                    m["games"],
                    e["policy_actions"],
                    m["total"],
                    rate(&m["total"], &e["policy_actions"], 1000.)?,
                    e["changed"],
                    e["flags_at_changed_decisions"]
                )?;
            }
        }
    }
    for f in [&mut s, &mut f, &mut p, &mut h, &mut g, &mut worlds] {
        f.flush()?;
    }
    Ok(())
}

pub(super) fn frontier(out: &Path, panels: &[Panel], b: &Bootstrap) -> Check<()> {
    let cost = read(&out.join("cost.json"))?;
    let t = &cost["timings"];
    let effort = |j: usize| t[j]["seconds"].as_f64().unwrap();
    let results: Vec<_> = panels.iter().map(|p| b.score(&p.score)).collect();
    let mut f = BufWriter::new(fs::File::create(out.join("frontier.csv"))?);
    writeln!(
        f,
        "set,id,previous_id,cost_x,score_pct,extra_cpu_s_per_2048,gain_pp,lo95,hi95,pp_per_doubling"
    )?;
    for kind in ["fixed", "all"] {
        let mut ids = (0..panels.len())
            .filter(|&j| {
                kind == "all" || panels[j].stats["settings"][2] == panels[j].stats["settings"][3]
            })
            .collect::<Vec<_>>();
        ids.sort_by(|&a, &c| {
            effort(a)
                .total_cmp(&effort(c))
                .then_with(|| results[c].1.total_cmp(&results[a].1))
        });
        let mut prev: Option<usize> = None;
        for j in ids {
            let (draws, x) = &results[j];
            let price = effort(j) / effort(0);
            if let Some(k) = prev {
                let (reference, y) = &results[k];
                if x <= y {
                    continue;
                }
                let samples: Vec<_> = draws.iter().zip(reference).map(|(u, v)| u - v).collect();
                let [gain, lo, hi] = ci(x - y, &samples);
                let ratio = effort(j) / effort(k);
                let slope = if ratio >= 1.1 {
                    format!("{:.4}", gain / ratio.log2())
                } else {
                    String::new()
                };
                let extra = effort(j) - effort(k);
                writeln!(
                    f,
                    "{kind},{j},{k},{price:.5},{x:.4},{extra:.4},{gain:.4},{lo:.4},{hi:.4},{slope}"
                )?;
            } else {
                writeln!(f, "{kind},{j},,{price:.5},{x:.4},,,,,")?;
            }
            prev = Some(j);
        }
    }
    Ok(f.flush()?)
}
