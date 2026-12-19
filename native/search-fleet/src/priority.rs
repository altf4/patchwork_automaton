//! Training-only dispatch order. The registered schedule is never permuted.
//! Evidence comes from completed earlier requests, never the current games.
use crate::wire;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn digest(data: &[u8]) -> String {
    wire::hex(&wire::sha(data))
}
fn number(v: &Value) -> Result<usize> {
    Ok(v.as_u64().context("missing unsigned number")? as usize)
}
pub fn round(job: &Value) -> Option<usize> {
    (job["kind"] == "train").then_some(())?;
    job["tag"]
        .as_str()?
        .strip_prefix("round-")?
        .parse::<usize>()
        .ok()
}
#[derive(Clone)]
pub struct Timing {
    pub host: usize,
    pub start: f64,
    pub end: f64,
    pub rejected: bool,
}
pub struct History {
    pub request: Value,
    pub games: Vec<Timing>,
    pub workers: Vec<(usize, f64, String)>,
    pub evidence: String,
}
impl History {
    fn load(d: &Path, before: usize) -> Result<Option<Self>> {
        let job = read(&d.join("request.json"))?;
        if round(&job).is_none_or(|n| n >= before) {
            return Ok(None);
        }
        let delivery = read(&d.join("delivery.json"))?;
        let complete = read(&d.join("complete.json"))?;
        let id = digest(&serde_json::to_vec(&job)?);
        ensure!(
            complete["paid"] == true
                && complete["id"] == id
                && delivery["id"] == id
                && delivery["resumed"] == 0,
            "interrupted or mismatched batch"
        );
        let target = number(&job["target"])?;
        let count = number(&delivery["starts"])?;
        let schedule = job["schedule"].as_array().context("schedule")?;
        ensure!(
            target > 0
                && count >= target
                && count <= target + target / 10
                && count <= schedule.len(),
            "invalid count"
        );
        let mut workers = vec![];
        let mut expected = vec![];
        for (k, w) in delivery["workers"]
            .as_array()
            .context("workers")?
            .iter()
            .enumerate()
        {
            let ready = w["started"].as_f64().context("worker not ready")?;
            let n = number(&w["cpus"])?;
            ensure!(
                w["id"] == k && n > 0 && w["finished"].is_number(),
                "interrupted worker"
            );
            let lease_path = d.join(format!("lease-{k}.json"));
            let sku = if w["host"] == "raytracer" {
                let local = read(&d.join("raytracer.json"))?;
                ensure!(
                    local["job"] == id
                        && local["id"] == k
                        && local["cpus"] == n
                        && n <= 24
                        && complete["raytracer_cpus"] == n
                        && w["clean"] == true
                        && complete["shapes"].as_array().is_some_and(|s| s.len() == k)
                        && !lease_path.exists(),
                    "interrupted or ambiguous on-premises worker"
                );
                format!("raytracer-{n}")
            } else {
                let lease = read(&lease_path)?;
                ensure!(
                    lease["cpus"] == n && lease["verified"].is_number(),
                    "interrupted lease"
                );
                lease["type"].as_str().context("worker type")?.to_owned()
            };
            workers.push((n, ready, sku));
            expected.push(number(&w["games"])?);
        }
        let issued = fs::read_to_string(d.join("dispatches.tsv"))?;
        let received = fs::read_to_string(d.join("arrivals.tsv"))?;
        let mut starts = vec![None; count];
        for s in issued.lines() {
            let mut it = s.split('\t');
            let i = it.next().context("index")?.parse::<usize>()?;
            let host = it.next().context("worker")?.parse::<usize>()?;
            let at = it.next().context("dispatch")?.parse::<f64>()?;
            ensure!(
                it.next().is_none()
                    && at.is_finite()
                    && host < workers.len()
                    && at + 0.001 >= workers[host].1
                    && i < count
                    && starts[i].replace((host, at)).is_none(),
                "ambiguous dispatch"
            );
        }
        let mut results = vec![None; count];
        let mut next = target;
        let mut bytes = 0;
        for s in received.lines() {
            let mut it = s.split('\t');
            let i = it.next().context("index")?.parse::<usize>()?;
            let host = it.next().context("worker")?.parse::<usize>()?;
            let end = it.next().context("receipt")?.parse::<f64>()?;
            let size = it.next().context("frame size")?.parse::<usize>()?;
            let status = it.next();
            ensure!(
                i < next && i < count && it.next().is_none() && results[i].is_none(),
                "ambiguous receipt"
            );
            let (k, start) = starts[i].context("missing dispatch")?;
            ensure!(
                host == k && end.is_finite() && end > start && expected[k] > 0,
                "bad timing"
            );
            // New logs record the admission flag. Historical compressed
            // rejections were < 230 B, while valid tapes were > 50 KiB.
            // Use a dead band for those logs and verify the exact failure
            // count, byte total and all unlock times before accepting them.
            let rejected = match status {
                Some("1") => true,
                Some("0") => false,
                None if (40..1024).contains(&size) => true,
                None if size >= 8192 => false,
                _ => anyhow::bail!("ambiguous frame type"),
            };
            if rejected {
                ensure!(
                    next < count && starts[next].is_some_and(|(_, at)| at >= end),
                    "reserve before rejection"
                );
                next += 1;
            }
            results[i] = Some(Timing {
                host,
                start,
                end,
                rejected,
            });
            expected[k] -= 1;
            bytes += size;
        }
        ensure!(
            next == count && expected.iter().all(|&v| v == 0) && delivery["bytes"] == bytes,
            "incomplete history"
        );
        let games = results
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .context("missing starts")?;
        ensure!(
            games.iter().filter(|t| t.rejected).count() == count - target,
            "wrong failure count"
        );
        let evidence = digest(&serde_json::to_vec(&json!([
            id,
            workers,
            digest(issued.as_bytes()),
            digest(received.as_bytes())
        ]))?);
        Ok(Some(Self {
            request: job,
            games,
            workers,
            evidence,
        }))
    }
}
pub fn history(base: &Path, before: usize) -> Result<Vec<History>> {
    let mut rounds = BTreeMap::new();
    let mut duplicate = BTreeSet::new();
    for d in fs::read_dir(base)? {
        let p = d?.path();
        if !p.join("complete.json").is_file()
            || !p.join("dispatches.tsv").is_file()
            || !p.file_name().unwrap().to_string_lossy().contains("-train-")
        {
            continue;
        }
        match History::load(&p, before) {
            Ok(Some(h)) => {
                let r = round(&h.request).unwrap();
                if rounds.insert(r, h).is_some() {
                    duplicate.insert(r);
                }
            }
            Ok(None) => (),
            Err(e) => eprintln!("Skipping ambiguous timing history {}: {e}", p.display()),
        }
    }
    Ok(rounds
        .into_iter()
        .filter_map(|(n, g)| (!duplicate.contains(&n)).then_some(g))
        .collect())
}

type Duo = [String; 2];
struct Deal {
    variants: Duo,
    families: Duo,
    styles: Duo,
}
impl Deal {
    fn new(r: &Value) -> Result<Self> {
        let mut variants: Duo = serde_json::from_value(r["deck_variants"].clone())?;
        let mut families: Duo = serde_json::from_value(r["decks"].clone())?;
        let mut styles = families
            .clone()
            .map(|s| s.split(" / ").next().unwrap().to_owned());
        variants.sort();
        families.sort();
        styles.sort();
        Ok(Self {
            variants,
            families,
            styles,
        })
    }
}
fn quantile(mut v: Vec<f64>, pct: usize) -> f64 {
    let k = (v.len() * pct).div_ceil(100) - 1;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}
#[derive(Default)]
struct Model {
    global: Vec<f64>,
    styles: BTreeMap<Duo, Vec<f64>>,
    families: BTreeMap<Duo, Vec<f64>>,
    variants: BTreeMap<Duo, Vec<f64>>,
    singles: BTreeMap<String, Vec<f64>>,
}
fn blend<K: Ord>(m: &BTreeMap<K, Vec<f64>>, k: &K, prior: f64, strength: f64) -> f64 {
    let Some(v) = m.get(k) else { return prior };
    // Shrink sparse matchups toward their parent category. Clip
    // extreme estimates so a single timeout cannot dominate a family.
    let local = quantile(v.clone(), 80).clamp(prior * 0.4, prior * 3.);
    let n = v.len() as f64;
    (prior * strength + local * n) / (strength + n)
}
impl Model {
    fn fit(&mut self, h: &History) -> Result<()> {
        // Each job has one scoring mode and one kind. Scale elapsed
        // times by its per-SKU median before pooling across requests.
        let mut raw: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for t in &h.games {
            raw.entry(&h.workers[t.host].2)
                .or_default()
                .push(t.end - t.start);
        }
        let medians = raw
            .into_iter()
            .map(|(s, v)| (s, quantile(v, 50)))
            .collect::<BTreeMap<_, _>>();
        let target = number(&h.request["target"])?;
        for (b, [a, b2]) in h.games[..target].as_chunks::<2>().0.iter().enumerate() {
            ensure!(a.host == b2.host, "unpaired host");
            let med = medians[h.workers[a.host].2.as_str()];
            let slow = (a.end - a.start).max(b2.end - b2.start) / med;
            let deal = Deal::new(&h.request["schedule"][2 * b])?;
            self.global.push(slow);
            self.styles.entry(deal.styles).or_default().push(slow);
            self.variants.entry(deal.variants).or_default().push(slow);
            if deal.families[0] != deal.families[1] {
                self.singles
                    .entry(deal.families[1].clone())
                    .or_default()
                    .push(slow);
            }
            self.singles
                .entry(deal.families[0].clone())
                .or_default()
                .push(slow);
            self.families.entry(deal.families).or_default().push(slow);
        }
        Ok(())
    }
    fn predict(&self, d: &Deal, global: f64) -> f64 {
        let style = blend(&self.styles, &d.styles, global, 20.);
        let mean = d
            .families
            .iter()
            .map(|f| blend(&self.singles, f, style, 24.))
            .sum::<f64>()
            / 2.;
        let family = blend(&self.families, &d.families, (style + mean) / 2., 10.);
        blend(&self.variants, &d.variants, family, 4.)
    }
}
pub const VERSION: &str = "matchup-p80-v1";
pub fn predict(job: &Value, history: &[History]) -> Result<Value> {
    let n = round(job).context("training round")?;
    let mut m = Model::default();
    let mut sources = Vec::new();
    for h in history {
        let Some(i) = round(&h.request).filter(|i| *i < n) else {
            continue;
        };
        if h.request["settings"]["search"] != job["settings"]["search"]
            || h.request["timeout"] != job["timeout"]
            || h.request["target"] != job["target"]
        {
            continue;
        }
        m.fit(h)?;
        sources.push(
            json!({"round":i,"dynamic":h.request["dynamic_scoring"]==true,"digest":h.evidence}),
        );
    }
    let mut scores = vec![];
    if !sources.is_empty() {
        let global = quantile(m.global.clone(), 80);
        for r in job["schedule"].as_array().context("missing roster")? {
            scores.push((1e6 * m.predict(&Deal::new(r)?, global)).round() as u64);
        }
    }
    let target = number(&job["target"])?;
    let mut order: Vec<usize> = (0..target).step_by(2).collect();
    if !scores.is_empty() {
        ensure!(
            scores.len() >= target && target.is_multiple_of(2),
            "bad pair scores"
        );
        order.sort_by_key(|&i| (std::cmp::Reverse(scores[i].max(scores[i + 1])), i));
    }
    let checksum = digest(&serde_json::to_vec(&order)?);
    Ok(
        json!({"version":VERSION,"history":sources,"order_sha256":checksum,"scores":scores,"round":n,"ordered_pairs":order}),
    )
}

// Called under the coordinator lock, before renting the first worker.
// Persist per-digest outside the frame directory so retries cannot refit.
pub fn prepare(base: &Path, folder: &Path, job: &Value, id: &str) -> Result<Vec<u64>> {
    let Some(n) = round(job) else {
        return Ok(vec![]);
    };
    let root = base.join("plans");
    fs::create_dir_all(&root)?;
    let file = root.join(format!("{id}.json"));
    let plan = if file.exists() {
        read(&file)?
    } else {
        let enabled =
            std::env::var_os("RL_FLEET_PRIORITY").as_deref() == Some(std::ffi::OsStr::new("1"));
        let mut p = if enabled {
            match history(base, n).and_then(|h| predict(job, &h)) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Cannot fit timing model: {e}, using FIFO");
                    predict(job, &[])?
                }
            }
        } else {
            predict(job, &[])?
        };
        p["enabled"] = json!(enabled);
        p["id"] = json!(id);
        p["plan_sha256"] = json!(digest(&serde_json::to_vec(&p)?));
        crate::save(&file, &p)?;
        p
    };
    ensure!(
        plan["id"] == id && plan["round"] == n && plan["version"] == VERSION,
        "different frozen dispatch plan"
    );
    let mut unsigned = plan.clone();
    let checksum = unsigned
        .as_object_mut()
        .context("invalid plan")?
        .remove("plan_sha256")
        .context("missing plan digest")?;
    ensure!(
        checksum == digest(&serde_json::to_vec(&unsigned)?),
        "dispatch plan digest mismatch"
    );
    let scores: Vec<u64> = serde_json::from_value(plan["scores"].clone())?;
    ensure!(
        scores.is_empty()
            || scores.len() == job["schedule"].as_array().context("missing roster")?.len(),
        "bad score count"
    );
    crate::save(&folder.join("priority.json"), &plan)?;
    eprintln!(
        "Training dispatch {}, {} prior batches, order {}",
        if scores.is_empty() { "fifo" } else { VERSION },
        plan["history"].as_array().context("history list")?.len(),
        plan["order_sha256"]
    );
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn job(n: usize) -> Value {
        let mut items = vec![];
        for i in 0..12 {
            let (deck, card) = if i / 2 % 2 == 0 {
                ("Aggro / A", "a")
            } else {
                ("Control / B", "b")
            };
            items.push(json!({"index":i,"decks":[deck,"Ramp / C"],"deck_variants":[card,"c"]}));
        }
        json!({"kind":"train","tag":format!("round-{n:03}"),"schedule":items,"target":8,"timeout":480})
    }
    fn example(n: usize, multiplier: f64) -> History {
        History {
            request: job(n),
            evidence: format!("set-{n}"),
            workers: vec![(4, 0., "test".into())],
            games: (0..8)
                .map(|i| Timing {
                    host: 0,
                    start: 0.,
                    end: if i / 2 % 2 == 0 { 1. } else { 4. } * multiplier,
                    rejected: false,
                })
                .collect(),
        }
    }
    #[test]
    fn no_future_leakage_and_scale_invariance() {
        let j = job(3);
        let mut future = example(5, 1.);
        future.games.reverse();
        let mut same = example(3, 1.);
        same.games.reverse();
        let mut panel = example(1, 1.);
        panel.request["kind"] = json!("control");
        let plain = predict(&j, &[example(2, 1.)]).unwrap();
        let mut other = example(1, 1.);
        other.request["settings"] = json!({"search":{"worlds":9}});
        assert_eq!(
            plain,
            predict(&j, &[example(2, 2.), same, future, panel, other]).unwrap()
        );
        let mut flip = j.clone();
        for e in flip["schedule"].as_array_mut().unwrap() {
            e["decks"].as_array_mut().unwrap().reverse();
            e["deck_variants"].as_array_mut().unwrap().reverse();
        }
        assert_eq!(plain, predict(&flip, &[example(2, 1.)]).unwrap());
        assert_eq!(plain["ordered_pairs"], json!([2, 6, 0, 4]));
        let empty = predict(&j, &[]).unwrap();
        assert_eq!(empty["ordered_pairs"], json!([0, 2, 4, 6]));
        assert_eq!(empty["scores"], json!([]));
    }
    #[test]
    fn sealed_plan_survives_retry_and_rejects_modified_scores() {
        let base = std::env::temp_dir().join(format!("frozen-plan-test-{}", std::process::id()));
        fs::create_dir(&base).unwrap();
        let parent = base.join("plans");
        let a = base.join("attempt1");
        let b = base.join("attempt2");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        let j = job(2);
        let id = digest(&serde_json::to_vec(&j).unwrap());
        assert!(prepare(&base, &a, &j, &id).unwrap().is_empty());
        let saved = parent.join(format!("{id}.json"));
        let mut plan = read(&saved).unwrap();
        assert!(prepare(&base, &b, &j, &id).unwrap().is_empty());
        assert_eq!(
            read(&a.join("priority.json")).unwrap(),
            read(&b.join("priority.json")).unwrap()
        );
        plan["scores"] = json!(vec![17; 12]);
        fs::write(&saved, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(prepare(&base, &b, &j, &id).is_err());
        assert!(
            prepare(&base, &b, &json!({"kind":"control"}), &id)
                .unwrap()
                .is_empty()
        );
        fs::remove_dir_all(base).unwrap();
    }
    #[test]
    fn ambiguous_telemetry_is_never_used() {
        let base = std::env::temp_dir().join(format!(
            "search-fleet-test-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&base).unwrap();
        let folder = base.join("1-train-demo");
        fs::create_dir(&folder).unwrap();
        let j = job(1);
        let id = digest(&serde_json::to_vec(&j).unwrap());
        for (file, v) in [
            ("request", j),
            ("complete", json!({"id":id,"paid":true})),
            (
                "delivery",
                json!({"id":id,"resumed":0,"starts":8,"bytes":80000,"workers":[{"id":0,"cpus":4,"games":8,"started":1,"finished":20}]}),
            ),
            ("lease-0", json!({"cpus":4,"type":"unit","verified":22})),
        ] {
            crate::save(&folder.join(format!("{file}.json")), &v).unwrap();
        }
        let dispatch = (0..8).map(|i| format!("{i}\t0\t1\n")).collect::<String>();
        fs::write(folder.join("dispatches.tsv"), &dispatch).unwrap();
        let receipt = (0..8)
            .map(|i| format!("{i}\t0\t{}\t10000\n", i + 3))
            .collect::<String>();
        fs::write(folder.join("arrivals.tsv"), &receipt).unwrap();
        assert_eq!(history(&base, 1).unwrap().len(), 0);
        assert_eq!(history(&base, 2).unwrap().len(), 1);
        for text in [
            format!("{dispatch}1\t0\t4\n"),
            dispatch.replace("0\t0\t1\n", "0\t1\t1\n"),
            dispatch.replacen("\t1\n", "\t9\n", 1),
        ] {
            fs::write(folder.join("dispatches.tsv"), text).unwrap();
            assert!(history(&base, 2).unwrap().is_empty());
        }
        // Only a successful on-premises worker gets its own timing scale.
        fs::write(
            folder.join("complete.json"),
            json!({"id":id,"paid":true,"shapes":[4],"raytracer_cpus":4}).to_string(),
        )
        .unwrap();
        let mut mixed = read(&folder.join("delivery.json")).unwrap();
        mixed["workers"][0]["games"] = json!(6);
        mixed["workers"].as_array_mut().unwrap().push(json!({"id":1,"host":"raytracer","cpus":4,"games":2,"started":1,"finished":18,"clean":true}));
        fs::write(folder.join("delivery.json"), mixed.to_string()).unwrap();
        fs::write(
            folder.join("dispatches.tsv"),
            dispatch.replacen("\t0\t", "\t1\t", 2),
        )
        .unwrap();
        fs::write(
            folder.join("arrivals.tsv"),
            receipt.replacen("\t0\t", "\t1\t", 2),
        )
        .unwrap();
        assert!(history(&base, 2).unwrap().is_empty());
        crate::save(
            &folder.join("raytracer.json"),
            &json!({"id":1,"cpus":4,"job":id}),
        )
        .unwrap();
        let h = history(&base, 2).unwrap();
        assert_eq!(h[0].workers[1].2, "raytracer-4");
        mixed["workers"][1]["clean"] = json!(false);
        fs::write(folder.join("delivery.json"), mixed.to_string()).unwrap();
        assert!(history(&base, 2).unwrap().is_empty());
        fs::remove_dir_all(base).unwrap();
    }
}
