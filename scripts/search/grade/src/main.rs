//! Isolated post-game driver for the original gameplay-blunders-v7 metric.
//! Build this helper separately. No interpreter runs in live or simulated
//! policy games. The scorer sees only replays with verified transcripts.
mod audit;
mod contrast;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

fn check(ok: bool, why: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(why.to_string()))
    }
}
struct Observer<'p> {
    observer: Bound<'p, PyAny>,
    game: Bound<'p, PyAny>,
    view: Bound<'p, PyAny>,
    load: Bound<'p, PyAny>,
    dump: Bound<'p, PyAny>,
}
impl<'p> Observer<'p> {
    fn new(py: Python<'p>) -> PyResult<Self> {
        let engine = py.import("rustmage")?;
        check(
            engine.getattr("OBSERVATION_SCHEMA")?.extract::<u32>()? == 227,
            "wrong observation schema",
        )?;
        let metric = py
            .import("patchwork_automaton.replay.blunder_catalogue")?
            .getattr("asset")?
            .call0()?;
        check(
            metric.get_item("rustmage_revision")?.extract::<String>()?
                == "91a7111f4d2557fb9a7f92c8d194b979c158ba67",
            "wrong spell projection",
        )?;
        let json = py.import("json")?;
        Ok(Self {
            observer: py
                .import("patchwork_automaton.replay.blunder_observer")?
                .getattr("BlunderObserver")?,
            game: engine.getattr("DirectGame")?,
            view: py.import("types")?.getattr("SimpleNamespace")?,
            load: json.getattr("loads")?,
            dump: json.getattr("dumps")?,
        })
    }
    fn score(&self, data: &[u8], expected: &Value) -> PyResult<Value> {
        let py = self.game.py();
        let tape = self.load.call1((PyBytes::new(py, data),))?;
        for key in ["index", "status", "transcript", "future_draws", "changed"] {
            let stored = self.load.call1((expected[key].to_string(),))?;
            check(
                tape.get_item(key)?.eq(stored)?,
                "tape and verified receipt disagree",
            )?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("proposal_affordability", true)?;
        let game = self.game.call(
            (
                tape.get_item("decks")?,
                tape.get_item("seed")?,
                tape.get_item("starting_player")?,
            ),
            Some(&kwargs),
        )?;
        let outcome = self.walk(py, &game, &tape);
        game.call_method0("close")?;
        outcome
    }
    fn walk(
        &self,
        py: Python<'p>,
        game: &Bound<'p, PyAny>,
        tape: &Bound<'p, PyAny>,
    ) -> PyResult<Value> {
        let tracker = self.observer.call0()?;
        let row = PyDict::new(py);
        for k in [
            "index",
            "block",
            "learner_seat",
            "status",
            "transcript",
            "future_draws",
            "changed",
        ] {
            row.set_item(k, tape.get_item(k)?)?;
        }
        let frames = tape.get_item("frames")?;
        let mut raw = game.call_method1("observe", ("P0",))?;
        let mut next_revision = 0u64;
        let (mut native, mut primitives, mut fallback, mut switched) =
            (0usize, 0usize, 0usize, 0usize);
        let mut voluntary = [0u32; 2];
        let mut overrides = vec![];
        for (i, item) in frames.try_iter()?.enumerate() {
            let frame = item?;
            let actor = frame.get_item("actor")?;
            let side = actor.extract::<String>()?;
            let seat = match side.as_str() {
                "P0" => 0,
                "P1" => 1,
                _ => return Err(PyValueError::new_err("invalid actor")),
            };
            check(raw.get_item("actor")?.eq(&actor)?, "next actor diverged")?;
            if !raw.get_item("viewer")?.eq(&actor)? {
                raw = game.call_method1("observe", (&actor,))?;
            }
            check(
                raw.get_item("revision")?.extract::<u64>()? == next_revision
                    && raw.get_item("revision")?.eq(frame.get_item("revision")?)?
                    && raw.get_item("turn")?.eq(frame.get_item("turn")?)?
                    && raw.get_item("actor")?.eq(&actor)?
                    && raw.get_item("viewer")?.eq(&actor)?
                    && raw.get_item("outcome")?.is_none(),
                "observation drift",
            )?;
            let x = frame.get_item("action")?;
            let source = frame.get_item("source")?.extract::<String>()?;
            let steps = frame.get_item("steps")?.extract::<usize>()?;
            let changed = frame.get_item("changed")?.extract::<bool>()?;
            if changed {
                check(
                    source == "policy"
                        && seat == tape.get_item("learner_seat")?.extract::<usize>()?,
                    "invalid search attribution",
                )?;
                overrides.push(i);
                switched += 1;
            }
            let (actions, next) = if x.is_none() {
                check(
                    source == "automatic" && steps > 0,
                    "invalid autotapper span",
                )?;
                let paid = game.call_method1("auto_pay_mana", (&raw,))?;
                let actions = paid.get_item("auto_tap")?.get_item("actions")?;
                check(actions.len()? == steps, "native payment diverged")?;
                native += 1;
                primitives += steps;
                (actions, paid.get_item("observation")?)
            } else {
                check(steps == 1, "non-atomic action")?;
                let actions = PyList::new(py, [&x])?.into_any();
                match source.as_str() {
                    "policy" | "guard" => {
                        if source == "policy" {
                            voluntary[seat] += 1;
                        }
                        tracker.call_method1("prepare", (&raw, &source, &actions, game))?;
                    }
                    "automatic" => fallback += 1,
                    _ => return Err(PyValueError::new_err("unknown controller")),
                }
                let next = game.call_method1("act", (&raw, &x))?;
                (actions, next)
            };
            tracker.call_method1("observe", (&raw, &source, actions))?;
            next_revision += steps as u64;
            check(
                next.get_item("revision")?.extract::<u64>()? == next_revision,
                "revision span diverged",
            )?;
            raw = next;
        }
        check(
            raw.get_item("outcome")?.eq(tape.get_item("outcome")?)?
                && !raw.get_item("outcome")?.is_none(),
            "terminal mismatch",
        )?;
        let ctrl = tape.get_item("controller")?;
        for (key, val) in [
            ("taps", native),
            ("tap_steps", primitives),
            ("payment_fallback_steps", fallback),
            ("steps", next_revision as usize),
        ] {
            check(
                ctrl.get_item(key)?.extract::<usize>()? == val,
                "controller counters diverged",
            )?;
        }
        check(
            switched == tape.get_item("changed")?.extract::<usize>()?,
            "override count drift",
        )?;
        // Exactly the same terminal acting-seat convention as the original runner.
        let views = PyList::empty(py);
        for name in ["P0", "P1"] {
            let v = self.view.call0()?;
            v.setattr("native", game.call_method1("observe", (name,))?)?;
            views.append(v)?;
        }
        tracker.call_method1("finish", (&row, &views))?;
        let encoded = self.dump.call1((&row,))?.extract::<String>()?;
        let mut evidence: Value =
            serde_json::from_str(&encoded).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !evidence["blunder_error"].is_null() {
            return Err(PyValueError::new_err(evidence["blunder_error"].to_string()));
        }
        check(
            evidence["blunders"]["version"] == 7
                && evidence["blunders"]["native_combat"] == true
                && evidence["blunders"]["events"].is_array(),
            "missing native v7 events",
        )?;
        evidence["policy_actions"] = json!(voluntary);
        evidence["steps"] = json!(next_revision);
        evidence["turns"] = json!(ctrl.get_item("turns")?.extract::<usize>()?);
        evidence["overrides"] = json!(overrides);
        Ok(evidence)
    }
}
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn records(path: &Path) -> Result<Vec<Value>> {
    BufReader::new(File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}
fn score(dir: &Path, out: &Path, count: usize, part: usize) -> Result<()> {
    if part >= count || count > 128 {
        return Err("invalid worker partition".into());
    }
    let now = Instant::now();
    let receipts = records(&dir.join("verified.jsonl"))?;
    let mut log = BufWriter::new(File::create_new(out)?);
    let (mut scored, mut errors) = (0, 0);
    Python::with_gil(|py| -> Result<()> {
        let observer = Observer::new(py)?;
        for r in receipts.iter().skip(part).step_by(count) {
            let index = r["index"].as_u64().ok_or("missing index")?;
            let tape = fs::read(dir.join("tapes").join(format!("{index}.json")))?;
            let evidence = match observer.score(&tape, r) {
                Ok(row) => {
                    scored += 1;
                    row
                }
                Err(e) => {
                    errors += 1;
                    if errors <= 2 {
                        e.print(py);
                    }
                    json!({"index":index,"blunder_error":e.to_string()})
                }
            };
            writeln!(log, "{evidence}")?;
            if (scored + errors) % 50 == 0 {
                log.flush()?;
            }
        }
        Ok(())
    })?;
    log.flush()?;
    println!(
        "part {part} verified {scored} unavailable {errors} elapsed {:.2}",
        now.elapsed().as_secs_f64()
    );
    if errors > 0 {
        return Err("v7 replay failed".into());
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, dir, out, n, i] if cmd == "score" => {
            score(Path::new(dir), Path::new(out), n.parse()?, i.parse()?)
        }
        [cmd,out,dirs @ ..] if cmd=="summarize" && !dirs.is_empty()=>audit::combine(Path::new(out),dirs),
[cmd,a,b,out] if cmd=="compare"=>contrast::compare(Path::new(a),Path::new(b),Path::new(out)),
_=>Err("expected score TAPES NEW_OUTPUT.jsonl WORKERS PART, summarize NEW_REPORT TAPES [...], or compare CONTROL_REPORT SEARCH_REPORT NEW.json".into()),
    }
}
