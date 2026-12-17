//! Recount the published scorecards without models, engine, logs or a
//! JSON parser. Build with rustc --edition 2024 -O. Only the bootstrap
//! generator is shared with the engine. All outcome math uses half points.
#[path = "../../native/belief-search/src/rng.rs"]
#[allow(dead_code)]
mod rng;
use std::{env, fmt::Write, fs, path::Path};
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Row {
    control: u8,
    result: u8,
    own_known: bool,
    foe_known: bool,
    same_family: bool,
    searches: u32,
    changes: u32,
}
fn code(x: &str) -> Result<u8> {
    match x {
        "W" => Ok(2),
        "L" => Ok(0),
        "D" => Ok(1),
        "U" => Ok(3),
        _ => Err("unknown outcome".into()),
    }
}
fn half(x: u8) -> i64 {
    if x == 3 { 1 } else { i64::from(x) }
}
fn read(path: &Path) -> Result<Vec<Row>> {
    let data = fs::read_to_string(path).map_err(|e| format!("{} {e}", path.display()))?;
    let mut lines = data.lines();
    if lines.next()
        != Some(
            "index,block,seat,starter,own_in_bank,opponent_in_bank,same_family,control,arm,searches,changes",
        )
    {
        return Err("unexpected scorecard header".into());
    }
    let mut rows = vec![];
    for (i, line) in lines.enumerate() {
        let fields: Vec<_> = line.split(',').collect();
        if fields.len() != 11 {
            return Err("missing or extra column".into());
        }
        let n = |j: usize| fields[j].parse::<usize>().map_err(|_| "bad integer");
        if n(0)? != i
            || n(1)? != i / 4
            || n(2)? != i % 2
            || n(3)? != (i / 2) % 2
            || n(4)? > 1
            || n(5)? > 1
            || n(6)? > 1
        {
            return Err(format!("invalid schedule row {i}"));
        }
        let row = Row {
            control: code(fields[7])?,
            result: code(fields[8])?,
            own_known: n(4)? == 1,
            foe_known: n(5)? == 1,
            same_family: n(6)? == 1,
            searches: u32::try_from(n(9)?).map_err(|_| "search count overflow")?,
            changes: u32::try_from(n(10)?).map_err(|_| "override count overflow")?,
        };
        if row.changes > row.searches {
            return Err("changes exceed searches".into());
        }
        rows.push(row);
    }
    if rows.is_empty() || !rows.len().is_multiple_of(4) {
        return Err("incomplete block".into());
    }
    for block in rows.chunks_exact(4) {
        let a = block[0];
        for (i, b) in block.iter().enumerate() {
            let mirrored = if i % 2 == 0 {
                (a.own_known, a.foe_known)
            } else {
                (a.foe_known, a.own_known)
            };
            if (b.own_known, b.foe_known) != mirrored || a.same_family != b.same_family {
                return Err("inconsistent paired decks".into());
            }
        }
    }
    Ok(rows)
}
fn compatible(a: &[Row], b: &[Row]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.control == b.control
                && a.own_known == b.own_known
                && a.foe_known == b.foe_known
                && a.same_family == b.same_family
        })
}
#[derive(Clone, Copy)]
struct Interval {
    mean: f64,
    lo: f64,
    hi: f64,
}
fn measure(rows: &[Row], reference: Option<&[Row]>) -> Result<Interval> {
    if let Some(r) = reference
        && !compatible(rows, r)
    {
        return Err("mismatched controls".into());
    }
    let deltas: Vec<i64> = rows
        .chunks_exact(4)
        .enumerate()
        .map(|(i, block)| {
            block
                .iter()
                .enumerate()
                .map(|(j, row)| {
                    let baseline = reference.map_or(row.control, |r| r[4 * i + j].result);
                    half(row.result) - half(baseline)
                })
                .sum()
        })
        .collect();
    Ok(bootstrap(
        &deltas.into_iter().map(|d| (d, 4)).collect::<Vec<_>>(),
    ))
}

// Sample whole deals with replacement. In a subpopulation a deal
// contributes two games (one qualifying seat) or four (both seats).
// Recompute the game count on every draw to keep the game-weighted mean.
fn bootstrap(blocks: &[(i64, i64)]) -> Interval {
    let mut rng = rng::Rng::seeded(42);
    let mut samples = [0f64; 5000];
    let pct = |(d, n): (i64, i64)| 50. * d as f64 / n as f64;
    let add = |(d, n): (i64, i64), (x, m): (i64, i64)| (d + x, n + m);
    for x in &mut samples {
        *x = pct((0..blocks.len())
            .map(|_| blocks[rng.index(blocks.len())])
            .fold((0, 0), add));
    }
    samples.sort_unstable_by(f64::total_cmp);
    Interval {
        mean: pct(blocks.iter().copied().fold((0, 0), add)),
        lo: samples[125],
        hi: samples[4874],
    }
}

fn by_deck(schedule: &str, rows: &[Row], reference: Option<&[Row]>) -> Result<()> {
    use std::collections::BTreeMap;
    if let Some(other) = reference
        && !compatible(rows, other)
    {
        return Err("incompatible reference schedule".into());
    }
    #[derive(Default)]
    struct Counts {
        games: i64,
        base: i64,
        arm: i64,
        unfinished: [usize; 2],
        searches: u64,
        changes: u64,
        by_deal: BTreeMap<usize, (i64, i64)>,
    }
    let mut groups = BTreeMap::<_, Counts>::new();
    let mut lines = schedule.lines();
    let mut current = ["", ""];
    for (i, r) in rows.iter().enumerate() {
        let parts: Vec<_> = lines.next().ok_or("short schedule")?.split('\t').collect();
        let number = |j: usize| parts[j].parse::<usize>().map_err(|_| "bad schedule number");
        if parts.len() != 6
            || number(0)? != i
            || number(1)? != i / 4
            || number(2)? != i % 2
            || parts[3] != ["P0", "P1"][(i / 2) % 2]
            || (parts[4] == parts[5]) != r.same_family
        {
            return Err(format!("schedule mismatch at {i}"));
        }
        let decks = [parts[4], parts[5]];
        if i % 4 == 0 {
            current = decks;
        }
        if current != decks {
            return Err("inconsistent paired list names".into());
        }
        for (role, k) in [("own", i % 2), ("opponent", 1 - i % 2)] {
            let (class, name) = decks[k].split_once(" / ").ok_or("missing family label")?;
            if class.is_empty() || name.is_empty() {
                return Err("empty family label".into());
            }
            let g = groups.entry((role, class)).or_default();
            let base = reference.map_or(r.control, |other| other[i].result);
            g.games += 1;
            g.arm += half(r.result);
            g.base += half(base);
            g.unfinished[0] += usize::from(base == 3);
            g.unfinished[1] += usize::from(r.result == 3);
            g.searches += u64::from(r.searches);
            g.changes += u64::from(r.changes);
            let item = g.by_deal.entry(i / 4).or_default();
            item.0 += half(r.result) - half(base);
            item.1 += 1;
        }
    }
    if lines.next().is_some() {
        return Err("trailing schedule rows".into());
    }
    println!(
        "side\tclass\tdeals\tgames\tbase_unfinished\tarm_unfinished\tsearches\tchanges\tbase_pct\tarm_pct\tchange_pp\tlower_pp\tupper_pp"
    );
    for ((side, class), g) in groups {
        let ci = bootstrap(&g.by_deal.values().copied().collect::<Vec<_>>());
        let pct = |x: i64| 50. * x as f64 / g.games as f64;
        println!(
            "{side}\t{class}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}",
            g.by_deal.len(),
            g.games,
            g.unfinished[0],
            g.unfinished[1],
            g.searches,
            g.changes,
            pct(g.base),
            pct(g.arm),
            ci.mean,
            ci.lo,
            ci.hi
        );
    }
    Ok(())
}

fn audit(name: &str, rows: &[Row]) -> Result<Interval> {
    let mut counts = [0usize; 4];
    let (mut searches, mut changes, mut base) = (0u64, 0u64, 0i64);
    for r in rows {
        counts[r.result as usize] += 1;
        base += half(r.control);
        searches += u64::from(r.searches);
        changes += u64::from(r.changes);
    }
    let pct = |n: i64| 50. * n as f64 / rows.len() as f64;
    let delta = measure(rows, None)?;
    let score = pct(rows.iter().map(|r| half(r.result)).sum());
    println!(
        "{name}\t{}\t{}\t{}\t{}\t{}\t{searches}\t{changes}\t{:.6}\t{score:.6}\t{:.6}\t{:.6}\t{:.6}",
        rows.len(),
        counts[2],
        counts[0],
        counts[1],
        counts[3],
        pct(base),
        delta.mean,
        delta.lo,
        delta.hi
    );
    Ok(delta)
}

// These panels have 10,000 games, so every displayed estimate is an
// integer number of half basis points. Round ties away from zero in the
// labels, while keeping the full values for the graph and TSV.
fn label_points(points: f64) -> f64 {
    let half_basis_points = (points * 200.).round();
    (half_basis_points / 2.).round() / 100.
}

struct Chart {
    text: String,
    y: i32,
}
impl Chart {
    fn new() -> Self {
        let mut chart = Self {
            text: String::new(),
            y: 0,
        };
        chart.label(38, 41, 26, 700, "#102737", "Paired change in game score");
        chart.label(38,70,17,400,"#4c6473","Percentage points gained by the first player or setting. Bars show 95% intervals over 2,500 deals.");
        chart.y = 88;
        chart
    }
    fn label(&mut self, x: i32, y: i32, size: u8, weight: u16, color: &str, label: &str) {
        writeln!(self.text,r#"<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>"#).unwrap();
    }
    fn section(&mut self, name: &str, rows: &[(&str, Interval)]) {
        let mut low = -1.;
        let mut high = 1.;
        for (_, ci) in rows {
            low = f64::min(low, ci.lo);
            high = f64::max(high, ci.hi);
        }
        let step = if high - low > 12.0 {
            5.
        } else if high - low > 6.0 {
            2.
        } else {
            1.
        };
        let lo = (low / step).floor() as i32;
        let hi = (high / step).ceil() as i32;
        let px = |x: f64| 405. + 430. * (x / step - lo as f64) / (hi - lo) as f64;
        let top = self.y + 50;
        let bottom = top + rows.len() as i32 * 38;
        self.label(38, top - 18, 19, 700, "#0e6171", name);
        self.label(880, top - 18, 14, 700, "#49616e", "CHANGE");
        self.label(995, top - 18, 14, 700, "#49616e", "95% INTERVAL");
        for i in lo..=hi {
            let v = step * i as f64;
            let x = px(v);
            let (w, ink) = if i == 0 {
                (2, "#7795a1")
            } else {
                (1, "#d9e4ea")
            };
            writeln!(
                self.text,
                r#"<path d="M{x:.1} {top} V{bottom}" stroke="{ink}" stroke-width="{w}"/>"#
            )
            .unwrap();
            let title = if i == 0 {
                "0".to_owned()
            } else {
                format!("{v:+.0}")
            };
            writeln!(self.text,r##"<text x="{x:.1}" y="{}" font-size="15" text-anchor="middle" fill="#566f7b">{title}</text>"##,top-18).unwrap();
        }
        for (i, (label, ci)) in rows.iter().enumerate() {
            let y = top + 19 + i as i32 * 38;
            let color = if ci.lo > 0. {
                "#037462"
            } else if ci.hi < 0. {
                "#a64a18"
            } else {
                "#475e70"
            };
            self.label(38, y + 6, 17, 400, "#1a3445", label);
            let (l, m, h) = (px(ci.lo), px(ci.mean), px(ci.hi));
            writeln!(self.text,r##"<path d="M{l:.1} {y} H{h:.1}" stroke="{color}" stroke-width="5" stroke-linecap="round"/><circle cx="{m:.1}" cy="{y}" r="6.4" fill="{color}" stroke="white" stroke-width="1.5"/>"##).unwrap();
            self.label(
                880,
                y + 6,
                18,
                700,
                color,
                &format!("{:+.2}", label_points(ci.mean)),
            );
            self.label(
                995,
                y + 6,
                16,
                400,
                "#435b68",
                &format!("{:+.2} to {:+.2}", label_points(ci.lo), label_points(ci.hi)),
            );
        }
        self.y = bottom + 13;
        writeln!(
            self.text,
            r##"<path d="M38 {} H1162" stroke="#d8e3e7"/>"##,
            self.y
        )
        .unwrap();
    }
    fn save(mut self, path: &Path) -> Result<()> {
        let y = self.y;
        self.label(38,y+32,15,400,"#435b68","Each comparison uses the same 10,000 starts within its pair. A draw or unfinished game earns half a point.");
        self.label(38,y+55,15,400,"#435b68","Each section has its own scale. The first row is the primary test. Other comparisons are exploratory.");
        let height = y + 78;
        let svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">
<title id="title">Paired change in game score</title>
<desc id="desc">Each row gives a difference in percentage points and its deal bootstrap interval. Positive values favor the first setting.</desc>
<rect width="1200" height="{height}" fill="#fcfefe"/>
<g font-family="DejaVu Sans, sans-serif">{}</g></svg>
"##,
            self.text
        );
        fs::write(path, svg).map_err(|e| e.to_string())
    }
}

fn final_chart(folder: &Path, svg: &Path) -> Result<()> {
    let mut panels = std::collections::BTreeMap::new();
    for name in [
        "locked-search",
        "locked-greedy",
        "legacy-search",
        "unseen-search",
        "locked-tree",
        "locked-uniform",
        "locked-tree-uniform",
        "fixed-paired",
        "fixed-tree",
        "fixed-paired-uniform",
        "fixed-tree-uniform",
        "locked-visible",
        "locked-board",
    ] {
        let rows = read(&folder.join(name).join("scores.csv"))?;
        if rows.len() != 10000 {
            return Err(format!("incomplete {name}"));
        }
        if name != "legacy-search"
            && rows.chunks_exact(2).any(|p| {
                !matches!(
                    (p[0].control, p[1].control),
                    (0, 2) | (2, 0) | (1, 1) | (3, 3)
                )
            })
        {
            return Err(format!("control symmetry broken in {name}"));
        }
        if name == "unseen-search" && rows.iter().any(|r| r.foe_known || r.own_known) {
            return Err("reader bank overlap".into());
        }
        let ci = audit(name, &rows)?;
        panels.insert(name, (rows, ci));
    }
    let primary = panels["locked-search"].1;
    let between = |a: &str, b: &str| measure(&panels[a].0, Some(&panels[b].0));
    let mut chart = Chart::new();
    chart.section(
        "Gain from adding search",
        &[
            ("Against the same actor", primary),
            ("Against the original 30k actor", panels["legacy-search"].1),
            ("Unfamiliar decks", panels["unseen-search"].1),
            (
                "Search vs. greedy on matched deals",
                between("locked-search", "locked-greedy")?,
            ),
        ],
    );
    chart.section(
        "Six lines per candidate",
        &[
            (
                "Tree vs. rollouts, learned",
                between("locked-tree", "locked-search")?,
            ),
            (
                "Tree vs. rollouts, uniform",
                between("locked-tree-uniform", "locked-uniform")?,
            ),
            (
                "Learned vs. uniform, paired",
                between("locked-search", "locked-uniform")?,
            ),
            (
                "Learned vs. uniform, tree",
                between("locked-tree", "locked-tree-uniform")?,
            ),
            (
                "Sampled hand vs. visible state",
                between("locked-search", "locked-visible")?,
            ),
            (
                "Sampled hand vs. board only",
                between("locked-search", "locked-board")?,
            ),
            (
                "Visible state vs. board only",
                between("locked-visible", "locked-board")?,
            ),
        ],
    );
    chart.section(
        "Twelve lines per candidate",
        &[
            (
                "Tree vs. rollouts, learned",
                between("fixed-tree", "fixed-paired")?,
            ),
            (
                "Tree vs. rollouts, uniform",
                between("fixed-tree-uniform", "fixed-paired-uniform")?,
            ),
            (
                "Learned vs. uniform, paired",
                between("fixed-paired", "fixed-paired-uniform")?,
            ),
            (
                "Learned vs. uniform, tree",
                between("fixed-tree", "fixed-tree-uniform")?,
            ),
        ],
    );
    chart.save(svg)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_chart_ties_like_the_game_tables() {
        assert_eq!(label_points(19.515), 19.52);
        assert_eq!(label_points(-1.445), -1.45);
        assert_eq!(label_points(0.005), 0.01);
        assert_eq!(label_points(0.), 0.);
    }

    #[test]
    fn weighted_by_games_resampled_by_deal() {
        // Two wins (+4 half points) and four ties in two different deals.
        let ci = bootstrap(&[(4, 2), (0, 4)]);
        assert!((ci.mean - 100. / 3.).abs() < 1e-8);
        assert_eq!((ci.lo, ci.hi), (0., 100.));
        let one = bootstrap(&[(-2, 4)]);
        assert_eq!((one.mean, one.lo, one.hi), (-25., -25., -25.));
    }

    #[test]
    fn schedule_and_control_must_match() {
        let mut a = [Row {
            control: 1,
            result: 3,
            own_known: true,
            foe_known: true,
            same_family: false,
            searches: 0,
            changes: 0,
        }; 4];
        let b = a;
        let schedule = "0\t0\t0\tP0\tAggro / A\tRamp / B\n1\t0\t1\tP0\tAggro / A\tRamp / B\n2\t0\t0\tP1\tAggro / A\tRamp / B\n3\t0\t1\tP1\tAggro / A\tRamp / B";
        assert_eq!(measure(&a, None).unwrap().mean, 0.);
        assert!(by_deck(schedule, &a, Some(&b)).is_ok());
        assert!(by_deck(&schedule.replace("P1", "P0"), &a, None).is_err());
        assert!(by_deck(&schedule.replacen("Ramp", "Control", 1), &a, None).is_err());
        a[0].control = 3;
        assert!(by_deck(schedule, &a, Some(&b)).is_err());
        assert!(measure(&a, Some(&b)).is_err());
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [cmd, schedule, arm, extra @ ..] = args.as_slice()
        && cmd == "by-deck"
        && extra.len() <= 1
    {
        let reference = extra.first().map(|p| read(Path::new(p))).transpose()?;
        return by_deck(
            &fs::read_to_string(schedule).map_err(|e| e.to_string())?,
            &read(Path::new(arm))?,
            reference.as_deref(),
        );
    }
    println!(
        "arm\tgames\twins\tlosses\tdraws\tunfinished\tsearches\tchanges\tcontrol_pct\tscore_pct\tchange_pp\tlower_pp\tupper_pp"
    );
    match args.as_slice() {
        [cmd, dir, file] if cmd == "plot" => final_chart(Path::new(dir), Path::new(file)),
        [cmd, files @ ..] if cmd == "check" && !files.is_empty() => {
            for file in files {
                audit(file, &read(Path::new(file))?)?;
            }
            Ok(())
        }
        _ => Err("expected check SCORECARD.csv [...], plot REPORT_DIRECTORY OUTPUT.svg or by-deck SCHEDULE.tsv ARM.csv [REFERENCE.csv]".into()),
    }
}
