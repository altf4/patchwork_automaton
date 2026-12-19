use super::*;

/// The queue must consist of 250 permutations of eight arms. Over the
/// whole queue each arm must visit every deck/seed block exactly once.
pub(super) fn check_blocks(raw: &V) -> Check<()> {
    let blocks = array(raw)?;
    ensure!(blocks.len() == 8 * BLOCKS);
    let mut seen = BTreeSet::new();
    for group in blocks.as_chunks::<8>().0 {
        let mut arms = BTreeSet::new();
        for pair in group {
            let arm = num(&pair[0])?;
            let block = num(&pair[1])?;
            ensure!(
                arm < 8 && block < BLOCKS as u64 && arms.insert(arm) && seen.insert((arm, block)),
                "duplicate, missing or out-of-range queue cell"
            );
        }
    }
    Ok(())
}

// Each contrast is a signed difference averaged over the unselected
// axes. Two-axis contrasts are differences of differences, in points.
fn sign(bits: usize, axes: usize) -> f64 {
    if (axes & !bits).count_ones().is_multiple_of(2) {
        1.
    } else {
        -1.
    }
}
pub(super) fn factorial(out: &Path, panels: &[Panel], arms: &[Arm], b: &Bootstrap) -> Check<()> {
    let mut cells = Vec::new();
    for index in 0..8 {
        let [n, m, k] = [
            4 << (index & 1),
            6 << ((index >> 1) & 1),
            4 << ((index >> 2) & 1),
        ];
        let id = arms
            .iter()
            .position(|a| *a == [n, m, k, k])
            .context("missing factorial cell")?;
        cells.push(&panels[id].score);
    }
    let mut file = BufWriter::new(fs::File::create(out.join("factorial.csv"))?);
    writeln!(file, "contrast,fixed_N,fixed_M,fixed_K,effect_pp,lo95,hi95")?;
    for (axes, name) in ["", "N", "M", "NM", "K", "NK", "MK", "NMK"]
        .into_iter()
        .enumerate()
        .skip(1)
    {
        let averaged = 8 >> axes.count_ones();
        for fixed in (0..8)
            .filter(|x| axes.count_ones() == 1 && x & axes == 0)
            .map(Some)
            .chain([None])
        {
            let scale = if fixed.is_some() { 1. } else { averaged as f64 };
            let mut d = vec![0.; BLOCKS];
            for (bits, cell) in cells.iter().enumerate() {
                if fixed.is_some_and(|x| x != bits & !axes) {
                    continue;
                }
                for (j, block) in cell.as_chunks::<4>().0.iter().enumerate() {
                    d[j] += sign(bits, axes) * SCALE * f64::from(block.iter().sum::<i16>())
                        / (4. * scale);
                }
            }
            let est = d.iter().sum::<f64>() / BLOCKS as f64;
            let [_, lo, hi] = ci(est, &b.means(&d));
            let label = |a: usize, base: usize| match fixed {
                Some(x) if axes & (1usize << a) == 0usize => {
                    format!("{}", base << ((x >> a) & 1usize))
                }
                _ => "all".into(),
            };
            writeln!(
                file,
                "{name},{},{},{},{est:.4},{lo:.4},{hi:.4}",
                label(0, 4),
                label(1, 6),
                label(2, 4)
            )?;
        }
    }
    Ok(file.flush()?)
}

pub(super) fn behavior(out: &Path, panels: &[Panel], b: &Bootstrap) -> Check<()> {
    let mut f = BufWriter::new(fs::File::create(out.join("behavior.csv"))?);
    writeln!(
        f,
        "id,joint_games,different_transcripts,loss_to_win,win_to_loss,draw_transitions,attack_proposals,canceled,cancel_pct,lo95,hi95,change_pp,change_lo95,change_hi95"
    )?;
    let base = &panels[0];
    let mut reference = Vec::new();
    let mut base_rate = 0.;
    for (j, p) in panels.iter().enumerate() {
        let (mut games, mut diffs, mut gain, mut loss, mut draw) = (0, 0, 0, 0, 0);
        for i in 0..N {
            if p.finished[i] && base.finished[i] {
                games += 1;
                diffs += u32::from(base.transcript[i] != p.transcript[i]);
                match p.score[i] - base.score[i] {
                    2 => gain += 1,
                    -2 => loss += 1,
                    0 => {}
                    _ => draw += 1,
                }
            }
        }
        let sum = |t: usize| p.attacks.iter().map(|pair| pair[t]).sum::<u64>();
        let (k, n) = (sum(0), sum(1));
        ensure!(
            n > 0
                && p.stats["open_attacks"]["stopped"] == k
                && p.stats["open_attacks"]["baseline_attacks"] == n
        );
        let rate = 100. * k as f64 / n as f64;
        let mut draws = Vec::with_capacity(REPS);
        for ix in &b.0 {
            let (k, n) = ix
                .iter()
                .map(|&i| p.attacks[i])
                .fold((0, 0), |(k, n), [x, y]| (k + x, n + y));
            ensure!(n > 0);
            draws.push(100. * k as f64 / n as f64);
        }
        if j == 0 {
            reference = draws.clone();
            base_rate = rate;
        }
        let diff: Vec<f64> = draws.iter().zip(&reference).map(|(x, y)| x - y).collect();
        let [_, lo, hi] = ci(rate, &draws);
        let [delta, dlo, dhi] = ci(rate - base_rate, &diff);
        writeln!(
            f,
            "{j},{games},{diffs},{gain},{loss},{draw},{n},{k},{rate:.4},{lo:.4},{hi:.4},{delta:.4},{dlo:.4},{dhi:.4}"
        )?;
    }
    Ok(f.flush()?)
}

/// Remove entire deals, across all settings, only as a timing sensitivity
/// check. Do not condition primary inference on post-treatment completion.
pub(super) fn watchdog(out: &Path, panels: &[Panel], schedule: &V) -> Check<()> {
    let excluded: BTreeSet<_> = panels
        .iter()
        .flat_map(|p| p.timeouts.iter().map(|j| j / 4))
        .collect();
    let mut cases = BufWriter::new(fs::File::create(out.join("timeouts.csv"))?);
    writeln!(cases, "id,start,block,candidate,opponent,starter")?;
    for (i, p) in panels.iter().enumerate() {
        for &index in &p.timeouts {
            let d = &schedule[index];
            let seat = num(&d["learner_seat"])? as usize;
            let deck =
                |s: usize| -> Check<String> { Ok(string(&d["decks"][s])?.replace('"', "\"\"")) };
            let starter = if d["starting_player"] == format!("P{seat}") {
                "candidate"
            } else {
                "opponent"
            };
            writeln!(
                cases,
                "{i},{index},{},\"{}\",\"{}\",{starter}",
                index / 4,
                deck(seat)?,
                deck(1 - seat)?
            )?;
        }
    }
    cases.flush()?;
    let keep: Vec<_> = (0..BLOCKS).filter(|b| !excluded.contains(b)).collect();
    ensure!(!keep.is_empty());
    let mut f = BufWriter::new(fs::File::create(out.join("watchdog.csv"))?);
    writeln!(
        f,
        "id,timeouts,timeout_lost_pct,timeout_won_pct,common_deals,common_score_pct,common_paired_pp,common_lo95,common_hi95"
    )?;
    let boot = Bootstrap::new(keep.len());
    let subset = |p: &Panel| {
        keep.iter()
            .map(|&i| p.score[4 * i..4 * i + 4].iter().sum::<i16>() as f64 * SCALE / 4.)
            .collect::<Vec<_>>()
    };
    let base = subset(&panels[0]);
    for (i, p) in panels.iter().enumerate() {
        let scores = subset(p);
        let score = scores.iter().sum::<f64>() / keep.len() as f64;
        let paired = scores
            .iter()
            .zip(&base)
            .map(|(x, y)| x - y)
            .collect::<Vec<_>>();
        let [delta, lo, hi] = ci(
            paired.iter().sum::<f64>() / keep.len() as f64,
            &boot.means(&paired),
        );
        let primary = p.score.iter().sum::<i16>() as f64 * SCALE / N as f64;
        let shift = p.timeouts.len() as f64 * SCALE / N as f64;
        writeln!(
            f,
            "{i},{},{:.4},{:.4},{},{score:.4},{delta:.4},{lo:.4},{hi:.4}",
            p.timeouts.len(),
            primary - shift,
            primary + shift,
            keep.len()
        )?;
    }
    Ok(f.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn order_does_not_change_the_block_identity() {
        let mut v = Vec::new();
        for j in 0..BLOCKS {
            for i in (0..8).rev() {
                v.push(json!([i, (j + i) % BLOCKS]));
            }
        }
        check_blocks(&json!(v)).unwrap();
        v[0] = v[8].clone();
        assert!(check_blocks(&json!(v)).is_err());
    }
    #[test]
    fn factorial_sign_and_magnitude() {
        let cells: Vec<_> = (0..8)
            .map(|i| {
                let x = (i & 1) as f64;
                let y = ((i >> 1) & 1) as f64;
                49. + x + 2. * y - 4. * x * y
            })
            .collect();
        for (axes, expected) in [(1, -1.), (2, 0.), (3, -4.), (4, 0.), (7, 0.)] {
            let effect = cells
                .iter()
                .enumerate()
                .map(|(i, t)| sign(i, axes) * t)
                .sum::<f64>()
                / (8 >> axes.count_ones()) as f64;
            assert_eq!(effect, expected);
        }
    }
    #[test]
    fn paired_bootstrap_preserves_common_difficulty() {
        let b = Bootstrap::new(BLOCKS);
        let starts: Scores = std::array::from_fn(|i| ((i / 4) % 2) as i16);
        let (base, point) = b.score(&starts);
        let (new, now) = b.score(&starts.map(|x| x + 1));
        let diff = new
            .iter()
            .zip(base)
            .map(|(n, b)| n - b)
            .collect::<Vec<f64>>();
        let bounds = ci(now - point, &diff);
        assert!(bounds.iter().all(|x| (x - 50.).abs() < 1e-9));
    }
}
