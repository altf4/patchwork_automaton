//! One queue per model snapshot. A failed training start opens precisely
//! one reserve position. A failed panel game counts. A lost VM returns
//! only its outstanding leases to the queue.
use crate::{
    cancelled, numeric, save,
    transfer::{Trainer, read_frame},
    wire::Frame,
    worker::Event,
    wrap,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use std::{
    collections::{BTreeSet, VecDeque},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::ChildStdin,
    sync::mpsc::{Receiver, RecvTimeoutError},
    time::{Duration, Instant},
};

#[derive(Default)]
struct Slot {
    busy: BTreeSet<usize>,
    writer: Option<ChildStdin>,
    n: usize,
    games: usize,
    started: Option<f64>,
    finished: Option<f64>,
    offline: bool,
    local: bool,
    clean: bool,
}
impl Slot {
    fn close(&mut self) -> Result<()> {
        if let Some(mut input) = self.writer.take() {
            self.finished = Some(crate::now());
            input.write_all(&u32::MAX.to_le_bytes())?;
        }
        Ok(())
    }
}
struct Queue {
    target: usize,
    train: bool,
    next: usize,
    done: BTreeSet<usize>,
    rejected: usize,
    pending: VecDeque<Vec<usize>>,
    block: usize,
    scores: Vec<u64>,
}
impl Queue {
    fn new(target: usize, train: bool, block: usize) -> Self {
        let mut s = Self {
            target,
            train,
            next: target,
            done: BTreeSet::new(),
            rejected: 0,
            pending: VecDeque::new(),
            block,
            scores: Vec::new(),
        };
        s.schedule();
        s
    }
    fn schedule(&mut self) {
        self.pending.clear();
        for i in (0..self.target)
            .step_by(self.block)
            .chain(self.target..self.next)
        {
            let stop = if i < self.target {
                (i + self.block).min(self.target)
            } else {
                i + 1
            };
            let remaining: Vec<_> = (i..stop).filter(|n| !self.done.contains(n)).collect();
            if !remaining.is_empty() {
                self.pending.push_back(remaining)
            }
        }
        self.sort_pending();
    }
    fn sort_pending(&mut self) {
        if self.scores.is_empty() {
            return;
        }
        let scores = &self.scores;
        self.pending.make_contiguous().sort_by_key(|group| {
            let cost = group.iter().map(|&i| scores[i]).max().unwrap();
            (std::cmp::Reverse(cost), group[0])
        });
    }
    fn accept(&mut self, i: usize, failure: bool) -> Result<()> {
        ensure!(
            i < self.next && self.done.insert(i),
            "unleased or duplicate result {i}"
        );
        if self.train && failure {
            self.rejected += 1;
            ensure!(
                self.rejected <= self.target / 10,
                "high failure rate: {} failed starts",
                self.rejected
            );
            self.pending.push_back(vec![self.next]);
            self.sort_pending();
            self.next += 1;
        }
        Ok(())
    }
    fn complete(&self) -> bool {
        self.done.len() == self.next
            && self.done.len() - self.rejected == self.target
            && self.done.iter().copied().eq(0..self.next)
    }
    fn requeue(&mut self, slot: &mut Slot) {
        for group in std::mem::take(&mut slot.busy)
            .into_iter()
            .collect::<Vec<_>>()
            .chunk_by(|a, b| *b < self.target && *a / self.block == *b / self.block)
        {
            self.pending.push_front(group.to_vec());
        }
        self.sort_pending();
    }
    fn dispatch(&mut self, slots: &mut [Slot], timings: &mut impl Write) -> Result<()> {
        for (k, slot) in slots.iter_mut().enumerate() {
            if slot.writer.is_none() {
                continue;
            }
            let mut bytes = Vec::new();
            while slot.busy.len() < slot.n
                && let Some(group) = self.pending.pop_front()
            {
                for i in group {
                    ensure!(
                        slot.busy.insert(i) && !self.done.contains(&i),
                        "duplicate dispatch"
                    );
                    writeln!(timings, "{i}\t{k}\t{:.6}", crate::now())?;
                    bytes.extend_from_slice(&(i as u32).to_le_bytes());
                }
            }
            if !bytes.is_empty() {
                if slot.writer.as_mut().unwrap().write_all(&bytes).is_err() {
                    // A partial write may already have dispatched a game.
                    // Wait for EOF, then retry only unacknowledged indices.
                    slot.writer.take();
                }
            } else if slot.busy.is_empty() && self.pending.is_empty() {
                let _ = slot.close();
            }
        }
        Ok(())
    }
}

pub struct Batch<'a> {
    trainer: &'a mut Trainer,
    queue: Queue,
    frames: PathBuf,
    folder: PathBuf,
    bytes: usize,
    slots: Vec<Slot>,
    began: Instant,
    cache_count: usize,
    arrivals: File,
    dispatches: File,
}
impl<'a> Batch<'a> {
    pub fn prepare(trainer: &'a mut Trainer, base: &Path, folder: &Path) -> Result<Self> {
        let target = numeric(&trainer.job["target"])?;
        let k = trainer.job["kind"].as_str().unwrap();
        // Both starters of a training deal often run long together. Put
        // them on one host so a single slow matchup does not hold two
        // machines. Reserves are still released one at a time by accept().
        let plan_block = match k {
            "swap" | "actor-only" | "control" => 4,
            "train" => 2,
            _ => 1,
        };
        let frames = base.join("pending").join(&trainer.id);
        fs::create_dir_all(&frames)?;
        let mut s = Self {
            queue: Queue::new(target, k == "train", plan_block),
            trainer,
            frames,
            folder: folder.to_owned(),
            bytes: 0,
            slots: vec![],
            arrivals: File::create(folder.join("arrivals.tsv"))?,
            dispatches: File::create(folder.join("dispatches.tsv"))?,
            began: Instant::now(),
            cache_count: 0,
        };
        let mut i = 0;
        while i < s.queue.next {
            let path = s.frame(i);
            if path.exists() {
                let f = read_frame(&path)?;
                s.record(None, f, Some(i))?;
                s.cache_count += 1;
            }
            i += 1;
        }
        s.queue.scores = crate::priority::prepare(base, folder, &s.trainer.job, &s.trainer.id)?;
        s.queue.schedule();
        if s.cache_count > 0 {
            eprintln!("Restored {} checked frames.", s.cache_count)
        }
        Ok(s)
    }
    pub fn remaining(&self) -> usize {
        self.queue.next - self.queue.done.len()
    }
    pub fn layout(&mut self, shapes: &[usize], local: Option<usize>) {
        self.slots = shapes
            .iter()
            .enumerate()
            .map(|(k, &n)| Slot {
                n,
                local: local == Some(k),
                ..Slot::default()
            })
            .collect();
    }
    fn frame(&self, i: usize) -> PathBuf {
        self.frames.join(format!("{i}.frame"))
    }
    fn record(&mut self, slot: Option<usize>, f: Frame, expected: Option<usize>) -> Result<()> {
        let (i, row, tapes) = wrap(f.unpack(&self.trainer.id))?;
        let d = self.trainer.job["schedule"]
            .get(i)
            .context("unscheduled game")?;
        ensure!(
            expected.is_none_or(|n| i == n)
                && row["seed"] == d["seed"]
                && row["decks"] == d["deck_variants"],
            "wrong scheduled start"
        );
        let failure = row.get("error").is_some();
        if self.queue.train || self.trainer.job["kind"] == "probe" {
            ensure!(
                if failure {
                    tapes.is_empty() && row["error"].is_string()
                } else {
                    tapes.len() == 3
                        && row["block"] == d["block_id"]
                        && row["transcript"].is_u64()
                        && row["probe"].is_u64()
                },
                "incomplete training result"
            );
        } else if matches!(
            self.trainer.job["kind"].as_str(),
            Some("tapes" | "interventions")
        ) {
            let export = self.trainer.job["kind"] == "tapes";
            ensure!(
                tapes.is_empty()
                    && if failure {
                        !export && row["error"].is_string()
                    } else {
                        row["result"]["index"] == d["index"]
                            && if export {
                                row["result"]["tape"]
                                    .as_str()
                                    .is_some_and(|s| !s.is_empty())
                            } else {
                                row["result"]["pairs"].is_array()
                            }
                    },
                "invalid replay or intervention receipt at game {}",
                d["index"]
            );
        } else if !failure {
            if self.trainer.job["kind"] == "ranking" {
                ensure!(row["result"]["id"] == d["block_id"], "wrong rank point")
            } else {
                ensure!(
                    row["result"]["index"] == i
                        && matches!(
                            row["result"]["outcome"].as_str(),
                            Some("win" | "loss" | "draw" | "unfinished")
                        ),
                    "bad game receipt"
                )
            }
        }
        if let Some(k) = slot {
            ensure!(self.slots[k].busy.remove(&i), "return from wrong lease");
            self.slots[k].games += 1;
            let file = self.frame(i);
            let temp = file.with_extension("part");
            let mut w = File::create(&temp)?;
            wrap(f.send(&mut w))?;
            w.sync_data()?;
            fs::rename(temp, file)?;
        }
        self.queue.accept(i, failure)?;
        self.bytes += f.data.len() + 40;
        // Record arrival times separately from results. This table contains
        // neither the trajectory nor the game outcome.
        if let Some(k) = slot {
            writeln!(
                self.arrivals,
                "{}\t{}\t{:.6}\t{}\t{}",
                i,
                k,
                crate::now(),
                f.data.len() + 40,
                u8::from(failure)
            )?;
        }
        self.trainer.send(&f)?;
        if self.queue.done.len().is_multiple_of(50)
            || self.queue.complete()
            || self.remaining() <= 10
        {
            let json = json!({"elapsed":self.began.elapsed().as_secs_f64(),"starts":self.queue.done.len(),"remaining":self.queue.next-self.queue.done.len(),"failed":self.queue.rejected,"bytes":self.bytes,"states":self.slots.iter().map(|s|json!([s.n,s.games,s.busy.len()])).collect::<Vec<_>>()});
            save(&self.folder.join("progress.json"), &json)?;
            if self.remaining() > 10 || self.queue.complete() {
                eprintln!(
                    "collection {}/{} starts, {} replacements, {:.1}s, {:.1} MiB",
                    self.queue.done.len(),
                    self.queue.next,
                    self.queue.rejected,
                    self.began.elapsed().as_secs_f64(),
                    self.bytes as f64 / 1048576.
                );
            }
        }
        Ok(())
    }
    pub fn complete(&self) -> bool {
        self.queue.complete()
    }
    pub fn run(&mut self, rx: &Receiver<Event>) -> Result<()> {
        let limit = crate::lease_limit(
            self.queue.target,
            self.trainer.job["kind"].as_str().unwrap(),
        );
        loop {
            ensure!(
                !cancelled() && self.began.elapsed() < Duration::from_secs(limit + 50),
                "interrupted or exceeded job deadline"
            );
            if self.slots.iter().all(|s| s.offline) {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(300)) {
                Ok(Event::Ready(k, w)) => {
                    self.slots[k].writer = Some(w);
                    self.slots[k].started = Some(crate::now());
                    eprintln!(
                        "worker {k} ready, {} vCPUs, {:.1}s",
                        self.slots[k].n,
                        self.began.elapsed().as_secs_f64()
                    );
                }
                Ok(Event::Game(k, frame)) => self.record(Some(k), frame, None)?,
                Ok(Event::Offline(k, msg)) => {
                    let s = &mut self.slots[k];
                    if !msg.is_empty() {
                        eprintln!(
                            "worker {k}: {msg} | requeue {} missing indices",
                            s.busy.len()
                        )
                    }
                    s.clean = msg.is_empty();
                    s.offline = true;
                    s.writer.take();
                    self.queue.requeue(s);
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(_) => bail!("worker channel closed"),
            }
            self.queue.dispatch(&mut self.slots, &mut self.dispatches)?;
        }

        ensure!(
            self.complete(),
            "missing {} starts. Retained verified frames.",
            self.queue.next - self.queue.done.len()
        );
        Ok(())
    }
    pub fn commit(&mut self) -> Result<()> {
        ensure!(self.complete(), "incomplete coverage");
        self.arrivals.sync_all()?;
        self.dispatches.sync_all()?;
        let count = self.queue.done.len();
        let ledger = json!({"id":self.trainer.id,"resumed":self.cache_count,"starts":count,"bytes":self.bytes,
        "latest_result":crate::now(),"workers":self.slots.iter().enumerate().map(|(k,s)|{
            let mut row=json!({"id":k,"cpus":s.n,"started":s.started,"finished":s.finished,"games":s.games});
            if s.local {
                row["host"]=json!("raytracer");
                row["clean"]=json!(s.clean);
            }
            row
        }).collect::<Vec<_>>()});
        save(&self.folder.join("delivery.json"), &ledger)?;
        self.trainer.finish(&ledger, count)?;
        // The trainer now owns these exact bytes. Keep its per-game hashes.
        for i in 0..count {
            fs::remove_file(self.frame(i))?;
        }
        fs::remove_dir(&self.frames).context("remove empty, acknowledged frame directory")?;
        eprintln!(
            "Trainer verified all {count} starts. {} MiB returned.",
            self.bytes / 1048576
        );
        Ok(())
    }
    pub fn disconnect(&mut self) {
        for slot in &mut self.slots {
            slot.writer.take();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn out_of_order_exact_reserves() {
        let mut q = Queue::new(800, true, 1);
        for i in (0..800).rev() {
            q.accept(i, i == 31 || i == 540).unwrap();
        }
        assert_eq!(q.next, 802);
        assert!(q.accept(802, false).is_err());
        assert!(q.accept(31, true).is_err());
        q.accept(801, true).unwrap();
        q.accept(802, false).unwrap();
        assert!(!q.complete());
        q.accept(800, false).unwrap();
        assert!(q.complete());
        let mut bad = Queue::new(800, true, 1);
        for i in 0..80 {
            bad.accept(i, true).unwrap();
        }
        assert!(bad.accept(80, true).is_err());
    }
    #[test]
    fn both_starters_share_a_lease_but_reserves_remain_individual() {
        let mut q = Queue::new(800, true, 2);
        for b in 0..400 {
            assert_eq!(q.pending.pop_front().unwrap(), vec![b * 2, b * 2 + 1]);
        }
        for i in 0..800 {
            if i != 31 {
                q.accept(i, i == 770).unwrap();
            }
        }
        assert_eq!(q.pending.pop_front(), Some(vec![800]));
        assert!(q.pending.is_empty());
        q.schedule();
        assert_eq!(q.pending.pop_front(), Some(vec![31]));
        assert_eq!(q.pending.pop_front(), Some(vec![800]));
        q.accept(800, false).unwrap();
        q.accept(31, true).unwrap();
        assert_eq!(q.pending.pop_front(), Some(vec![801]));
        assert!(q.pending.is_empty());
        q.accept(801, false).unwrap();
        assert!(q.complete());
    }
    #[test]
    fn cost_order_is_stable_and_reserve_802_needs_three_failures() {
        let mut q = Queue::new(800, true, 2);
        q.scores = vec![1; 1200];
        q.scores[49] = 41;
        q.scores[120] = 41;
        q.scores[800] = 38;
        q.scores[801] = 42;
        q.scores[802] = 100;
        q.schedule();
        assert_eq!(q.pending.pop_front().unwrap(), vec![48, 49]);
        assert_eq!(q.pending.pop_front().unwrap(), vec![120, 121]);
        assert_eq!(q.pending.front().unwrap(), &vec![0, 1]);
        assert!(q.accept(800, false).is_err());
        q.accept(49, true).unwrap();
        assert_eq!(q.pending.front().unwrap(), &vec![800]);
        q.accept(121, true).unwrap();
        assert_eq!(q.pending.front().unwrap(), &vec![801]);
        assert!(q.accept(802, false).is_err());
        q.accept(120, true).unwrap();
        assert_eq!(q.pending.front().unwrap(), &vec![802]);
        q.schedule();
        assert_eq!(q.pending.pop_front().unwrap(), vec![802]);
        assert_eq!(q.pending.pop_front().unwrap(), vec![801]);
        assert_eq!(q.pending.pop_front().unwrap(), vec![800]);
        let mut s = Slot::default();
        s.busy.extend([800, 801, 802]);
        q.requeue(&mut s);
        for i in [802, 801, 800] {
            assert_eq!(q.pending.pop_front(), Some(vec![i]));
        }
        assert!(q.pending.iter().any(|a| a == &[48]));
        let pending = q.pending.iter().flatten().copied().collect::<Vec<_>>();
        for i in pending.into_iter().rev().chain([801, 802, 800]) {
            q.accept(i, false).unwrap();
        }
        assert!(q.complete());
    }
    #[test]
    fn restored_fifo_does_not_pair_two_unlocked_reserves() {
        let mut q = Queue::new(800, true, 2);
        q.accept(10, true).unwrap();
        q.accept(13, true).unwrap();
        q.schedule();
        assert_eq!(q.pending.pop_back(), Some(vec![801]));
        assert_eq!(q.pending.pop_back(), Some(vec![800]));
        assert!(q.pending.contains(&vec![11]) && q.pending.contains(&vec![12]));
    }
    #[test]
    fn blocks_and_eviction() {
        let mut q = Queue::new(10000, false, 4);
        assert_eq!(q.pending.len(), 2500);
        for i in 0..2500 {
            assert_eq!(
                q.pending.pop_front().unwrap(),
                (4 * i..4 * i + 4).collect::<Vec<_>>()
            );
        }
        let mut s = Slot::default();
        s.busy.extend([0, 2, 3, 9]);
        q.requeue(&mut s);
        assert_eq!(q.pending.pop_front().unwrap(), vec![9]);
        assert_eq!(q.pending.pop_front().unwrap(), vec![0, 2, 3]);
        for i in 0..10000 {
            q.accept(i, i % 4 == 0).unwrap();
        }
        assert!(q.complete());
        assert_eq!(q.next, 10000);
    }
}
