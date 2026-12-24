//! Optional wall clock guard for interactive play. A single uninterruptible
//! simulator call must not hold the move hostage. Drop expired replies and
//! refuse to start another worker while one is draining.
use crate::{Result, play::catch_engine};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Default)]
pub struct Guard {
    pending: Option<JoinHandle<()>>,
}
impl Guard {
    pub fn run<T: Send + 'static>(
        &mut self,
        until: Instant,
        external: Option<&AtomicBool>,
        task: impl FnOnce(&AtomicBool) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        if external.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err("search_cancelled".into());
        }
        if Instant::now() >= until {
            return Err("search_timeout".into());
        }
        if self.pending.as_ref().is_some_and(|h| !h.is_finished()) {
            return Err("search_worker_busy".into());
        }
        let abort = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&abort);
        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("belief-search".into())
            .stack_size(12 * 1024 * 1024)
            .spawn(move || {
                let result = catch_engine(|| task(&signal));
                let _ = tx.send(result);
            })
            .map_err(|_| "search_worker_unavailable")?;
        let reason = loop {
            if external.is_some_and(|f| f.load(Ordering::Relaxed)) {
                break "search_cancelled";
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break "search_timeout";
            }
            let wait = if external.is_some() {
                left.min(Duration::from_millis(1))
            } else {
                left
            };
            match rx.recv_timeout(wait) {
                Ok(value) => {
                    if Instant::now() >= until {
                        break "search_timeout";
                    }
                    if external.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        break "search_cancelled";
                    }
                    return value;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break "search_worker_stopped",
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        };
        abort.store(true, Ordering::Relaxed);
        self.pending = Some(handle);
        Err(reason.into())
    }
}

/// A separate clock belongs to each seat. Only that seat's physical
/// decisions advance it. Simulations never use a physical game clock.
#[derive(Default)]
pub(crate) struct Clock {
    turn: Option<u32>,
    spent: Duration,
    started: Option<Instant>,
}
impl Clock {
    pub fn begin(&mut self, turn: u32, start: Instant) {
        if self.turn != Some(turn) {
            self.turn = Some(turn);
            self.spent = Duration::ZERO;
        }
        self.started = Some(start);
    }

    pub fn finish(&mut self) {
        if let Some(start) = self.started.take() {
            self.spent += start.elapsed();
        }
    }

    /// Count the work already spent obtaining the proposal.
    pub fn hard_limit(&self, start: Instant, ms: u64, turn_ms: Option<u64>) -> Instant {
        let first = self.started.unwrap_or(start);
        let mut hard = first + Duration::from_millis(ms);
        if let Some(t) = turn_ms {
            let remaining = Duration::from_millis(t).saturating_sub(self.spent);
            hard = hard.min(first + remaining);
        }
        hard
    }

    /// Leave time to validate and dispatch the chosen move.
    pub fn limit(&self, start: Instant, ms: u64, turn_ms: Option<u64>) -> Result<Instant> {
        let hard = self.hard_limit(start, ms, turn_ms);
        let reserve = Duration::from_millis((ms / 10).min(250));
        let soft = hard.checked_sub(reserve).ok_or("clock_budget_exhausted")?;
        if soft <= start {
            return Err("clock_budget_exhausted".into());
        }
        Ok(soft)
    }
}

#[cfg(test)]
mod clock_tests {
    use super::*;

    #[test]
    fn separate_turn_and_decision_caps_exclude_opponent_wait() {
        let mut c = Clock::default();
        let t = Instant::now();
        c.begin(1, t);
        assert_eq!(
            c.limit(t + Duration::from_secs(1), 30_000, Some(45_000))
                .unwrap(),
            t + Duration::from_millis(29_750)
        );
        c.finish();
        c.spent = Duration::from_secs(42);
        let next = t + Duration::from_secs(60);
        c.begin(1, next);
        assert_eq!(
            c.hard_limit(next, 30_000, Some(45_000)),
            next + Duration::from_secs(3)
        );
        assert_eq!(
            c.limit(next, 30_000, Some(45_000)).unwrap(),
            next + Duration::from_millis(2750)
        );
        assert!(
            c.limit(next + Duration::from_secs(3), 30_000, Some(45_000))
                .is_err()
        );
        c.spent = Duration::from_secs(45);
        assert!(c.limit(next, 30_000, Some(45_000)).is_err());
        c.begin(2, next);
        assert_eq!(c.spent, Duration::ZERO);
        assert_eq!(
            c.limit(next, 30_000, Some(45_000)).unwrap(),
            next + Duration::from_millis(29_750)
        );
    }
}
