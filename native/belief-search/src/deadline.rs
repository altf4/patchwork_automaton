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
