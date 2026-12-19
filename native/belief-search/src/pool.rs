//! Single-threaded Linux supervisor. Load immutable weights once, fork
//! isolated games, and reap each child before reporting its outcome. The
//! hard limit covers even an engine call that never returns. The parent
//! never accepts partial output. Only exact child pids are signaled.
use crate::{Result, io};
use std::{
    fs,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Debug)]
pub(crate) enum Lease {
    Game(usize),
    #[cfg(feature = "fleet")]
    Pending,
    End,
}
#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::os::raw::c_int;
    unsafe extern "C" {
        fn fork() -> c_int;
        fn waitpid(pid: c_int, status: *mut c_int, flags: c_int) -> c_int;
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn _exit(status: c_int) -> !;
        fn prctl(option: c_int, ...) -> c_int;
        fn getppid() -> c_int;
    }

    struct Process {
        pid: c_int,
        index: usize,
        start: Instant,
        timed_out: bool,
        #[cfg(feature = "fleet")]
        slot: Option<u32>,
    }
    impl Drop for Process {
        fn drop(&mut self) {
            // The child belongs to this parent. Its pid cannot be reused until
            // reaped. Cleanup also runs on I/O failure or an early return.
            if self.pid > 0 {
                unsafe {
                    kill(self.pid, 9);
                }
                let mut status = 0;
                while unsafe { waitpid(self.pid, &mut status, 0) } < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                {
                }
            }
        }
    }

    pub fn run(
        count: usize,
        workers: usize,
        seconds: u64,
        folder: &Path,
        job: impl Fn(usize) -> Result<Vec<u8>>,
        finish: impl FnMut(usize, Result<Vec<u8>>) -> Result<()>,
    ) -> Result<()> {
        if workers > 96 {
            return Err("invalid process budget".into());
        }
        let mut range = 0..count;
        leased(
            workers,
            seconds,
            folder,
            #[cfg(feature = "fleet")]
            false,
            || Ok(range.next().map_or(Lease::End, Lease::Game)),
            job,
            finish,
        )
    }

    // Only the fleet can opt in to lending idle game slots to world
    // scoring. The fixed protocol above retains its original admission limit.
    pub(crate) fn leased(
        workers: usize,
        seconds: u64,
        folder: &Path,
        #[cfg(feature = "fleet")] dynamic: bool,
        mut receive: impl FnMut() -> Result<Lease>,
        job: impl Fn(usize) -> Result<Vec<u8>>,
        mut finish: impl FnMut(usize, Result<Vec<u8>>) -> Result<()>,
    ) -> Result<()> {
        if workers == 0 || workers > 360 || seconds == 0 {
            return Err("invalid process budget".into());
        }
        // The CLI starts no runtime pools. Never use fork after any worker
        // threads have started or from an embedding application's thread.
        if fs::read_dir("/proc/self/task").map_err(io)?.count() != 1 {
            return Err("supervisor must be single threaded".into());
        }
        fs::create_dir(folder).map_err(io)?;
        let parent = std::process::id() as i32;
        let mut ended = false;
        #[cfg(feature = "fleet")]
        let budget = dynamic
            .then(|| crate::scoring_slots::Budget::new(workers))
            .transpose()?;
        #[cfg(feature = "fleet")]
        let mut waiting = None;
        let mut jobs = Vec::<Process>::new();
        let name = |j| folder.join(format!("{j}.receipt"));
        let deadline = Duration::from_secs(seconds);
        std::io::stdout().flush().map_err(io)?;
        while !ended || !jobs.is_empty() {
            while jobs.len() < workers && !ended {
                #[cfg(feature = "fleet")]
                let lease = match waiting.take() {
                    Some(i) => Lease::Game(i),
                    None => receive()?,
                };
                #[cfg(not(feature = "fleet"))]
                let lease = receive()?;
                let next = match lease {
                    Lease::Game(i) => i,
                    #[cfg(feature = "fleet")]
                    Lease::Pending => break,
                    Lease::End => {
                        ended = true;
                        break;
                    }
                };
                #[cfg(feature = "fleet")]
                let slot = if let Some(b) = &budget {
                    // A late replacement has priority over new loans.
                    // Keep its lease until an in-progress pass joins.
                    let Some(slot) = b.claim() else {
                        waiting = Some(next);
                        break;
                    };
                    Some(slot)
                } else {
                    None
                };
                let path = name(next);
                // Only CPU slot accounting is shared and writable. No
                // inherited output handle is used.
                let pid = unsafe { fork() };
                if pid < 0 {
                    return Err(std::io::Error::last_os_error().to_string());
                }
                if pid == 0 {
                    // Linux PR_SET_PDEATHSIG. Check the parent again after
                    // registration to close the process-exit race.
                    if unsafe { prctl(1, 9i32, 0usize, 0usize, 0usize) } != 0
                        || unsafe { getppid() } != parent
                    {
                        unsafe { _exit(3) }
                    }
                    #[cfg(feature = "fleet")]
                    if let (Some(b), Some(slot)) = (&budget, slot) {
                        // This branch always calls _exit below.
                        unsafe { b.enter_child(slot) };
                    }
                    let output = crate::play::catch_engine(|| job(next));
                    let (status, bytes) = match output {
                        Ok(b) => (0, b),
                        Err(e) => (1, e.into_bytes()),
                    };
                    let code = if fs::write(path, bytes).is_ok() {
                        status
                    } else {
                        3
                    };
                    unsafe { _exit(code) }
                }
                jobs.push(Process {
                    pid,
                    index: next,
                    start: Instant::now(),
                    timed_out: false,
                    #[cfg(feature = "fleet")]
                    slot,
                });
            }
            #[cfg(feature = "fleet")]
            if let Some(b) = &budget {
                b.lend(waiting.is_none() && jobs.len() < workers);
            }
            let mut done = false;
            for j in (0..jobs.len()).rev() {
                let p = &mut jobs[j];
                let mut status = 0;
                let rc = unsafe { waitpid(p.pid, &mut status, 1) }; // WNOHANG
                if rc < 0 {
                    let e = std::io::Error::last_os_error();
                    if e.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    p.pid = 0;
                    return Err(e.to_string());
                }
                if rc == 0 {
                    if !p.timed_out && p.start.elapsed() >= deadline {
                        p.timed_out = true;
                        unsafe {
                            kill(p.pid, 9);
                        }
                    }
                    continue;
                }
                p.pid = 0;
                let p = jobs.swap_remove(j);
                #[cfg(feature = "fleet")]
                if let (Some(b), Some(slot)) = (&budget, p.slot) {
                    b.reap(slot);
                }
                let path = name(p.index);
                let row = if p.timed_out {
                    Err("worker_timeout".into())
                } else if status & 127 != 0 {
                    Err(format!("worker_signal_{}", status & 127))
                } else {
                    match status >> 8 {
                        0 => Ok(fs::read(&path).map_err(io)?),
                        1 => Err(fs::read_to_string(&path).map_err(io)?),
                        _ => return Err("child setup or output failed".into()),
                    }
                };
                if path.exists() {
                    fs::remove_file(&path).map_err(io)?;
                }
                finish(p.index, row)?;
                done = true;
            }
            if !done {
                std::thread::sleep(Duration::from_millis(3));
            }
        }
        #[cfg(feature = "fleet")]
        if let Some(b) = &budget {
            b.finish()?;
        }
        fs::remove_dir(folder).map_err(io)?;
        Ok(())
    }
}
#[cfg(all(feature = "fleet", target_os = "linux"))]
pub(crate) use linux::leased;
#[cfg(target_os = "linux")]
pub use linux::run;
#[cfg(not(target_os = "linux"))]
pub fn run(
    _: usize,
    _: usize,
    _: u64,
    _: &Path,
    _: impl Fn(usize) -> Result<Vec<u8>>,
    _: impl FnMut(usize, Result<Vec<u8>>) -> Result<()>,
) -> Result<()> {
    Err("stand-alone game supervision requires Linux".into())
}

// Imported results use the original scoring callback. An incomplete import
// fails closed rather than silently playing missing games on the trainer.
pub(crate) fn run_or_import(
    imported: Option<Vec<Result<Vec<u8>>>>,
    count: usize,
    workers: usize,
    seconds: u64,
    folder: &Path,
    job: impl Fn(usize) -> Result<Vec<u8>>,
    mut finish: impl FnMut(usize, Result<Vec<u8>>) -> Result<()>,
) -> Result<()> {
    if let Some(rows) = imported {
        if rows.len() != count {
            return Err("incomplete remote panel".into());
        }
        for (i, r) in rows.into_iter().enumerate() {
            finish(i, r)?;
        }
        Ok(())
    } else {
        run(count, workers, seconds, folder, job, finish)
    }
}
