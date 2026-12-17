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
        mut finish: impl FnMut(usize, Result<Vec<u8>>) -> Result<()>,
    ) -> Result<()> {
        if workers == 0 || workers > 96 || seconds == 0 {
            return Err("invalid process budget".into());
        }
        // The CLI starts no runtime pools. Never use fork after any worker
        // threads have started or from an embedding application's thread.
        if fs::read_dir("/proc/self/task").map_err(io)?.count() != 1 {
            return Err("supervisor must be single threaded".into());
        }
        fs::create_dir(folder).map_err(io)?;
        let parent = std::process::id() as i32;
        let mut next = 0;
        let mut jobs = Vec::<Process>::new();
        let name = |j| folder.join(format!("{j}.receipt"));
        let deadline = Duration::from_secs(seconds);
        std::io::stdout().flush().map_err(io)?;
        while next < count || !jobs.is_empty() {
            while jobs.len() < workers && next < count {
                let path = name(next);
                // All inherited resources are backed by read-only tables or
                // process-private memory. No inherited output handle is used.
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
                });
                next += 1;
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
        fs::remove_dir(folder).map_err(io)?;
        Ok(())
    }
}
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
