//! Dynamic world scoring on a single Linux fleet worker. A CPU slot can
//! belong to either a running game or one extra thread in a scoring pass.
//! The supervisor stays single-threaded. Only its game children score.
use crate::Result;
use std::{
    cell::Cell,
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed},
};

const MAX_CPUS: usize = 360;
const MAX_LANES: usize = 6;

struct Shared {
    limit: usize,
    lending: AtomicBool,
    // Zero means idle. Otherwise the value is the primary slot + 1 of
    // the game holding it. This lets waitpid recover even a SIGKILL.
    owner: [AtomicU32; MAX_CPUS],
    passes: [AtomicU32; MAX_LANES],
}
impl Shared {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            lending: AtomicBool::new(false),
            owner: [const { AtomicU32::new(0) }; MAX_CPUS],
            passes: [const { AtomicU32::new(0) }; MAX_LANES],
        }
    }
    fn claim(&self) -> Option<u32> {
        self.lending.store(false, Relaxed);
        (0..self.limit).find_map(|i| {
            let id = i as u32 + 1;
            self.owner[i]
                .compare_exchange(0, id, Relaxed, Relaxed)
                .ok()
                .map(|_| id)
        })
    }
    fn reap(&self, id: u32) {
        for o in &self.owner[..self.limit] {
            let _ = o.compare_exchange(id, 0, Relaxed, Relaxed);
        }
    }
    fn borrow(&self, id: u32, worlds: usize) -> Pass<'_> {
        let mut pass = Pass {
            shared: self,
            extra: [0; MAX_LANES - 1],
            len: 0,
        };
        let want = worlds.min(MAX_LANES).saturating_sub(1);
        if want > 0 && self.lending.load(Relaxed) {
            for (i, o) in self.owner[..self.limit].iter().enumerate() {
                if o.load(Relaxed) == 0 && o.compare_exchange(0, id, Relaxed, Relaxed).is_ok() {
                    pass.extra[pass.len] = i;
                    pass.len += 1;
                    if pass.len == want {
                        break;
                    }
                }
            }
        }
        self.passes[pass.len].fetch_add(1, Relaxed);
        pass
    }
}

/// A pass never waits for another scorer. Slots go back after the
/// scoped threads have joined, including on search failure or unwind.
pub(crate) struct Pass<'a> {
    shared: &'a Shared,
    extra: [usize; MAX_LANES - 1],
    len: usize,
}
impl Pass<'_> {
    pub fn lanes(&self) -> usize {
        1 + self.len
    }
}
impl Drop for Pass<'_> {
    fn drop(&mut self) {
        for &i in &self.extra[..self.len] {
            self.shared.owner[i].store(0, Relaxed);
        }
    }
}

thread_local! {
    // Only installed after fork, on the game thread. A scoring helper
    // never receives this capability and cannot recursively borrow.
    static CHILD:Cell<Option<(&'static Shared,u32)>>=const{Cell::new(None)};
}

pub(crate) fn borrow(worlds: usize) -> Option<Pass<'static>> {
    CHILD.get().map(|(s, id)| s.borrow(id, worlds))
}

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}
pub(crate) struct Budget(NonNull<Shared>);
impl Budget {
    pub fn new(n: usize) -> Result<Self> {
        if !(1..=MAX_CPUS).contains(&n) {
            return Err("invalid scoring budget".into());
        }
        // Linux x86-64: PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS.
        // A private mapping or an ordinary heap atomic would be copied on fork.
        let raw = unsafe { mmap(std::ptr::null_mut(), size_of::<Shared>(), 3, 0x21, -1, 0) };
        if raw as isize == -1 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let ptr = NonNull::new(raw.cast::<Shared>()).ok_or("null scoring mapping")?;
        // The fresh page-aligned mapping is exclusively owned before fork.
        unsafe { ptr.as_ptr().write(Shared::new(n)) };
        Ok(Self(ptr))
    }
    fn state(&self) -> &Shared {
        // Once published the only mutable fields are lock-free atomics.
        unsafe { self.0.as_ref() }
    }
    pub fn claim(&self) -> Option<u32> {
        self.state().claim()
    }
    pub fn reap(&self, id: u32) {
        self.state().reap(id)
    }
    pub fn lend(&self, enabled: bool) {
        self.state().lending.store(enabled, Relaxed)
    }
    /// # Safety
    /// Call only in an isolated child that terminates via _exit, never
    /// drops this mapping and never forks another game.
    pub unsafe fn enter_child(&self, id: u32) {
        let s: &'static Shared = unsafe { self.0.as_ref() };
        CHILD.set(Some((s, id)));
    }
    pub fn finish(&self) -> Result<()> {
        let s = self.state();
        if s.owner[..s.limit].iter().any(|o| o.load(Relaxed) != 0) {
            return Err("leaked scoring slot".into());
        }
        eprintln!(
            "scoring_passes_by_lanes={:?}",
            s.passes.each_ref().map(|n| n.load(Relaxed))
        );
        Ok(())
    }
}
impl Drop for Budget {
    fn drop(&mut self) {
        // The supervisor owns the mapping. Children have separate address spaces.
        unsafe {
            munmap(self.0.as_ptr().cast(), size_of::<Shared>());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn games_have_priority_and_loans_return_on_unwind() {
        let b = Budget::new(8).unwrap();
        let a = b.claim().unwrap();
        let c = b.claim().unwrap();
        let s = b.state();
        assert_eq!(s.borrow(a, 6).lanes(), 1);
        b.lend(true);
        let p = s.borrow(a, 10);
        assert_eq!(p.lanes(), 6);
        let q = s.borrow(c, 6);
        assert_eq!(q.lanes(), 2);
        assert!(b.claim().is_none());
        drop(p);
        assert_eq!(s.borrow(a, 6).lanes(), 1);
        drop(q);
        b.lend(true);
        let _ = std::panic::catch_unwind(|| {
            let _p = s.borrow(a, 6);
            panic!("early exit");
        });
        assert_eq!(s.borrow(c, 3).lanes(), 3);
        b.reap(a);
        b.reap(c);
        b.finish().unwrap();
    }
    #[test]
    fn reap_abandoned_slots_without_touching_other_games() {
        let s = Shared::new(5);
        let a = s.claim().unwrap();
        let b = s.claim().unwrap();
        s.lending.store(true, Relaxed);
        std::mem::forget(s.borrow(a, 6));
        assert_eq!(s.borrow(b, 6).lanes(), 1);
        s.reap(a);
        assert_eq!(s.borrow(b, 6).lanes(), 5);
        assert_eq!(s.owner[b as usize - 1].load(Relaxed), b);
    }
    #[test]
    fn saturated_pool_and_non_fleet_threads_stay_serial() {
        let s = Shared::new(4);
        let ids: Vec<_> = (0..4).map(|_| s.claim().unwrap()).collect();
        assert!(s.claim().is_none());
        assert!(borrow(6).is_none());
        s.lending.store(true, Relaxed);
        for &id in &ids {
            assert_eq!(s.borrow(id, 6).lanes(), 1)
        }
        s.reap(ids[1]);
        s.reap(ids[3]);
        assert_eq!(s.borrow(ids[0], 6).lanes(), 3);
    }
}
