//! Return glibc's free arena pages between games on Linux. Instrument
//! allocated and free bytes separately from the high-water mark.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod linux {
    #[repr(C)]
    struct Info {
        fields: [usize; 10],
    }
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
        fn mallinfo2() -> Info;
    }
    pub fn trim() {
        // glibc marks both interfaces MT-safe. No pointers or references
        // from Rust are passed. Diagnostics never modify inference state.
        unsafe {
            let before = mallinfo2().fields;
            if before[8] > 128 << 20 {
                malloc_trim(0);
            }
            eprintln!(
                "heap allocated_mib={} arena_free_mib={} mapped_mib={}",
                before[7] >> 20,
                before[8] >> 20,
                before[4] >> 20
            );
        }
    }
}
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub use linux::trim;
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim() {}

pub fn peak() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|m| {
            m.lines()
                .find(|l| l.starts_with("VmHWM:"))?
                .split_whitespace()
                .nth(1)?
                .parse()
                .ok()
        })
        .unwrap_or_default()
}
