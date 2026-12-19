//! Offline learning curves from immutable receipts, including transitions
//! between learner builds. Never modify the collector's evidence.
use std::{env, path::PathBuf};
type Result<T> = std::result::Result<T, String>;
fn io(e: std::io::Error) -> String {
    e.to_string()
}
#[allow(dead_code)]
#[path = "../../belief-search/src/net.rs"]
mod net;
#[allow(dead_code)]
#[path = "../../belief-search/src/rl_report.rs"]
mod rl_report;
fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [work, out] = args.as_slice() else {
        return Err("report WORK_DIR OUTPUT_DIR".into());
    };
    if !work.join("round-001/receipt.json").is_file() {
        return Err("no accepted rounds".into());
    }
    rl_report::chart_to(work, out)
}
