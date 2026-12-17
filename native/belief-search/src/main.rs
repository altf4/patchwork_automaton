use std::process::ExitCode;

fn main() -> ExitCode {
    match belief_search::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("belief-search: {e}");
            ExitCode::FAILURE
        }
    }
}
