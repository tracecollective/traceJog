#![forbid(unsafe_code)]

use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use clap::Parser;
use tracejog::cli::{Cli, run_cli};

fn main() -> ExitCode {
    let cli = Cli::parse();
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    match run_cli(cli, &mut writer) {
        Ok(code) => {
            let _ = writer.flush();
            ExitCode::from(code as u8)
        }
        Err(err) => {
            let _ = writer.flush();
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
