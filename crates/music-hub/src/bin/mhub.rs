//! mhub: the music hub's command (talks to the running shader-audio process). Start with `mhub describe`.
//! Exit status: 0 done, 1 refused (nothing changed; the text says why and what would work), 3 hub not reachable.
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let sock = music_hub::server::default_sock();
    let mut s = match UnixStream::connect(&sock) {
        Ok(s) => s,
        Err(e) => {
            let home = std::env::var("HOME").unwrap_or_default();
            let flag = format!("{home}/.shader/music_hub");
            let on = std::path::Path::new(&flag).exists();
            println!(
                "The music hub is not answering at {sock} ({e}). It runs inside shader-audio. {}",
                if on {
                    "Its switch file ~/.shader/music_hub is there, so shader-audio is probably not running: start it with `bash ~/shader-audio/ensure.sh` (it picks the switch up within a second)."
                } else {
                    "It is switched OFF: `touch ~/.shader/music_hub` turns it on (shader-audio notices within a second); removing that file turns it off."
                }
            );
            std::process::exit(3);
        }
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let line = format!("{}\n", args.join("\u{1f}"));
    if s.write_all(line.as_bytes()).is_err() {
        println!("The music hub closed the connection before the command was sent; nothing changed.");
        std::process::exit(3);
    }
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    let (code, text) = out.split_once('\n').unwrap_or(("1", out.as_str()));
    print!("{text}");
    if !text.ends_with('\n') {
        println!();
    }
    std::process::exit(if code == "0" { 0 } else if out.is_empty() { 3 } else { 1 });
}
