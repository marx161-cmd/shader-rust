//! hub-sim: the music hub without a phone. Loads a real pack + a hub shader, plays the song's time forward at 60
//! frames per second (no waiting), applies mhub commands, and checks the feed it writes.
//!   hub-sim --pack <npz> --shader <glsl> [--from <s>] [--seconds <s>] [--dir <scratch dir>]
//!           [--cmd "<mhub words>"]... [--watch <slot>]... [--describe] [--genre-dir <dir>] [--check]
//! --genre-dir: where <pack stem>.gnr + labels.json are (default: genre_v1 next to the pack's folder); a missing side
//! file = no genre reading (every tap fully open).
//! --check runs the trigger-timing / range checks on every trigger / level slot and prints PASS / FAIL lines.
use music_hub::feed;
use music_hub::hub::{Hub, HubConfig, LiveInput, SongIn, NONE_S};
use music_hub::slots;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let many = |n: &str| args.iter().enumerate().filter(|(_, a)| *a == n).filter_map(|(i, _)| args.get(i + 1).cloned()).collect::<Vec<_>>();
    let flag = |n: &str| args.iter().any(|a| a == n);
    let (Some(pack), Some(shader)) = (opt("--pack"), opt("--shader")) else {
        eprintln!("usage: hub-sim --pack <npz> --shader <glsl> [--from s] [--seconds s] [--dir d] [--cmd words]... [--watch slot]... [--describe] [--genre-dir d] [--check]");
        std::process::exit(2);
    };
    let dir = opt("--dir").unwrap_or_else(|| format!("{}/hub-sim", std::env::temp_dir().display()));
    let from: f64 = opt("--from").and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let secs: f64 = opt("--seconds").and_then(|x| x.parse().ok()).unwrap_or(30.0);
    // the genre side files + labels.json: --genre-dir, else genre_v1 next to the pack's folder
    let gdir = opt("--genre-dir").unwrap_or_else(|| music_hub::genre::genre_dir_for(&pack, None));
    let cfg = HubConfig { shaders_dir: format!("{dir}/shaders"), feeds_dir: format!("{dir}/feeds"), state_dir: format!("{dir}/hub"), app_delay_s: feed::APP_DELAY_S, genre_dir: Some(gdir) };
    let mut hub = Hub::new(cfg.clone());
    let src = std::fs::read_to_string(&shader).expect("shader");
    hub.set_shader(Some(slots::parse(&shader, &src)));
    let t0 = std::time::Instant::now();
    hub.load_song_now(&pack).expect("pack");
    eprintln!("pack loaded + sources built in {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
    for c in many("--cmd") {
        let words: Vec<String> = c.split_whitespace().map(str::to_string).collect();
        let r = hub.command(&words);
        println!("$ mhub {c}\n[{}] {}", if r.ok { "ok" } else { "refused" }, r.text);
    }
    let live = LiveInput::default();
    let n = (secs * 60.0) as usize;
    let mut worst_tick = 0.0f64;
    let mut prev: Vec<[f32; 4]> = Vec::new();
    let mut fails = 0;
    let check = flag("--check");
    let sh = hub.shader.clone().unwrap();
    let feed_path = format!("{}/{}.bin", cfg.feeds_dir, sh.feed.clone().unwrap_or_default());
    for k in 0..n {
        let now = 1000.0 + k as f64 / 60.0;
        let s = SongIn { path: pack.clone(), t_now: from + k as f64 / 60.0, rate: 1.0, anchored: true };
        let a = std::time::Instant::now();
        hub.tick(now, Some(&s), &live);
        worst_tick = worst_tick.max(a.elapsed().as_secs_f64());
        if check {
            let outs: Vec<[f32; 4]> = sh.slots.iter().map(|x| hub.slot_out(&x.name).unwrap()).collect();
            for (j, sl) in sh.slots.iter().enumerate() {
                let v = outs[j];
                if v.iter().any(|x| !x.is_finite()) {
                    println!("FAIL {} not finite at frame {k}: {v:?}", sl.name);
                    fails += 1;
                }
                if !sl.is_trigger() {
                    let (lo, hi) = sl.range();
                    if (v[0] as f64) < lo - 1e-6 || (v[0] as f64) > hi + 1e-6 {
                        println!("FAIL {} = {} outside {lo}..{hi}", sl.name, v[0]);
                        fails += 1;
                    }
                } else if v[0] as f64 > sl.lead + 1e-3 && (v[0] as f64) < NONE_S {
                    println!("FAIL {} announced {} s ahead (lead {})", sl.name, v[0], sl.lead);
                    fails += 1;
                }
            }
            prev = outs;
        }
    }
    let _ = prev;
    if let Some((seq, _, tc, recs)) = feed::read(&feed_path) {
        println!("feed {feed_path}: seq {seq}, t_cur {tc:.3}, {} records: {}", recs.len(), recs.iter().map(|r| format!("{}={:?}", r.0, r.3)).collect::<Vec<_>>().join(" "));
    }
    println!("worst tick {:.3} ms over {n} frames", worst_tick * 1000.0);
    for w in many("--watch") {
        let r = hub.command(&["watch".into(), w.clone(), format!("{}", secs.min(60.0))]);
        println!("$ mhub watch {w}\n{}", r.text);
    }
    if flag("--describe") {
        println!("{}", hub.command(&["describe".into()]).text);
    }
    for l in hub.log.drain(..) {
        eprintln!("{l}");
    }
    if check {
        println!("{}", if fails == 0 { "CHECK PASS".to_string() } else { format!("CHECK FAIL ({fails})") });
        std::process::exit(if fails == 0 { 0 } else { 1 });
    }
}
