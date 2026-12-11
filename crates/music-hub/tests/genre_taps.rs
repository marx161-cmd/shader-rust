//! Genre taps against a REAL pack (comrade: features_v2, set HUB_TEST_PACK for another) with a SYNTHETIC side file
//! (known shares: style 0 = 0.8, style 1 = 0.2 everywhere), so every effect has an exact expected value; plus one
//! check with the pack's real side file (genre_v1 next to features_v2). Skipped (passes with a note) without a pack.
use music_hub::feed;
use music_hub::genre;
use music_hub::hub::{Hub, HubConfig, LiveInput, SongIn};
use music_hub::slots;

const SHADER: &str = "#version 300 es\n#define FEED hubgenre_ci\n\
// HUB_SLOT pulse : trigger lead 1.0 : tapped kick lane\n\
// HUB_SLOT twin : trigger lead 1.0 : the same lane without a tap\n\
// HUB_SLOT glow : level 0..1 : tapped level with a route\n\
// HUB_SLOT glow_twin : level 0..1 : the same without a tap\n\
// HUB_SLOT mood : level 0..2 rest 0.5 : list only, no routes\n\
// HUB_SLOT spare : level 0..1 : for genre sources\n\
// HUB_ROUTE kick.hit pulse 1\n// HUB_ROUTE kick.hit twin 1\n// HUB_ROUTE mix.energy glow 1\n// HUB_ROUTE mix.energy glow_twin 1\n\
// HUB_GENRE pulse : Aa---One\n\
// HUB_GENRE glow : Aa---One\n\
// HUB_GENRE mood : Aa---One | Bb---Typo Style\n\
// HUB_GENRE nosuch : Aa---One\n";

const NAMES: [&str; 5] = ["Aa---One", "Aa---Two", "Bb---Three", "Bb---Four", "Cc, & Dd---Five"];

fn pack_path() -> Option<String> {
    let p = std::env::var("HUB_TEST_PACK").unwrap_or_else(|_| format!("{}/.local/share/shader-backdrop/features_v2/Hozier - Work Song.68eae86c.npz", std::env::var("HOME").unwrap_or_default()));
    std::path::Path::new(&p).exists().then_some(p)
}

fn scratch(name: &str) -> String {
    let d = format!("{}/music-hub-genre-{}-{name}", std::env::temp_dir().display(), std::process::id());
    let _ = std::fs::create_dir_all(format!("{d}/genre"));
    d
}

/// labels.json + a side file for `pack` in <dir>/genre: style 0 score 200, style 1 score 50 (shares 0.8 / 0.2)
fn synth(dir: &str, pack: &str, with_side: bool) {
    let g = format!("{dir}/genre");
    std::fs::write(format!("{g}/labels.json"), serde_json::json!({"classes": NAMES}).to_string()).unwrap();
    if with_side {
        let rows: Vec<Vec<(u16, u8)>> = (0..600).map(|_| vec![(0, 200), (1, 50)]).collect();
        std::fs::write(genre::side_path(pack, Some(&g)), genre::encode(&rows, 12, 0.992, 2.048, 0.0, 5)).unwrap();
    }
}

fn hub(dir: &str, pack: &str, shader: &str, gdir: Option<String>) -> Hub {
    let cfg = HubConfig { shaders_dir: format!("{dir}/shaders"), feeds_dir: format!("{dir}/feeds"), state_dir: format!("{dir}/hub"), app_delay_s: feed::APP_DELAY_S, genre_dir: gdir };
    let mut h = Hub::new(cfg);
    h.set_shader(Some(slots::parse("ci.glsl", shader)));
    h.load_song_now(pack).unwrap();
    h
}

fn cmd(h: &mut Hub, c: &str) -> (bool, String) {
    let r = h.command(&c.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    (r.ok, r.text)
}

thread_local! {
    /// the wall clock keeps running across play() calls (watch windows are wall time)
    static WALL: std::cell::Cell<u64> = const { std::cell::Cell::new(60_000) };
}

fn play(h: &mut Hub, pack: &str, from: f64, secs: f64, mut f: impl FnMut(&Hub, usize)) {
    let live = LiveInput::default();
    for k in 0..(secs * 60.0) as usize {
        let s = SongIn { path: pack.into(), t_now: from + k as f64 / 60.0, rate: 1.0, anchored: true };
        let w = WALL.with(|c| {
            c.set(c.get() + 1);
            c.get()
        });
        h.tick(w as f64 / 60.0, Some(&s), &live);
        f(h, k);
    }
}

/// (firings of pulse, firings of twin) as last-strength values, frame by frame
fn firings(h: &mut Hub, pack: &str, from: f64, secs: f64) -> (Vec<f32>, Vec<f32>) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (mut pa, mut pb) = ([0f32; 4], [0f32; 4]);
    play(h, pack, from, secs, |h, k| {
        let (oa, ob) = (h.slot_out("pulse").unwrap(), h.slot_out("twin").unwrap());
        if k > 0 && oa[2] < pa[2] {
            a.push(oa[3]);
        }
        if k > 0 && ob[2] < pb[2] {
            b.push(ob[3]);
        }
        pa = oa;
        pb = ob;
    });
    (a, b)
}

#[test]
fn the_three_effects_with_known_shares() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("effects");
    synth(&dir, &pack, true);
    let mut h = hub(&dir, &pack, SHADER, Some(format!("{dir}/genre")));
    // the unknown style and the unknown slot are warnings (never a silent drop), with a did-you-mean
    let d = h.describe();
    assert!(d.contains("'Bb---Typo Style' is not a genre style"), "{d}");
    assert!(d.contains("HUB_GENRE names the slot 'nosuch'"), "{d}");
    // TRIGGER: strength x 0.8, the same firings as the untapped twin
    let (a, b) = firings(&mut h, &pack, 40.0, 30.0);
    assert!(b.len() > 10, "twin fired {}", b.len());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y * 0.8).abs() < 1e-4, "{x} vs 0.8 x {y}");
    }
    assert!((h.opening_now("pulse").unwrap() - 0.8).abs() < 1e-9);
    assert!(h.opening_now("twin").is_none());
    // LEVEL with routes: (value above lo) x 0.8; LEVEL list-only: lo + (hi - lo) x opening = 1.6
    play(&mut h, &pack, 80.0, 3.0, |h, _| {
        let (g, t) = (h.slot_out("glow").unwrap()[0], h.slot_out("glow_twin").unwrap()[0]);
        assert!((g - t * 0.8).abs() < 1e-5, "{g} vs 0.8 x {t}");
        assert!((h.slot_out("mood").unwrap()[0] - 1.6).abs() < 1e-5);
    });
    // GAIN: opening x gain, at most 1
    assert!(cmd(&mut h, "tap mood gain 1.1").0);
    play(&mut h, &pack, 90.0, 0.5, |_, _| {});
    assert!((h.slot_out("mood").unwrap()[0] - 1.76).abs() < 1e-4);
    assert!(cmd(&mut h, "tap mood gain 3").0);
    play(&mut h, &pack, 91.0, 0.5, |_, _| {});
    assert!((h.slot_out("mood").unwrap()[0] - 2.0).abs() < 1e-5);
    // HELD BACK: a tap on style 1 (share 0.2) x gain 0.2 = 0.04 < 0.05: pulse never fires; watch says so
    assert!(cmd(&mut h, "tap pulse rm Aa---One").0); // the list is empty now -> no tap
    assert!(h.opening_now("pulse").is_none());
    let (ok, t) = cmd(&mut h, "tap pulse add Aa---Two");
    assert!(ok, "{t}");
    assert!(cmd(&mut h, "tap pulse gain 0.2").0);
    let (a, b) = firings(&mut h, &pack, 40.0, 30.0);
    assert!(a.is_empty() && b.len() > 10, "{} fired", a.len());
    let (_, w) = cmd(&mut h, "watch pulse 30");
    let v: serde_json::Value = serde_json::from_str(&w).unwrap();
    assert_eq!(v["genre_tap"]["held_back"].as_u64().unwrap() as usize, b.len(), "{w}");
    assert!((v["genre_tap"]["opening"]["mean"].as_f64().unwrap() - 0.04).abs() < 1e-3, "{w}");
    assert!(v["summary"].as_str().unwrap().contains("held back"), "{w}");
    // a genre SOURCE: genre.aa_one = 0.8, genre.aa (the family) = 1.0
    assert!(cmd(&mut h, "route add genre.aa_one spare 1").0);
    play(&mut h, &pack, 100.0, 0.5, |_, _| {});
    assert!((h.slot_out("spare").unwrap()[0] - 0.8).abs() < 1e-5);
    let (ok, t) = cmd(&mut h, "route add genre.aa_onee spare 1");
    assert!(!ok && t.contains("genre.aa_one"), "{t}");
    // undo / reset cover the taps; reset = the shader's HUB_GENRE lines
    let (ok, t) = cmd(&mut h, "undo"); // the route
    assert!(ok, "{t}");
    let (ok, _) = cmd(&mut h, "undo"); // the gain 0.2
    assert!(ok);
    play(&mut h, &pack, 101.0, 0.1, |_, _| {});
    assert!((h.opening_now("pulse").unwrap() - 0.2).abs() < 1e-9);
    assert!(cmd(&mut h, "reset").0);
    play(&mut h, &pack, 102.0, 0.1, |_, _| {});
    assert!((h.opening_now("pulse").unwrap() - 0.8).abs() < 1e-9);
    assert!((h.slot_out("mood").unwrap()[0] - 1.6).abs() < 1e-4);
    // the patch file keeps the taps (saved) and a new hub reads them back
    assert!(cmd(&mut h, "tap glow clear").0);
    let mut h2 = hub(&dir, &pack, SHADER, Some(format!("{dir}/genre")));
    play(&mut h2, &pack, 50.0, 0.1, |_, _| {});
    assert!(h2.opening_now("glow").is_none() && h2.opening_now("pulse").is_some());
}

#[test]
fn missing_side_file_means_fully_open() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("missing");
    synth(&dir, &pack, false);
    let mut h = hub(&dir, &pack, SHADER, Some(format!("{dir}/genre")));
    let (a, b) = firings(&mut h, &pack, 40.0, 20.0);
    assert_eq!(a, b);
    play(&mut h, &pack, 80.0, 2.0, |h, _| {
        assert_eq!(h.slot_out("glow").unwrap()[0], h.slot_out("glow_twin").unwrap()[0]);
        assert_eq!(h.slot_out("mood").unwrap()[0], 0.5); // list-only level rests
    });
    assert_eq!(h.opening_now("pulse"), Some(1.0));
    let (ok, t) = cmd(&mut h, "genre");
    assert!(ok && t.starts_with("No genre reading (no genre side file"), "{t}");
    let recs = feed::read(&format!("{dir}/feeds/hubgenre_ci.bin")).unwrap().3;
    assert_eq!(recs.last().unwrap().0, "hub_genre");
    assert_eq!(recs.last().unwrap().3, [0.0, 0.0, -1.0, 0.0]);
}

#[test]
fn verbs_teach() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("verbs");
    synth(&dir, &pack, true);
    let mut h = hub(&dir, &pack, SHADER, Some(format!("{dir}/genre")));
    play(&mut h, &pack, 30.0, 0.2, |_, _| {});
    for (c, want) in [
        ("tap pulse add One", "Did you mean Aa---One"),
        ("tap pulse add Aa", "'Aa---*'"),
        ("tap add pulse Aa---Two", "The slot comes first"),
        ("tap pluse add Aa---Two", "Did you mean pulse"),
        ("tap pulse add", "Say which style"),
        ("tap pulse add Aa---One", "already on the list"),
        ("tap pulse rm Bb---Four", "not on the list"),
        ("tap twin gain 2", "no genre list yet"),
        ("tap pulse gain lots", "a number"),
        ("tap pulse fly", "not a verb"),
        ("genre what", "not a verb"),
    ] {
        let (ok, t) = cmd(&mut h, c);
        assert!(!ok && t.contains(want), "{c}: {t}");
    }
    let (ok, t) = cmd(&mut h, "tap twin add Aa---Two | Cc, & Dd---Five");
    assert!(ok && t.contains("twin's genre tap lists 2 style(s)") && t.contains("open 0.20 now"), "{t}");
    let (ok, t) = cmd(&mut h, "tap twin add Bb---*");
    assert!(ok && t.contains("lists 4 style(s)"), "{t}");
    let (ok, t) = cmd(&mut h, "tap twin rm Bb---Three");
    assert!(!ok && t.contains("covered by the entry 'Bb---*'"), "{t}");
    let (ok, t) = cmd(&mut h, "tap twin list");
    assert!(ok && t.contains("\"entries\"") && t.contains("Cc, & Dd---Five"), "{t}");
    let (ok, t) = cmd(&mut h, "genre styles aa");
    assert!(ok && t.contains("2 style(s) match") && t.contains("genre.aa_two"), "{t}");
    let (ok, t) = cmd(&mut h, "genre");
    assert!(ok && t.starts_with("The music now reads as Aa---One 80 %, Aa---Two 20 %."), "{t}");
    let (_, t) = cmd(&mut h, "history");
    assert!(t.contains("tap twin add Bb---*"), "{t}");
    let d = h.describe();
    let v: serde_json::Value = serde_json::from_str(&d).expect("describe is JSON");
    assert_eq!(v["genre"]["reading"], "known");
    assert_eq!(v["genre"]["now"][0]["style"], "Aa---One");
    assert!(v["genre_sources"].is_string());
    let full: serde_json::Value = serde_json::from_str(&cmd(&mut h, "describe --genres").1).expect("describe --genres is JSON");
    assert_eq!(full["genre_sources"].as_array().unwrap().len(), 5 + 3);
}

/// the real side file of the test pack (comrade genre_v1): shares add up, the full family list opens fully
#[test]
fn real_side_file() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    if !std::path::Path::new(&genre::side_path(&pack, None)).exists() {
        return eprintln!("SKIP: no real side file for the test pack");
    }
    let dir = scratch("real");
    let l = genre::Labels::load(&format!("{}/labels.json", genre::genre_dir_for(&pack, None))).unwrap();
    let all: Vec<String> = l.families.iter().map(|f| format!("{}---*", f.0)).collect();
    let shader = format!("#define FEED hubgenre_real\n// HUB_SLOT a : level 0..1 : x\n// HUB_SLOT b : level 0..1 : y\n// HUB_GENRE a : {}\n// HUB_GENRE b : Rock---*\n", all.join(" | "));
    let mut h = hub(&dir, &pack, &shader, None);
    let r = genre::Reading::load(&genre::side_path(&pack, None)).unwrap();
    for t in [0.0, 30.0, 95.5, 170.0, 1e4] {
        let s: f64 = r.shares(t).iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-9, "{t}: {s}");
    }
    let mut lo = 1.0f32;
    play(&mut h, &pack, 0.0, 60.0, |h, _| {
        assert!((h.slot_out("a").unwrap()[0] - 1.0).abs() < 1e-5);
        lo = lo.min(h.slot_out("b").unwrap()[0]);
    });
    let (_, t) = cmd(&mut h, "genre");
    eprintln!("real reading: {}", t.lines().next().unwrap());
    let (_, w) = cmd(&mut h, "watch b 60");
    eprintln!("watch b: {}", serde_json::from_str::<serde_json::Value>(&w).unwrap()["summary"]);
}
