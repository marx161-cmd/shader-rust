//! Headless checks against a REAL pack (comrade: ~/.local/share/shader-backdrop/features_v2; set HUB_TEST_PACK to
//! use another). Skipped (passes with a note) when the pack is not there.
use music_hub::feed;
use music_hub::hub::{Hub, HubConfig, LiveInput, SongIn, NONE_S};
use music_hub::slots;

const SHADER: &str = "#version 300 es\n#define FEED hubtest_ci\n\
// HUB_SLOT pulse : trigger lead 1.0 : a ring closes and flashes\n\
// HUB_SLOT accent : trigger lead 0.5 gap 0.15 : second lane\n\
// HUB_SLOT glow : level 0..1 smooth 0.1 : bar\n\
// HUB_SLOT hue : level 0..1 : coloured bar\n\
// HUB_SLOT wide : level -2..3 rest 0.5 : a slot with an odd range\n\
// HUB_ROUTE kick.hit pulse 1\n// HUB_ROUTE snare.hit accent 1\n// HUB_ROUTE mix.energy glow 1\n// HUB_ROUTE vocals.level hue auto\n";

fn pack_path() -> Option<String> {
    let p = std::env::var("HUB_TEST_PACK").unwrap_or_else(|_| format!("{}/.local/share/shader-backdrop/features_v2/Hozier - Work Song.68eae86c.npz", std::env::var("HOME").unwrap_or_default()));
    std::path::Path::new(&p).exists().then_some(p)
}

fn scratch(name: &str) -> String {
    let d = format!("{}/music-hub-test-{}-{name}", std::env::temp_dir().display(), std::process::id());
    let _ = std::fs::create_dir_all(&d);
    d
}

fn hub(dir: &str, pack: &str) -> Hub {
    let cfg = HubConfig { shaders_dir: format!("{dir}/shaders"), feeds_dir: format!("{dir}/feeds"), state_dir: format!("{dir}/hub"), app_delay_s: feed::APP_DELAY_S, genre_dir: None };
    let mut h = Hub::new(cfg);
    h.set_shader(Some(slots::parse("ci.glsl", SHADER)));
    h.load_song_now(pack).unwrap();
    h
}

fn cmd(h: &mut Hub, c: &str) -> (bool, String) {
    let r = h.command(&c.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    (r.ok, r.text)
}

fn src_index(h: &Hub, name: &str) -> usize {
    h.defs().iter().position(|d| d.name == name).unwrap()
}

/// play song time [from, from + secs) at 60 frames/s; f(hub, frame) after every tick
fn play(h: &mut Hub, pack: &str, from: f64, secs: f64, mut f: impl FnMut(&Hub, usize)) {
    let live = LiveInput::default();
    for k in 0..(secs * 60.0) as usize {
        let s = SongIn { path: pack.into(), t_now: from + k as f64 / 60.0, rate: 1.0, anchored: true };
        h.tick(1000.0 + k as f64 / 60.0, Some(&s), &live);
        f(h, k);
    }
}

#[test]
fn trigger_timing_against_the_pack() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("timing");
    let mut h = hub(&dir, &pack);
    let kicks: Vec<f64> = h.pack().unwrap().events(src_index(&h, "kick.hit")).iter().map(|x| x.0).collect();
    let (from, secs, lead, frame) = (40.0, 60.0, 1.0, 1.0 / 60.0);
    let mut prev = [0f32; 4];
    let mut fired: Vec<f64> = Vec::new();
    let mut first_seen: std::collections::HashMap<u64, f64> = Default::default();
    let mut bad = Vec::new();
    play(&mut h, &pack, from, secs, |h, k| {
        let o = h.slot_out("pulse").unwrap();
        let t = h.t;
        let next = kicks.iter().copied().find(|x| *x > t);
        match next {
            Some(te) if te - t <= lead + 1e-9 => {
                if ((o[0] as f64) - (te - t)).abs() > 2e-3 {
                    bad.push(format!("frame {k}: next_in {} want {}", o[0], te - t));
                }
                first_seen.entry((te * 1e6) as u64).or_insert(te - t);
            }
            _ => {
                if (o[0] as f64) < NONE_S {
                    bad.push(format!("frame {k}: announced {} but no kick within the lead", o[0]));
                }
            }
        }
        if k > 0 && o[2] < prev[2] {
            // a firing: since resets; the kick it belongs to = the latest one <= t
            let te = kicks.iter().copied().filter(|x| *x <= t).last().unwrap();
            let late = t - te;
            if !(0.0..frame + 1e-9).contains(&late) || ((o[2] as f64) - late).abs() > 2e-3 {
                bad.push(format!("frame {k}: fired {late:.4} s after the pack's kick (since {})", o[2]));
            }
            fired.push(te);
        }
        prev = o;
    });
    // every kick inside the played stretch fired exactly once (minus merges inside 30 ms)
    let t_end = from + feed::APP_DELAY_S + secs - frame;
    let want: Vec<f64> = kicks.iter().copied().filter(|x| *x > from + feed::APP_DELAY_S + frame && *x <= t_end).collect();
    let merged = want.windows(2).filter(|w| w[1] - w[0] <= 0.03).count();
    let got = fired.iter().filter(|x| **x > from + feed::APP_DELAY_S + frame).count();
    assert_eq!(got + merged, want.len(), "fired {got} of {} kicks ({merged} merged)", want.len());
    // announcements: the first sight of each kick (not already inside the lead at the start) is lead-time early
    // (only the NEXT firing is shown: a kick less than a lead after the one before it shows up when that one fires)
    let early: Vec<f64> = first_seen
        .iter()
        .filter(|(t, _)| {
            let te = **t as f64 / 1e6;
            let before = kicks.iter().copied().filter(|x| *x < te - 1e-6).last().unwrap_or(f64::NEG_INFINITY);
            te > from + 2.0 * lead && te - before > lead
        })
        .map(|(_, d)| *d)
        .collect();
    assert!(!early.is_empty());
    for d in &early {
        assert!(*d <= lead + 1e-9 && *d > lead - frame - 1e-9, "announced {d:.4} s ahead, lead {lead}");
    }
    assert!(bad.is_empty(), "{} problems, first: {:?}", bad.len(), &bad[..bad.len().min(5)]);
    eprintln!("timing: {} kicks fired, {} announcements all {:.3}..{:.3} s ahead", got, early.len(), early.iter().cloned().fold(9.0, f64::min), early.iter().cloned().fold(0.0, f64::max));
}

#[test]
fn levels_stay_in_range_whole_song() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("range");
    let mut h = hub(&dir, &pack);
    for c in ["route add bass.level wide 2", "route add vocals.pitch wide 2 curve 0.3", "route add kick.hit wide 2 decay 1", "route add beat.tempo wide 2 invert", "route add mix.level_fast.salience wide auto"] {
        assert!(cmd(&mut h, c).0, "{c}");
    }
    let dur = h.pack().unwrap().duration;
    let mut seen = (f32::INFINITY, f32::NEG_INFINITY);
    play(&mut h, &pack, -2.0, dur + 4.0, |h, k| {
        for s in ["glow", "hue", "wide"] {
            let v = h.slot_out(s).unwrap()[0];
            let (lo, hi) = if s == "wide" { (-2.0, 3.0) } else { (0.0, 1.0) };
            assert!(v.is_finite() && v >= lo && v <= hi, "{s} = {v} at frame {k}");
            if s == "wide" {
                seen = (seen.0.min(v), seen.1.max(v));
            }
        }
        for s in ["pulse", "accent"] {
            let o = h.slot_out(s).unwrap();
            assert!(o.iter().all(|x| x.is_finite()) && o[0] >= 0.0 && o[0] as f64 <= NONE_S && (0.0..=1.0).contains(&o[1]) && (0.0..=1.0).contains(&o[3]));
        }
    });
    assert!(seen.1 > seen.0, "wide never moved");
    eprintln!("range: wide moved {:.3}..{:.3} over the whole song", seen.0, seen.1);
}

#[test]
fn auto_follows_a_stem_entering_and_leaving() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("auto");
    let mut h = hub(&dir, &pack);
    let ps = h.pack().unwrap().clone();
    let vi = src_index(&h, "vocals.level");
    // find an entry: 2 s quiet (< 0.05) then 2 s present (> 0.3); and an exit the other way round
    let level = |t: f64| ps.norm(vi, t).unwrap_or(0.0);
    let mean = |a: f64, b: f64| (0..20).map(|k| level(a + (b - a) * k as f64 / 20.0)).sum::<f64>() / 20.0;
    let mut entry = None;
    let mut exit = None;
    let mut t = 3.0;
    while t < ps.duration - 3.0 {
        if entry.is_none() && mean(t - 2.0, t) < 0.05 && mean(t + 0.5, t + 2.5) > 0.3 {
            entry = Some(t);
        }
        if exit.is_none() && mean(t - 2.5, t - 0.5) > 0.3 && mean(t, t + 2.0) < 0.05 {
            exit = Some(t);
        }
        t += 0.25;
    }
    let (Some(en), Some(ex)) = (entry, exit) else { panic!("no vocal entry / exit found in this pack") };
    for (what, at, before_low) in [("entry", en, true), ("exit", ex, false)] {
        let mut before = Vec::new();
        let mut after = Vec::new();
        play(&mut h, &pack, at - 4.0, 8.0, |h, _| {
            let v = h.slot_out("hue").unwrap()[0] as f64;
            if h.t > at - 2.0 && h.t < at - 0.2 {
                before.push(v);
            }
            if h.t > at + 0.7 && h.t < at + 2.5 {
                after.push(v);
            }
        });
        let (b, a) = (before.iter().sum::<f64>() / before.len() as f64, after.iter().sum::<f64>() / after.len() as f64);
        eprintln!("auto: vocals {what} at {at:.2} s: hue mean {b:.3} before, {a:.3} after");
        if before_low {
            assert!(b < 0.05 && a > 0.15, "entry: {b} -> {a}");
        } else {
            assert!(b > 0.15 && a < 0.05, "exit: {b} -> {a}");
        }
    }
}

#[test]
fn undo_and_reset_restore_exactly() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("undo");
    let mut h = hub(&dir, &pack);
    let shipped = h.routes().to_vec();
    assert_eq!(shipped.len(), 4);
    play(&mut h, &pack, 60.0, 1.0, |_, _| {});
    let steps = ["route add tom.hit pulse 0.6", "route set r1 amount 0.5 when vocals.share above 0.2", "route rm r4", "route add bass.level hue 1 threshold 0.3 curve 2"];
    let mut snaps = vec![h.routes().to_vec()];
    for c in steps {
        let (okk, t) = cmd(&mut h, c);
        assert!(okk, "{c}: {t}");
        snaps.push(h.routes().to_vec());
    }
    // the file on disk matches memory
    let disk: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/hub/hubtest_ci.json")).unwrap()).unwrap();
    assert_eq!(disk["patch"]["routes"].as_array().unwrap().len(), h.routes().len());
    for k in (0..steps.len()).rev() {
        assert!(cmd(&mut h, "undo").0);
        assert_eq!(h.routes(), &snaps[k][..], "undo to step {k}");
    }
    assert!(!cmd(&mut h, "undo").0, "nothing left to undo");
    assert_eq!(h.routes(), &shipped[..]);
    cmd(&mut h, "route add tom.hit pulse 0.6");
    cmd(&mut h, "route rm r1");
    assert!(cmd(&mut h, "reset").0);
    let ids: Vec<(String, String, String)> = h.routes().iter().map(|r| (r.from.clone(), r.to.clone(), r.amount_word())).collect();
    let want: Vec<(String, String, String)> = shipped.iter().map(|r| (r.from.clone(), r.to.clone(), r.amount_word())).collect();
    assert_eq!(ids, want);
    // a fresh hub with the same patch shows the same values after the same stretch
    let mut fresh = hub(&scratch("undo2"), &pack);
    let mut a = Vec::new();
    let mut b = Vec::new();
    play(&mut h, &pack, 100.0, 5.0, |h, _| a.push(["glow", "hue"].map(|s| h.slot_out(s).unwrap()[0])));
    play(&mut fresh, &pack, 100.0, 5.0, |h, _| b.push(["glow", "hue"].map(|s| h.slot_out(s).unwrap()[0])));
    assert_eq!(a[a.len() - 60..], b[b.len() - 60..]);
    // a reloaded hub (as after a process restart) has the same patch and the undo steps
    let reloaded = hub(&dir, &pack);
    assert_eq!(reloaded.routes(), h.routes());
}

#[test]
fn bad_input_teaches_and_changes_nothing() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("errors");
    let mut h = hub(&dir, &pack);
    play(&mut h, &pack, 60.0, 0.5, |_, _| {});
    let before = h.routes().to_vec();
    let cases: [(&str, &[&str]); 14] = [
        ("route add kick.next pulse", &["kick.hit", "next and last"]),
        ("route add kik.hit pulse", &["Did you mean kick.hit"]),
        ("route add kick pulse", &["is a subject", "kick.hit, kick.rate, kick.regularity"]),
        ("route add vocals.level pulse", &["trigger slot", "threshold", "event source such as"]),
        ("route add kick.hit pulsee", &["Did you mean pulse", "Its slots: pulse (trigger)"]),
        ("route add pulse kick.hit", &["order is"]),
        ("route add kick.hit glow 1 when kick.hit above 0.2", &["event"]),
        ("route add kick.hit pulse 1 frobnicate", &["not a route option", "threshold"]),
        ("route add kick.hit pulse 1 when vocals.share sideways 0.2", &["above' or 'below"]),
        ("rout add kick.hit pulse", &["not a verb", "Did you mean"]),
        ("route set r99 amount 1", &["There is no route 'r99'", "r1 (kick.hit -> pulse)"]),
        ("watch nope", &["not a slot", "pulse (trigger)"]),
        ("route add", &["route add <from source> <to slot>"]),
        ("watch pulse banana", &["seconds as a number"]),
    ];
    for (c, want) in cases {
        let (okk, text) = cmd(&mut h, c);
        assert!(!okk, "'{c}' should be refused, got: {text}");
        for w in want {
            assert!(text.contains(w), "'{c}': missing '{w}' in: {text}");
        }
        assert_eq!(h.routes(), &before[..], "'{c}' changed the patch");
    }
    // clamped, not refused, and said so
    // a negative amount is accepted (a source may speak against a level slot)
    let (okn, textn) = cmd(&mut h, "route add vocals.level hue -0.5");
    assert!(okn, "{textn}");
    let (okk, text) = cmd(&mut h, "route add tom.hit pulse 7");
    assert!(okk && text.contains("clamped to 2"), "{text}");
    // per-slot cap
    for _ in 0..30 {                                  // (the cap per slot is 24 since 2026-11-25)
        cmd(&mut h, "route add snare.hit pulse 0.1");
    }
    let (okk, text) = cmd(&mut h, "route add hat.hit pulse 0.1");
    assert!(!okk && text.contains("limit per slot"), "{text}");
}

#[test]
fn level_threshold_into_trigger_and_when_gate() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("cross");
    let mut h = hub(&dir, &pack);
    cmd(&mut h, "route rm r1");
    assert!(cmd(&mut h, "route add mix.energy pulse 1 threshold 0.5").0);
    let ps = h.pack().unwrap().clone();
    let ei = src_index(&h, "mix.energy");
    // reference crossings on the 60/s grid with the same hysteresis (0.05)
    let (from, secs) = (20.0, 120.0);
    let t0 = from + feed::APP_DELAY_S;
    let mut armed = ps.norm(ei, t0).unwrap_or(0.0) < 0.5;
    let mut want = Vec::new();
    let mut g = (t0 * 60.0).floor() as i64 + 1;
    while (g as f64) / 60.0 <= t0 + secs - 1.0 / 60.0 {
        let x = ps.norm(ei, g as f64 / 60.0).unwrap_or(0.0);
        if armed && x >= 0.5 {
            armed = false;
            want.push(g as f64 / 60.0);
        } else if !armed && x < 0.45 {
            armed = true;
        }
        g += 1;
    }
    let mut got = Vec::new();
    let mut prev = [0f32; 4];
    play(&mut h, &pack, from, secs, |h, k| {
        let o = h.slot_out("pulse").unwrap();
        if k > 0 && o[2] < prev[2] {
            got.push(h.t - o[2] as f64);
        }
        prev = o;
    });
    eprintln!("threshold: {} crossings expected, {} fired", want.len(), got.len());
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 2e-3, "{a} vs {b}");
    }
    // when-gate: kick into accent only while vocals.share > 0.3
    cmd(&mut h, "route rm r2");
    assert!(cmd(&mut h, "route add kick.hit accent 1 when vocals.share above 0.3").0);
    let si = src_index(&h, "vocals.share");
    let mut n = 0;
    let mut prev = [0f32; 4];
    play(&mut h, &pack, 30.0, 120.0, |h, k| {
        let o = h.slot_out("accent").unwrap();
        if k > 0 && o[2] < prev[2] {
            let te = h.t - o[2] as f64;
            assert!(ps.value(si, te).unwrap_or(0.0) > 0.3, "fired at {te} while vocals.share <= 0.3");
            n += 1;
        }
        prev = o;
    });
    assert!(n > 0, "the gated route never fired");
}

#[test]
fn feed_file_is_what_shadereditor_reads() {
    let Some(pack) = pack_path() else { return eprintln!("SKIP: no pack") };
    let dir = scratch("feed");
    let mut h = hub(&dir, &pack);
    play(&mut h, &pack, 50.0, 2.0, |_, _| {});
    let (seq, tp, tc, recs) = feed::read(&format!("{dir}/feeds/hubtest_ci.bin")).unwrap();
    assert_eq!(seq % 2, 0);
    assert!(tc > tp && (tc - (1000.0 + 119.0 / 60.0)).abs() < 1e-9);
    let names: Vec<&str> = recs.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(names, ["hub_pulse", "hub_accent", "hub_glow", "hub_hue", "hub_wide", "hub_info", "hub_genre"]);
    assert_eq!(recs.iter().map(|r| r.1).collect::<Vec<_>>(), [4, 4, 1, 1, 1, 4, 4]);
    // hub_genre: x = 1 when this pack has a genre side file next to it (comrade: genre_v1), else 0
    let gnr = music_hub::genre::side_path(&pack, None);
    assert_eq!(recs[6].3[0], if std::path::Path::new(&gnr).exists() { 1.0 } else { 0.0 });
    assert_eq!(std::fs::metadata(format!("{dir}/feeds/hubtest_ci.bin")).unwrap().len() as usize, feed::SIZE);
    assert_eq!(recs[5].3[0], 2.0);
    // a feed file of another writer is never touched
    let other = format!("{dir}/feeds/other.bin");
    let mut b = vec![0u8; 64];
    b[0..4].copy_from_slice(b"RBF1");
    std::fs::write(&other, &b).unwrap();
    assert!(feed::FeedWriter::open(&other).is_err());
}
