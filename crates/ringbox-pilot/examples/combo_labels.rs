//! 2026-11-21 COMBO planner check on real snapshots: re-plan every (non-KEEP) label of a winners log from its snapshot +
//! hits (no running plan, no memory) and count how often the planner finds / adopts a sun -> moon combo.
//! CL_DEBUG=1 prints each combo and each winner aiming at one.
//! Usage: combo_labels <labels.jsonl> [phone]   (prints one line per plan with a combo, then the totals)
use ringbox_pilot::model::*;
use ringbox_pilot::plan::{plan, Budget, Req};
use ringbox_pilot::snap::{Body, Snap};
use std::io::BufRead;

fn v3(v: &serde_json::Value) -> V3 { [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()] }

/// the label's team state (TWO JOBS labels carry it; older labels: none)
fn team_of(t: &serde_json::Value) -> ringbox_pilot::Team {
    if !t.is_object() { return Default::default(); }
    ringbox_pilot::Team {
        racing: t["racing"].as_bool().unwrap_or(false), target: t["target"].as_str().map(|s| s.to_string()),
        mode: t["mode"].as_str().unwrap_or("").into(), feed: t["feed"].as_bool().unwrap_or(false),
        farm: t["farm"].as_bool().unwrap_or(false), herd: t["herd"].as_bool().unwrap_or(false),
        ships: t["ships"].as_array().map(|a| a.iter().map(|s| ringbox_pilot::TeamShip { name: s[0].as_str().unwrap_or("").into(),
            x: v3(&s[1]), v: v3(&s[2]), laser: s[3].as_bool().unwrap_or(false), beam: if s[4].is_array() { Some(v3(&s[4])) } else { None } }).collect()).unwrap_or_default(),
        nukes: t["nukes"].as_array().map(|a| a.iter().map(|n| ringbox_pilot::Nuke { x: v3(&n[0]), v: v3(&n[1]),
            target: n[2].as_str().unwrap_or("").into(), age: n[3].as_f64().unwrap_or(0.0) }).collect()).unwrap_or_default(),
    }
}

fn snap_of(l: &serde_json::Value) -> Snap {
    let s = &l["ship"];
    let now = 50.0;
    Snap {
        t: l["t"].as_f64().unwrap(), su_per_s: l["su_per_s"].as_f64().unwrap(), manual: false, star_mode: 0, team: team_of(&l["team"]),
        bodies: l["bodies"].as_array().unwrap().iter().map(|b| Body { name: b[0].as_str().unwrap().into(), star: b[0] == "star",
            x: v3(&b[1]), v: v3(&b[2]), m: b[3].as_f64().unwrap(), r: b[4].as_f64().unwrap() }).collect(),
        ship: Some(Ship { x: v3(&s["x"]), v: v3(&s["v"]), fw: v3(&s["fw"]), rt: v3(&s["rt"]), up: v3(&s["up"]), om: v3(&s["om"]),
            boost_t: now - BOOST_COOL - 1.0 + s["boost_cool"].as_f64().unwrap().max(0.0),
            boost_until: now + s["boost_left"].as_f64().unwrap(), now }),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let budget = if a.get(2).map(|s| s == "phone").unwrap_or(false) { Budget::PHONE } else { Budget::DESKTOP };
    let f = std::fs::File::open(&a[1]).unwrap();
    let (mut n, mut tot) = (0usize, [0usize; 5]);
    let (mut adopted, mut old_star, mut new_star) = (0usize, 0usize, 0usize);
    let mut dvs = vec![];
    let mut wp_combo = 0usize;
    let mut beats: Vec<u32> = vec![];
    for line in std::io::BufReader::new(f).lines() {
        let l: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        if l["keep"].as_bool().unwrap_or(false) || l["ship"].is_null() { continue; }
        let hits: Vec<(f64, f64)> = l["hits"].as_array().unwrap().iter().map(|h| (h[0].as_f64().unwrap(), h[1].as_f64().unwrap())).collect();
        let rep = plan(&Req { id: n as u64 + 1, snap: snap_of(&l), hits, src: "replay", seeds: vec![], budget, keep: None, combo: None, passes: vec![], watch: vec![] });
        n += 1;
        let star_landed = |s: &serde_json::Value| {
            let ev = s["events"].as_array().cloned().unwrap_or_default();
            s["landed_pairs"].as_array().map(|p| p.iter().any(|x| { let e = &ev[x[1].as_u64().unwrap() as usize]; e[1] == "close" && e[3] == "star" })).unwrap_or(false)
        };
        if star_landed(&l["score"]) { old_star += 1; }
        if star_landed(&rep.label["score"]) { new_star += 1; }
        if let Some(c) = rep.label["work"]["combo"].as_array() {
            for i in 0..5 { tot[i] += c[i].as_u64().unwrap_or(0) as usize; }
        }
        if let Some(w) = rep.label["winner"]["wps"].as_array() {
            let ks: Vec<(String, String)> = w.iter().map(|x| (x[1].as_str().unwrap_or("").to_string(), x[2].as_str().unwrap_or("").to_string())).collect();
            if let Some(i) = ks.iter().position(|k| k.0 == "close" && k.1 == "star") {
                if ks[i + 1..].iter().take_while(|k| !(k.0 == "close" && k.1 == "star")).any(|k| k.0 == "close") {
                    wp_combo += 1;
                    if std::env::var("CL_DEBUG").is_ok() {
                        let ev: Vec<String> = rep.label["score"]["events"].as_array().unwrap().iter().filter(|e| e[1] == "close")
                            .map(|e| format!("{}@{:.3}(d {:.3})", e[3].as_str().unwrap(), e[0].as_f64().unwrap(), e[5].as_f64().unwrap())).collect();
                        let wl: Vec<String> = w.iter().map(|x| format!("{}:{}@{:.3}", x[1].as_str().unwrap(), x[2].as_str().unwrap(), x[0].as_f64().unwrap())).collect();
                        let hs: Vec<String> = l["hits"].as_array().unwrap().iter().map(|h| format!("{:.3}", h[0].as_f64().unwrap())).collect();
                        println!("AIM wps [{}] | flown close events [{}] | hits [{}] | combo {}", wl.join(" "), ev.join(" "), hs.join(" "), rep.label["score"]["combo"]);
                    }
                }
            }
        }
        if !rep.combos.is_empty() {
            adopted += 1;
            for c in &rep.combos {
                dvs.push(c.dv);
                beats.push(c.beats);
                if std::env::var("CL_DEBUG").is_ok() {
                    println!("t {:8.2} combo: star {:+.2} s -> moon {:+.2} s, link dv {:.3}, q {:.2}, on beat {}, bonus {:.3} | {}", l["t"].as_f64().unwrap(),
                             c.t_star - l["t"].as_f64().unwrap(), c.t_moon - l["t"].as_f64().unwrap(), c.dv, c.q, c.beats, c.bonus, rep.summary);
                }
            }
        }
    }
    println!("plans {n} | label winners with a landed star pass: old {old_star}, re-planned {new_star} | re-planned winners with a combo {adopted} (waypoints aiming at one {wp_combo}) \
              | beam star nodes {} moon tries after one {} passed the mask {} | exact candidates flying a star pass {} (on a hit: old builds only) completing a combo {} | combo halves on a hit (0/1/2) {:?} | link dv {:?}",
             tot[0], tot[1], tot[2], tot[3], tot[4], [0, 1, 2].map(|k| beats.iter().filter(|b| **b == k).count()), dvs.iter().map(|d| (d * 1e3).round() / 1e3).collect::<Vec<_>>());
}
