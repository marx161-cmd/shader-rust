//! model-vs-world check: re-plan from a winners-log label's snapshot (no running plan) and compare the plan's ship
//! with the NEXT label's real ship. Usage: replay_label <labels.jsonl> [t_from t_to] (t = label t - first label t)
use ringbox_pilot::model::*;
use ringbox_pilot::plan::{plan, Budget, Req};
use ringbox_pilot::snap::{Body, Snap};
use std::io::BufRead;

fn v3(v: &serde_json::Value) -> V3 { [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()] }

fn snap_of(l: &serde_json::Value) -> Snap {
    let s = &l["ship"];
    let now = 50.0;
    Snap {
        t: l["t"].as_f64().unwrap(), su_per_s: l["su_per_s"].as_f64().unwrap(), manual: false, star_mode: 0, team: Default::default(),
        bodies: l["bodies"].as_array().unwrap().iter().map(|b| Body { name: b[0].as_str().unwrap().into(), star: b[0] == "star",
            x: v3(&b[1]), v: v3(&b[2]), m: b[3].as_f64().unwrap(), r: b[4].as_f64().unwrap() }).collect(),
        ship: Some(Ship { x: v3(&s["x"]), v: v3(&s["v"]), fw: v3(&s["fw"]), rt: v3(&s["rt"]), up: v3(&s["up"]), om: v3(&s["om"]),
            boost_t: now - BOOST_COOL - 1.0 + (s["boost_cool"].as_f64().unwrap() - 0.0).max(0.0),
            boost_until: now + s["boost_left"].as_f64().unwrap(), now }),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = std::fs::File::open(&a[1]).unwrap();
    let ls: Vec<serde_json::Value> = std::io::BufReader::new(f).lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .filter(|l: &serde_json::Value| !l["keep"].as_bool().unwrap_or(false)).collect();
    let t00 = ls[0]["t"].as_f64().unwrap();
    let (t0, t1) = (a.get(2).map(|x| x.parse().unwrap()).unwrap_or(0.0), a.get(3).map(|x| x.parse().unwrap()).unwrap_or(1e9));
    for w in ls.windows(2) {
        let (l, m) = (&w[0], &w[1]);
        let t = l["t"].as_f64().unwrap() - t00;
        if t < t0 || t > t1 { continue; }
        let sn = snap_of(l);
        let hits: Vec<(f64, f64)> = l["hits"].as_array().unwrap().iter().map(|h| (h[0].as_f64().unwrap(), h[1].as_f64().unwrap())).collect();
        let rep = plan(&Req { id: 1, snap: sn.clone(), hits, src: "replay", seeds: vec![], budget: Budget::DESKTOP, keep: None, combo: None, passes: vec![], watch: vec![] });
        let Some(p) = rep.plan else { continue };
        let dt = m["t"].as_f64().unwrap() - l["t"].as_f64().unwrap();
        let i = ((dt / DT).round() as usize).min(p.xs.len() - 1);
        let real = v3(&m["ship"]["x"]);
        let realv = v3(&m["ship"]["v"]);
        let st = sn.bodies.iter().find(|b| b.star).unwrap().x;
        let rr = |x: V3| norm(sub(x, st));
        println!("t {:6.1} dt {:.2} | plan x err {:.4} v err {:.4} | r0 {:.3} plan r {:.3} real r {:.3} | |v| plan {:.3} real {:.3} | {}",
                 t, dt, norm(sub(p.xs[i], real)), norm(sub(p.vs[i], realv)), rr(sn.ship.as_ref().unwrap().x), rr(p.xs[i]), rr(real),
                 norm(p.vs[i]), norm(realv), rep.summary.split(',').take(2).collect::<Vec<_>>().join(","));
        if std::env::var("PROFILE").is_ok() {
            let pr: Vec<String> = (0..p.af.len()).step_by(30).map(|j| format!("{:.2}/{:.2}", rr(p.xs[j]), norm(p.af[j]))).collect();
            println!("    r/|a| per 0.5 s: {}", pr.join(" "));
        }
    }
}
