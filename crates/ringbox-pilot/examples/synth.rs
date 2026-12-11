//! smoke run: a synthetic ringbox (star, A/B pair at 1.7, C at 2.55, shipP on its park orbit), hits every 0.5 s.
use ringbox_pilot::model::Ship;
use ringbox_pilot::plan::{plan, Budget, Req};
use ringbox_pilot::snap::{Body, Snap};

fn circ(name: &str, a: f64, ph: f64, m: f64, r: f64) -> Body {
    let v = ((1.0 + m) / a).sqrt();
    let p = ph.to_radians();
    Body { name: name.into(), star: false, x: [a * p.cos(), a * p.sin(), 0.0], v: [-v * p.sin(), v * p.cos(), 0.0], m, r }
}

fn main() {
    let rp: f64 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(3.5);
    let vc = (1.0f64 / rp).sqrt();
    let snap = Snap {
        t: 100.0, su_per_s: 0.6, star_mode: 0, manual: false, team: Default::default(),
        bodies: vec![
            Body { name: "star".into(), star: true, x: [0.0; 3], v: [0.0; 3], m: 1.0, r: 0.22 },
            circ("A", 1.78, 320.0, 2e-4, 0.065), circ("B", 1.62, 140.0, 4e-4, 0.085), circ("C", 2.55, 250.0, 3e-5, 0.075),
        ],
        ship: Some(Ship { x: [rp, 0.0, 0.05], v: [0.0, vc, 0.0], fw: [0.0, 1.0, 0.0], rt: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0],
                          om: [0.0; 3], boost_t: -1e9, boost_until: -1e9, now: 50.0 }),
    };
    let hits: Vec<(f64, f64)> = (1..12).map(|k| (0.5 * k as f64 + 0.013, 0.2)).collect();
    for b in [Budget::DESKTOP, Budget::PHONE] {
        let rep = plan(&Req { id: 7, snap: snap.clone(), hits: hits.clone(), src: "test", seeds: vec![], budget: b, keep: None, combo: None, passes: vec![], watch: vec![] });
        println!("{}", rep.summary);
        println!("  winner {}", rep.label["winner"]["wps"]);
        println!("  work {}", rep.label["work"]);
        println!("  events {}", rep.label["score"]["events"]);
        println!("  label bytes {}", rep.label.to_string().len());
    }
}
