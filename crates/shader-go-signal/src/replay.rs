//! --replay <scenarios.json>: the parity driver. Runs scripted cases through the ported logic and prints one JSON
//! line per step, in the same shape parity/py_replay.py prints for the Python original:
//!   go      GoSignal.step() on a stubbed NowPlaying (messages + the start/resume lines)
//!   tick    NowPlaying._tick() state machine (events, song zero, pause freeze, position)
//!   parse   _parse() of playerctl lines (identity keys, units)
//!   measure PhoneClock.measure() / write() over a scripted ssh shell + clock (offset maths, retries, kills)

use crate::nowplaying::{self, Obs, State};
use crate::pyjson::{dumps_default, loads, PyVal};
use crate::{Clock, GoSignal, PhoneClock, Shell, StubNP};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

fn f(v: Option<f64>) -> PyVal {
    v.map(PyVal::Float).unwrap_or(PyVal::Null)
}
fn st(v: &Option<String>) -> PyVal {
    v.clone().map(PyVal::Str).unwrap_or(PyVal::Null)
}
fn d(kv: Vec<(&str, PyVal)>) -> PyVal {
    PyVal::Dict(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn gf(v: &PyVal, k: &str) -> Option<f64> {
    match v.get(k) {
        Some(PyVal::Float(x)) => Some(*x),
        Some(PyVal::Int(i)) => Some(*i as f64),
        _ => None,
    }
}
fn gs(v: &PyVal, k: &str) -> Option<String> {
    v.get(k).and_then(|x| x.as_str()).map(String::from)
}

fn obs_of(v: &PyVal) -> Option<Obs> {
    if !v.is_dict() {
        return None;
    }
    Some(Obs {
        player: gs(v, "player").unwrap_or_default(),
        status: gs(v, "status").unwrap_or_else(|| "Playing".into()),
        key: gs(v, "key"),
        position: gf(v, "position").unwrap_or(0.0),
        duration_s: gf(v, "duration_s"),
        title: gs(v, "title"),
        artist: gs(v, "artist"),
        album: gs(v, "album"),
    })
}

fn obs_val(o: &Option<Obs>) -> PyVal {
    match o {
        None => PyVal::Null,
        Some(o) => d(vec![
            ("player", PyVal::Str(o.player.clone())),
            ("status", PyVal::Str(o.status.clone())),
            ("key", st(&o.key)),
            ("position", PyVal::Float(o.position)),
            ("duration_s", f(o.duration_s)),
            ("title", st(&o.title)),
            ("artist", st(&o.artist)),
            ("album", st(&o.album)),
        ]),
    }
}

fn events_val(ev: &[(String, Option<String>)]) -> PyVal {
    PyVal::List(ev.iter().map(|(k, v)| PyVal::List(vec![PyVal::Str(k.clone()), st(v)])).collect())
}

fn case_go(c: &PyVal, out: &mut Vec<String>) {
    let offset = gf(c, "offset");
    let delay = gf(c, "delay").unwrap_or(0.0);
    let clk = Rc::new(Cell::new(gf(c, "t0").unwrap_or(0.0)));
    let c2 = Rc::clone(&clk);
    let np = StubNP::new();
    let mut sig = GoSignal::new(Box::new(move || delay), Box::new(move || c2.get()));
    for t in c.get("ticks").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default() {
        clk.set(clk.get() + gf(&t, "dt").unwrap_or(0.0));
        match t.get("track") {
            Some(PyVal::Str(s)) if s == "gone" => *np.track.borrow_mut() = None,
            Some(tv @ PyVal::Dict(_)) => *np.track.borrow_mut() = obs_of(tv),
            _ => {}
        }
        if let Some(p) = gf(&t, "pos") {
            np.pos.set(p);
        }
        if let Some(PyVal::List(evs)) = t.get("events") {
            for e in evs {
                if let PyVal::List(kv) = e {
                    np.events.borrow_mut().push((kv[0].as_str().unwrap_or("").to_string(), kv[1].as_str().map(String::from)));
                }
            }
        }
        if let Some(PyVal::Bool(a)) = t.get("anch") {
            np.anch.set(*a);
        }
        let m = sig.step(&np, offset);
        let log: Vec<PyVal> = sig.log.drain(..).map(PyVal::Str).collect();
        out.push(dumps_default(&d(vec![("msg", st(&m)), ("log", PyVal::List(log))])));
    }
}

fn case_tick(c: &PyVal, out: &mut Vec<String>) {
    let mut s = State::default();
    for t in c.get("ticks").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default() {
        let now = gf(&t, "now").unwrap_or(0.0);
        let obs = t.get("obs").and_then(obs_of);
        s.tick(obs, now);
        let ev = std::mem::take(&mut s.events);
        let pos_at = if s.state.is_some() { Some(s.position_at(now)) } else { None };
        out.push(dumps_default(&d(vec![
            ("events", events_val(&ev)),
            ("zero", f(s.zero)),
            ("paused_at", f(s.paused_at)),
            ("paused_pos", f(s.paused_pos)),
            ("at", PyVal::Float(s.at)),
            ("state", obs_val(&s.state)),
            ("pos_at", f(pos_at)),
            ("anchored", PyVal::Bool(s.zero.is_some())),
        ])));
    }
}

fn case_parse(c: &PyVal, out: &mut Vec<String>) {
    for l in c.get("lines").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default() {
        let line = l.as_str().unwrap_or("").to_string();
        let fields: Vec<&str> = line.split('\t').collect();
        let o = nowplaying::parse(&fields);
        out.push(dumps_default(&d(vec![("obs", obs_val(&o)), ("coarse", o.as_ref().map(|o| PyVal::Bool(nowplaying::is_coarse(o.position))).unwrap_or(PyVal::Null))])));
    }
}

struct FakeShell {
    has_proc: bool,
    alive: bool,
    open_fails: bool,
    send_fail_at: Option<i64>,
    sends: Rc<RefCell<Vec<String>>>,
    n_send: i64,
    lines: VecDeque<String>,
    killed: Rc<Cell<bool>>,
}

impl Shell for FakeShell {
    fn alive(&mut self) -> bool {
        self.has_proc && self.alive
    }
    fn open(&mut self) -> std::io::Result<()> {
        if self.open_fails {
            return Err(std::io::Error::other("open fails"));
        }
        self.has_proc = true;
        self.alive = true;
        Ok(())
    }
    fn send(&mut self, s: &str) -> std::io::Result<()> {
        self.n_send += 1;
        if Some(self.n_send) == self.send_fail_at {
            return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        }
        self.sends.borrow_mut().push(s.to_string());
        Ok(())
    }
    fn readline(&mut self) -> std::io::Result<String> {
        Ok(self.lines.pop_front().unwrap_or_default())
    }
    fn kill(&mut self) {
        if self.has_proc {
            self.killed.set(true);
        }
        self.has_proc = false;
    }
}

fn case_measure(c: &PyVal, out: &mut Vec<String>) {
    let times: Rc<RefCell<VecDeque<f64>>> = Rc::new(RefCell::new(
        c.get("times").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default().iter().map(|v| v.to_float().unwrap_or(0.0)).collect(),
    ));
    let lines: VecDeque<String> =
        c.get("lines").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default().iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
    let printed: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(vec![]));
    let sends = Rc::new(RefCell::new(vec![]));
    let killed = Rc::new(Cell::new(false));
    let alive = matches!(c.get("alive"), Some(PyVal::Bool(true)));
    let shell = FakeShell {
        has_proc: alive || matches!(c.get("dead_proc"), Some(PyVal::Bool(true))),
        alive,
        open_fails: matches!(c.get("open_fails"), Some(PyVal::Bool(true))),
        send_fail_at: c.get("send_fail_at").and_then(|v| v.to_int().ok()),
        sends: Rc::clone(&sends),
        n_send: 0,
        lines,
        killed: Rc::clone(&killed),
    };
    let t2 = Rc::clone(&times);
    let p2 = Rc::clone(&printed);
    let mut clock = PhoneClock {
        shell,
        offset: gf(c, "offset0"),
        measured: 0.0,
        now: Box::new(move || t2.borrow_mut().pop_front().unwrap_or(0.0)),
        out: Box::new(move |s| p2.borrow_mut().push(s)),
    };
    let r = clock.measure();
    out.push(dumps_default(&d(vec![
        ("offset", f(r)),
        ("measured", PyVal::Float(clock.measured)),
        ("printed", PyVal::List(printed.borrow().iter().cloned().map(PyVal::Str).collect())),
        ("killed", PyVal::Bool(killed.get())),
        ("proc_none", PyVal::Bool(!clock.shell.has_proc)),
    ])));
    if let Some(w) = gs(c, "write_line") {
        killed.set(false);
        let ok = clock.write(&w);
        out.push(dumps_default(&d(vec![
            ("write", PyVal::Bool(ok)),
            ("sent", PyVal::List(sends.borrow().iter().cloned().map(PyVal::Str).collect())),
            ("killed", PyVal::Bool(killed.get())),
        ])));
    }
}

pub fn run(path: &str) -> i32 {
    let text = std::fs::read_to_string(path).expect("scenario file");
    let v = loads(&text).expect("scenario json");
    let mut out = Vec::new();
    for (i, c) in v.get("cases").and_then(|x| x.as_list().ok()).cloned().unwrap_or_default().iter().enumerate() {
        out.push(format!("# case {i} {}", gs(c, "kind").unwrap_or_default()));
        match gs(c, "kind").as_deref() {
            Some("go") => case_go(c, &mut out),
            Some("tick") => case_tick(c, &mut out),
            Some("parse") => case_parse(c, &mut out),
            Some("measure") => case_measure(c, &mut out),
            k => out.push(format!("unknown kind {k:?}")),
        }
    }
    for l in out {
        println!("{l}");
    }
    0
}
