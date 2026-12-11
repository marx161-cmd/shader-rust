//! parity harness planner: replays recorded planner replies (pickles) with a scripted latency in frames, answers pings
//! the next frame. Harness events on the current link: "exit" (its process reports exit code -9), "eof" (its link
//! closes once), "mute" (it stops answering pings). A respawned link is a fresh instance (answers pings again) that
//! continues the reply sequence. The Python twin: pilot-py/parity/py_harness.py (class Scripted).
use crate::link::PlannerLink;
use pywire::Value;
use std::sync::{Arc, Mutex};

pub struct ScriptShared {
    pub frame: i64,
    pub replies: Vec<Vec<u8>>,
    pub latency: Vec<i64>,
    pub k: usize,
    pub seq: u64,
}

pub struct ScriptedLink {
    pub sh: Arc<Mutex<ScriptShared>>,
    queue: Vec<(i64, u64, Value)>,
    mute: bool,
    exit: Option<i64>,
    eofs: u64,
    log: crate::Log,
}

impl ScriptedLink {
    pub fn new(sh: Arc<Mutex<ScriptShared>>, log: crate::Log) -> ScriptedLink {
        ScriptedLink { sh, queue: vec![], mute: false, exit: None, eofs: 0, log }
    }
}

impl PlannerLink for ScriptedLink {
    fn send(&mut self, msg: Value) {
        let mut g = self.sh.lock().unwrap();
        g.seq += 1;
        let (f, seq) = (g.frame, g.seq);
        match msg.get("kind").and_then(|k| k.as_str()) {
            Some("ping") => {
                if !self.mute {
                    self.queue.push((f + 1, seq, Value::str("pong")));
                }
            }
            Some("replan") => {
                let k = g.k;
                g.k += 1;
                if k < g.replies.len() {
                    let lat = g.latency[k % g.latency.len()];
                    match pywire::pickle::loads(&g.replies[k]) {
                        Ok(v) => self.queue.push((f + lat, seq, v)),
                        Err(e) => (self.log)(&format!("harness: reply {k} unpicklable: {e}")),
                    }
                } else {
                    (self.log)(&format!("harness: no recorded reply for replan {k}"));
                }
            }
            _ => {}
        }
    }
    fn recv_all(&mut self) -> Vec<Value> {
        let f = self.sh.lock().unwrap().frame;
        let mut due: Vec<(i64, u64, Value)> = vec![];
        let mut keep = vec![];
        for e in self.queue.drain(..) {
            if e.0 <= f { due.push(e) } else { keep.push(e) }
        }
        self.queue = keep;
        due.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        due.into_iter().map(|e| e.2).collect()
    }
    fn eofs(&self) -> u64 {
        self.eofs
    }
    fn proc_exit(&mut self) -> Option<i64> {
        self.exit
    }
    fn harness_event(&mut self, ev: &str) {
        match ev {
            "exit" => self.exit = Some(-9),
            "eof" => self.eofs += 1,
            "mute" => self.mute = true,
            _ => {}
        }
    }
}
