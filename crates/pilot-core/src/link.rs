//! the planner links (driver._Link): pywire (multiprocessing.connection, authkey b"pilot") on a background thread.
//!   TcpLink  (the phone): connect at once, then at most once per RECONNECT_S; a lost link drops what was queued.
//!   UnixLink (the desktop renderer): spawns pilot/planner_main.py on a Unix socket, connects once the socket exists,
//!            counts EOFs; close() terminates the process (2 s grace, then kill).
use crate::{tclock, Log};
use pywire::Value;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

const RECONNECT_S: f64 = 5.0;

pub trait PlannerLink: Send {
    fn send(&mut self, msg: Value);
    fn recv_all(&mut self) -> Vec<Value>;
    /// TCP: links lost so far (requests sent over a lost link are forgotten)
    fn drops(&self) -> u64 {
        0
    }
    /// Unix: link closed (EOF) count
    fn eofs(&self) -> u64 {
        0
    }
    /// the spawned planner's return code once it has exited (Popen.poll() / returncode), None while it runs or
    /// when nothing was spawned
    fn proc_exit(&mut self) -> Option<i64> {
        None
    }
    fn close(&mut self) {}
    /// parity harness only (scripted.rs)
    fn harness_event(&mut self, _ev: &str) {}
}

pub struct TcpLink {
    out: Sender<Value>,
    inq: Receiver<Value>,
    drops: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

impl TcpLink {
    pub fn start(host: String, port: u16, log: Log) -> TcpLink {
        let (out, out_rx) = channel::<Value>();
        let (in_tx, inq) = channel::<Value>();
        let drops = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (d2, s2) = (drops.clone(), stop.clone());
        std::thread::Builder::new().name("pilot-link".into())
            .spawn(move || run(host, port, out_rx, in_tx, d2, s2, log)).expect("link thread");
        TcpLink { out, inq, drops, stop }
    }
}

fn run(host: String, port: u16, out_rx: Receiver<Value>, in_tx: Sender<Value>, drops: Arc<AtomicU64>, stop: Arc<AtomicBool>, log: Log) {
    let addr = format!("{host}:{port}");
    let (mut conn, mut next_try, mut failed): (Option<pywire::conn::Connection>, f64, bool) = (None, 0.0, false);
    while !stop.load(Ordering::Relaxed) {
        if conn.is_none() {
            let now = tclock::mono();
            if now < next_try {
                std::thread::sleep(Duration::from_secs_f64((next_try - now).min(0.1)));
                continue;
            }
            next_try = now + RECONNECT_S;
            match pywire::conn::client_tcp_timeout(&addr, b"pilot", Duration::from_secs(5)) {
                Ok(c) => {
                    log(&format!("pilot: planner {addr} connected"));
                    failed = false;
                    conn = Some(c);
                }
                Err(e) => {
                    if !failed {
                        log(&format!("pilot: planner {addr} unreachable ({e}), retrying every {RECONNECT_S:.0} s"));
                        failed = true;
                    }
                    continue;
                }
            }
        }
        let c = conn.as_mut().unwrap();
        let r: std::io::Result<()> = (|| {
            loop {
                match out_rx.try_recv() {
                    Ok(m) => c.send(&m)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            }
            if c.poll(Duration::from_millis(10))? {
                let v = c.recv()?;
                let _ = in_tx.send(v);
            }
            Ok(())
        })();
        if let Err(e) = r {
            conn = None;
            while out_rx.try_recv().is_ok() {}
            drops.fetch_add(1, Ordering::SeqCst);
            log(&format!("pilot: planner link lost ({e}), reconnecting"));
            failed = true;
        }
    }
}

impl PlannerLink for TcpLink {
    fn send(&mut self, msg: Value) {
        let _ = self.out.send(msg);
    }
    fn recv_all(&mut self) -> Vec<Value> {
        let mut v = vec![];
        while let Ok(m) = self.inq.try_recv() {
            v.push(m);
        }
        v
    }
    fn drops(&self) -> u64 {
        self.drops.load(Ordering::SeqCst)
    }
    fn close(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

// ------------------------------------------------------------------------------------------------ Unix (spawned)
/// the planner command (driver.Pilot._cmd) + Popen(cwd=ROOT, env=os.environ + PYTHONPATH=ROOT)
pub struct SpawnCmd {
    pub argv: Vec<String>,
    pub cwd: String,
    pub env: Vec<(String, String)>,
}

pub struct UnixLink {
    out: Sender<Value>,
    inq: Receiver<Value>,
    eofs: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    proc: Option<std::process::Child>,
    exit: Option<i64>,
}

fn py_returncode(st: std::process::ExitStatus) -> i64 {
    use std::os::unix::process::ExitStatusExt;
    match st.code() {
        Some(c) => c as i64,
        None => -(st.signal().unwrap_or(0) as i64),
    }
}

impl UnixLink {
    pub fn start(address: String, cmd: Option<SpawnCmd>, log: Log) -> UnixLink {
        let mut proc = None;
        if let Some(c) = cmd {
            match std::fs::remove_file(&address) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => log(&format!("pilot: stale socket {address}: {}", crate::live::py_oserr(&e, &address))),
            }
            let mut b = std::process::Command::new(&c.argv[0]);
            b.args(&c.argv[1..]).current_dir(&c.cwd);
            for (k, v) in &c.env {
                b.env(k, v);
            }
            match b.spawn() {
                Ok(ch) => proc = Some(ch),
                Err(e) => log(&format!("pilot error: planner spawn failed: {e}")),
            }
        }
        let (out, out_rx) = channel::<Value>();
        let (in_tx, inq) = channel::<Value>();
        let eofs = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (e2, s2) = (eofs.clone(), stop.clone());
        std::thread::Builder::new().name("pilot-link".into())
            .spawn(move || run_unix(address, out_rx, in_tx, e2, s2)).expect("link thread");
        UnixLink { out, inq, eofs, stop, proc, exit: None }
    }
}

fn run_unix(address: String, out_rx: Receiver<Value>, in_tx: Sender<Value>, eofs: Arc<AtomicU64>, stop: Arc<AtomicBool>) {
    let mut conn: Option<pywire::conn::Connection> = None;
    while !stop.load(Ordering::SeqCst) {
        if conn.is_none() {
            if !std::path::Path::new(&address).exists() {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            match pywire::conn::client_unix(&address, b"pilot") {
                Ok(c) => conn = Some(c),
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
            }
        }
        let c = conn.as_mut().unwrap();
        let mut gone = false;
        let r: std::io::Result<()> = (|| {
            loop {
                match out_rx.try_recv() {
                    Ok(m) => c.send(&m)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        gone = true;
                        return Ok(());
                    }
                }
            }
            if c.poll(Duration::from_millis(10))? {
                let v = c.recv()?;
                let _ = in_tx.send(v);
            }
            Ok(())
        })();
        if gone {
            break;
        }
        if r.is_err() {
            let _ = c.close();
            conn = None;
            eofs.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    if let Some(c) = conn {
        let _ = c.close();
    }
}

impl PlannerLink for UnixLink {
    fn send(&mut self, msg: Value) {
        let _ = self.out.send(msg);
    }
    fn recv_all(&mut self) -> Vec<Value> {
        let mut v = vec![];
        while let Ok(m) = self.inq.try_recv() {
            v.push(m);
        }
        v
    }
    fn eofs(&self) -> u64 {
        self.eofs.load(Ordering::SeqCst)
    }
    fn proc_exit(&mut self) -> Option<i64> {
        if self.exit.is_none() {
            if let Some(p) = self.proc.as_mut() {
                if let Ok(Some(st)) = p.try_wait() {
                    self.exit = Some(py_returncode(st));
                }
            }
        }
        self.exit
    }
    fn close(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(mut p) = self.proc.take() {
            std::thread::spawn(move || {
                unsafe { libc::kill(p.id() as i32, libc::SIGTERM) };
                let t0 = std::time::Instant::now();
                while t0.elapsed() < Duration::from_secs(2) {
                    if let Ok(Some(_)) = p.try_wait() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                let _ = p.kill();
                let _ = p.wait();
            });
        }
    }
}

impl Drop for UnixLink {
    fn drop(&mut self) {
        self.close();
    }
}
