//! Interop tests against real CPython `multiprocessing.connection` + numpy.
//! Needs `python3` (override with PYWIRE_PYTHON) with numpy importable.

use pywire::{client_tcp, client_tcp_timeout, Connection, Listener, NdArray, Value};
use std::io::{BufRead, BufReader, ErrorKind};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const KEY: &[u8] = b"pilot";

fn python() -> String {
    std::env::var("PYWIRE_PYTHON").unwrap_or_else(|_| "python3".into())
}

fn spawn_peer(args: &[&str]) -> Child {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/py/peer.py");
    Command::new(python())
        .arg("-u")
        .arg(script)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn python3")
}

/// Start a Python server mode, return (child, port, stdout reader).
fn spawn_server(mode: &str) -> (Child, u16, BufReader<std::process::ChildStdout>) {
    let mut child = spawn_peer(&[mode]);
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let port: u16 = line
        .strip_prefix("PORT ")
        .unwrap_or_else(|| panic!("python did not print port: {line:?}"))
        .trim()
        .parse()
        .unwrap();
    (child, port, out)
}

fn finish(mut child: Child, out: Option<BufReader<std::process::ChildStdout>>, want: &str) {
    let mut text = String::new();
    let mut out = out.unwrap_or_else(|| BufReader::new(child.stdout.take().unwrap()));
    std::io::Read::read_to_string(&mut out, &mut text).unwrap();
    let st = child.wait().unwrap();
    assert!(st.success(), "python peer failed ({st}):\n{text}");
    assert!(text.contains(want), "python peer output lacks {want:?}:\n{text}");
}

fn arr<'a>(v: &'a Value, key: &str) -> &'a NdArray {
    v.get(key).and_then(Value::as_array).unwrap_or_else(|| panic!("{key} not an array"))
}

fn check_plan(p: &Value) {
    assert_eq!(p.get("t0"), Some(&Value::Float(1.25)));
    let b0 = p.get("b0").unwrap();
    assert!(matches!(b0, Value::NpScalar(a) if a.descr == "<f8"));
    assert_eq!(b0.as_f64(), Some(3.5));
    let path = p.get("path").unwrap();
    let t = arr(path, "t");
    assert_eq!((t.descr.as_str(), t.shape.as_slice()), ("<f8", &[33usize][..]));
    let tv = t.to_f64_vec().unwrap();
    assert_eq!(tv[0], 0.0);
    assert_eq!(tv[32], 8.0);
    assert_eq!(tv[1], 0.25);
    assert_eq!(arr(path, "pos").shape, vec![33, 3]);
    assert_eq!(arr(path, "pos").to_f64_vec().unwrap()[4], 0.1 * 4.0);
    assert_eq!(arr(path, "look").shape, vec![33, 3]);
    assert_eq!(arr(path, "roll").shape, vec![33]);
    assert_eq!(arr(path, "tau").shape, vec![33]);
    assert_eq!(arr(path, "clock_knots").shape, vec![5, 5]);
    assert_eq!(path.get("rate0").unwrap().as_f64(), Some(1.0));
    assert_eq!(p.get("score").unwrap().as_f64(), Some(0.5));
    assert_eq!(p.get("source").unwrap().as_str(), Some("lean"));
    assert_eq!(p.get("hits"), Some(&Value::Int(3)));
    let landings = p.get("landings").unwrap().as_seq().unwrap();
    assert_eq!(
        landings[1],
        Value::Tuple(vec![Value::Int(2), Value::Int(7), Value::Float(1.25)])
    );
    assert_eq!(p.get("ms").unwrap().get("total").unwrap().as_f64(), Some(12.0));
    assert!(p.get("steady").unwrap().is_none());
    let f32a = arr(p, "f32");
    assert_eq!((f32a.descr.as_str(), f32a.shape.as_slice(), f32a.data.len()), ("<f4", &[4usize][..], 16));
    assert_eq!(p.get("flag"), Some(&Value::Bool(true)));
    let e = arr(p, "empty");
    assert_eq!((e.shape.as_slice(), e.data.len()), (&[0usize, 3][..], 0));
    let f = arr(p, "fortran");
    assert_eq!(f.shape, vec![2, 3]);
    assert_eq!(f.to_f64_vec().unwrap(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "Fortran -> C order");
    assert_eq!(p.get("i").unwrap().as_i64(), Some(7));
    assert!(matches!(p.get("i").unwrap(), Value::NpScalar(a) if a.descr == "<i8"));
    assert_eq!(p.get("big"), Some(&Value::Int(1 << 40)));
    // extras
    assert_eq!(p.get("neg_big"), Some(&Value::Int(-(1 << 62))));
    assert_eq!(arr(p, "f16").to_f64_vec().unwrap(), vec![0.5, -2.0, 65504.0]);
    assert_eq!(arr(p, "i32").to_i64_vec().unwrap(), vec![-1, 2, 3, -4]);
    assert_eq!(arr(p, "u8").descr, "|u1");
    assert_eq!(arr(p, "bools").descr, "|b1");
    let z = arr(p, "zero_d");
    assert!(z.shape.is_empty() && matches!(p.get("zero_d"), Some(Value::Array(_))));
    assert_eq!(p.get("zero_d").unwrap().as_f64(), Some(2.5));
    assert_eq!(p.get("f32s").unwrap().as_f64(), Some(0.25));
    assert_eq!(p.get("npbool").unwrap().as_bool(), Some(true));
    let perm = arr(p, "permuted");
    assert_eq!(perm.shape, vec![4, 2, 3]);
    assert_eq!(&perm.to_f64_vec().unwrap()[..7], &[0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 1.0]);
    assert_eq!(arr(p, "strided").to_f64_vec().unwrap(), vec![0.0, 3.0, 6.0, 9.0]);
    assert_eq!(p.get("dt"), Some(&Value::Dtype("<f4".into())));
    assert_eq!(p.get("unicode").unwrap().as_str(), Some("\u{e9}\u{4e2d}\u{1F600}"));
    assert_eq!(p.get("raw").unwrap().as_bytes(), Some(&[0u8, 1, 255][..]));
    let shared = p.get("shared").unwrap().as_seq().unwrap();
    assert_eq!(shared[0], shared[1]);
    assert_eq!(shared[0].to_f64_vec().unwrap(), vec![0.0, 1.0, 2.0]);
    assert_eq!(p.get("inf").unwrap().as_f64(), Some(f64::INFINITY));
    let int_key = p.as_dict().unwrap().iter().find(|(k, _)| *k == Value::Int(5)).unwrap();
    assert_eq!(int_key.1.as_str(), Some("int key"));
}

fn check_request(r: &Value) {
    assert_eq!(r.get("cmd").unwrap().as_str(), Some("plan"));
    assert_eq!(r.get("seq").unwrap().as_i64(), Some(42));
    assert_eq!(r.get("t_now").unwrap().as_f64(), Some(12.5));
    assert_eq!(r.get("pose").unwrap().to_f64_vec(), Some(vec![1.0, 2.0, 3.0]));
    let q = arr(r, "quat");
    assert_eq!(q.descr, "<f4");
    assert_eq!(q.to_f32_vec(), Some(vec![0.0, 0.0, 0.0, 1.0]));
    assert_eq!(r.get("beats").unwrap().to_f64_vec(), Some(vec![0.0, 0.5, 1.0, 1.5, 2.0]));
    assert_eq!(r.get("song").unwrap().as_str(), Some("Tricot - potage"));
    assert_eq!(r.get("flags"), Some(&Value::Tuple(vec![Value::Bool(true), Value::Bool(false)])));
    assert!(r.get("none").unwrap().is_none());
    assert_eq!(r.get("rate").unwrap().as_f64(), Some(1.125));
    assert!(r.get("missing").is_none());
}

fn build_reply(req: &Value) -> Value {
    let pose_sum: f64 = req.get("pose").unwrap().to_f64_vec().unwrap().iter().sum();
    Value::dict(vec![
        ("ok", Value::Bool(true)),
        ("seq", Value::Int(req.get("seq").unwrap().as_i64().unwrap())),
        ("pose_sum", Value::Float(pose_sum)),
        (
            "path",
            Value::dict(vec![
                ("t", Value::f64_array(&[0.0, 0.25, 0.5, 0.75, 1.0], &[5])),
                ("pos", Value::f64_array(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3])),
            ]),
        ),
        ("f32", Value::f32_array(&[1.5, -2.25], &[2])),
        ("scalar", Value::np_float64(2.5)),
        ("count", Value::np_int64(-3)),
        ("yes", Value::np_bool(true)),
        ("big", Value::Int(-(1 << 40))),
        ("pair", Value::Tuple(vec![Value::Int(1), Value::str("two")])),
        ("empty", Value::f64_array(&[], &[0, 4])),
        ("zero_d", Value::f64_array(&[7.0], &[])),
        ("dt", Value::Dtype("<i8".into())),
        ("bytes", Value::Bytes(b"\x00rust".to_vec())),
        ("list", Value::List(vec![Value::Float(1.0), Value::None, Value::str("x")])),
    ])
}

/// The Rust half of the plan exchange (same for both connection directions).
fn rust_side(mut c: Connection) {
    assert!(c.poll(Duration::from_secs(10)).unwrap());
    let plan = c.recv().unwrap();
    check_plan(&plan);
    assert_eq!(c.recv().unwrap(), Value::str("pong"));
    c.send(&plan).unwrap();
    c.send(&Value::str("pong")).unwrap();
    let req = c.recv().unwrap();
    check_request(&req);
    c.send(&build_reply(&req)).unwrap();
    assert_eq!(c.recv().unwrap(), Value::str("bye"));
}

#[test]
fn rust_client_python_listener() {
    let (child, port, out) = spawn_server("server-plan");
    let c = client_tcp(&format!("127.0.0.1:{port}"), KEY).expect("connect + auth");
    rust_side(c);
    finish(child, Some(out), "OK");
}

#[test]
fn rust_listener_python_client() {
    let l = Listener::bind_tcp("127.0.0.1:0", KEY).unwrap();
    let port = l.local_port().unwrap().to_string();
    let child = spawn_peer(&["client-plan", &port]);
    let c = l.accept().expect("accept + auth");
    rust_side(c);
    finish(child, None, "OK");
}

#[test]
fn wrong_authkey_rust_client() {
    let (child, port, out) = spawn_server("server-badkey");
    let e = client_tcp_timeout(&format!("127.0.0.1:{port}"), b"wrong", Duration::from_secs(10)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::PermissionDenied, "{e}");
    assert!(e.to_string().contains("AuthenticationError"), "{e}");
    finish(child, Some(out), "AUTHFAIL");
}

#[test]
fn wrong_authkey_python_client() {
    let l = Listener::bind_tcp("127.0.0.1:0", KEY).unwrap();
    let port = l.local_port().unwrap().to_string();
    let child = spawn_peer(&["client-badkey", &port]);
    let e = l.accept().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::PermissionDenied, "{e}");
    finish(child, None, "AUTHFAIL");
}

#[test]
fn large_messages() {
    let (child, port, out) = spawn_server("server-large");
    let mut c = client_tcp(&format!("127.0.0.1:{port}"), KEY).unwrap();
    let raw = c.recv_bytes().unwrap();
    assert!(raw.len() > 1_000_000 * 5, "message was {} bytes", raw.len());
    let msg = pywire::pickle::loads(&raw).unwrap();
    assert_eq!(arr(&msg, "big").shape, vec![400_000]);
    assert_eq!(msg.get("blob").unwrap().as_bytes().unwrap().len(), 1_500_000);
    assert_eq!(arr(&msg, "f32").shape, vec![1000, 300]);
    c.send(&msg).unwrap();
    let v: Vec<f64> = (0..300_000).map(|i| i as f64 * 0.5).collect();
    c.send(&Value::f64_array(&v, &[v.len()])).unwrap();
    assert_eq!(c.recv().unwrap(), Value::str("bye"));
    finish(child, Some(out), "OK");
}

#[test]
fn md5_digest_and_legacy_server() {
    let (child, port, out) = spawn_server("server-md5");
    let addr = format!("127.0.0.1:{port}");
    for want in ["md5-ok", "legacy-ok"] {
        let mut c = client_tcp(&addr, KEY).unwrap();
        assert_eq!(c.recv().unwrap(), Value::str(want));
        c.send(&Value::str(want)).unwrap();
    }
    finish(child, Some(out), "OK");
}

#[test]
fn legacy_python_client() {
    let l = Listener::bind_tcp("127.0.0.1:0", KEY).unwrap();
    let port = l.local_port().unwrap().to_string();
    let child = spawn_peer(&["client-legacy", &port]);
    let mut c = l.accept().expect("legacy accept");
    let v = c.recv().unwrap();
    assert_eq!(v.get("legacy").unwrap().as_f64(), Some(1.0));
    c.send(&Value::str("legacy-ok")).unwrap();
    finish(child, None, "OK");
}
