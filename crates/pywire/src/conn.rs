//! `multiprocessing.connection` wire protocol over TCP or Unix sockets.
//!
//! Framing (CPython `Connection._send_bytes` / `_recv_bytes`): a 4-byte
//! big-endian signed length, then the payload; payloads > 0x7fffffff bytes use
//! a -1 marker followed by an 8-byte big-endian unsigned length.
//!
//! Authentication (CPython 3.12+ `deliver_challenge` / `answer_challenge`):
//! `#CHALLENGE#{sha256}<40 random bytes>` -> `{sha256}<HMAC>` -> `#WELCOME#`
//! or `#FAILURE#`. The legacy (<= 3.11) form -- a 20-byte unprefixed challenge
//! answered with a raw 16-byte HMAC-MD5 -- is accepted in both directions.
//! Client = answer then deliver; Listener::accept = deliver then answer.

use crate::hash::{ct_eq, hmac_md5, hmac_sha256};
use crate::{pickle, Value};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::{Duration, Instant};

const CHALLENGE: &[u8] = b"#CHALLENGE#";
const WELCOME: &[u8] = b"#WELCOME#";
const FAILURE: &[u8] = b"#FAILURE#";
const MESSAGE_LENGTH: usize = 40;
const MD5ONLY_MESSAGE_LENGTH: usize = 20;
const MD5_DIGEST_LEN: usize = 16;
const MAX_DIGEST_NAME: usize = 8; // len("sha3_256")

/// Underlying socket.
#[derive(Debug)]
pub enum Stream {
    Tcp(TcpStream),
    Unix(UnixStream),
}

impl Stream {
    fn fd(&self) -> RawFd {
        match self {
            Stream::Tcp(s) => s.as_raw_fd(),
            Stream::Unix(s) => s.as_raw_fd(),
        }
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.read(buf),
            Stream::Unix(s) => s.read(buf),
        }
    }
}
impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Stream::Tcp(s) => s.write(buf),
            Stream::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// One end of a multiprocessing connection.
#[derive(Debug)]
pub struct Connection {
    stream: Stream,
}

fn auth_err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, format!("AuthenticationError: {}", msg.into()))
}

/// Length header exactly as CPython writes it.
pub(crate) fn encode_header(n: usize) -> Vec<u8> {
    if n > 0x7fff_ffff {
        let mut h = (-1i32).to_be_bytes().to_vec();
        h.extend((n as u64).to_be_bytes());
        h
    } else {
        (n as i32).to_be_bytes().to_vec()
    }
}

impl Connection {
    /// Wrap an already-connected (and, if needed, already-authenticated) TCP stream.
    pub fn from_tcp(s: TcpStream) -> Connection {
        Connection { stream: Stream::Tcp(s) }
    }
    /// Wrap an already-connected Unix stream.
    pub fn from_unix(s: UnixStream) -> Connection {
        Connection { stream: Stream::Unix(s) }
    }
    pub fn stream(&self) -> &Stream {
        &self.stream
    }
    pub fn into_stream(self) -> Stream {
        self.stream
    }
    pub fn try_clone(&self) -> io::Result<Connection> {
        Ok(Connection {
            stream: match &self.stream {
                Stream::Tcp(s) => Stream::Tcp(s.try_clone()?),
                Stream::Unix(s) => Stream::Unix(s.try_clone()?),
            },
        })
    }
    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match &self.stream {
            Stream::Tcp(s) => s.set_read_timeout(t),
            Stream::Unix(s) => s.set_read_timeout(t),
        }
    }
    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match &self.stream {
            Stream::Tcp(s) => s.set_write_timeout(t),
            Stream::Unix(s) => s.set_write_timeout(t),
        }
    }
    /// Shut down both directions (the peer's recv gets EOFError).
    pub fn close(&self) -> io::Result<()> {
        match &self.stream {
            Stream::Tcp(s) => s.shutdown(std::net::Shutdown::Both),
            Stream::Unix(s) => s.shutdown(std::net::Shutdown::Both),
        }
    }

    /// Send one framed message (like `Connection.send_bytes`).
    pub fn send_bytes(&mut self, buf: &[u8]) -> io::Result<()> {
        let h = encode_header(buf.len());
        if buf.len() > 16384 {
            self.stream.write_all(&h)?;
            self.stream.write_all(buf)
        } else {
            // one write, avoids Nagle delays (CPython issue #20540)
            let mut m = h;
            m.extend_from_slice(buf);
            self.stream.write_all(&m)
        }
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8], first: bool) -> io::Result<()> {
        let mut got = 0;
        while got < buf.len() {
            match self.stream.read(&mut buf[got..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        if first && got == 0 { "EOFError: connection closed" } else { "got end of file during message" },
                    ))
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Receive one framed message (like `Connection.recv_bytes()`).
    pub fn recv_bytes(&mut self) -> io::Result<Vec<u8>> {
        self.recv_bytes_max(usize::MAX)
    }

    /// Like `recv_bytes(maxlength)`: errors ("bad message length") if the
    /// announced size exceeds `max` (the stream is then unusable, as in CPython).
    pub fn recv_bytes_max(&mut self, max: usize) -> io::Result<Vec<u8>> {
        let mut h = [0u8; 4];
        self.read_exact_or_eof(&mut h, true)?;
        let n = i32::from_be_bytes(h);
        let size: u64 = if n == -1 {
            let mut h8 = [0u8; 8];
            self.read_exact_or_eof(&mut h8, false)?;
            u64::from_be_bytes(h8)
        } else if n < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("negative message length {n}")));
        } else {
            n as u64
        };
        if size > max as u64 || size > usize::MAX as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad message length {size} (max {max})")));
        }
        let size = size as usize;
        let mut buf = Vec::new();
        // grow incrementally so a bogus header cannot force a huge allocation up front
        let mut done = 0;
        while done < size {
            let step = (size - done).min(1 << 24);
            buf.resize(done + step, 0);
            self.read_exact_or_eof(&mut buf[done..done + step], false)?;
            done += step;
        }
        Ok(buf)
    }

    /// Pickle (protocol 5) and send, like `Connection.send(obj)`.
    pub fn send(&mut self, v: &Value) -> io::Result<()> {
        let b = pickle::try_dumps(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        self.send_bytes(&b)
    }

    /// Receive and unpickle, like `Connection.recv()`.
    /// Unpickling failures are `ErrorKind::InvalidData` wrapping [`pickle::Error`].
    pub fn recv(&mut self) -> io::Result<Value> {
        let b = self.recv_bytes()?;
        pickle::loads(&b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// True if data (or EOF / error) is readable within `timeout`, without
    /// consuming anything. `Duration::ZERO` = non-blocking check.
    pub fn poll(&self, timeout: Duration) -> io::Result<bool> {
        poll_fd(self.stream.fd(), timeout)
    }
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}
extern "C" {
    fn poll(fds: *mut PollFd, nfds: std::ffi::c_ulong, timeout: i32) -> i32;
}

fn poll_fd(fd: RawFd, timeout: Duration) -> io::Result<bool> {
    const POLLIN: i16 = 0x1;
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let ms = left.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32;
        let mut p = PollFd { fd, events: POLLIN, revents: 0 };
        // SAFETY: one valid pollfd on the stack.
        let r = unsafe { poll(&mut p, 1, ms) };
        if r < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        return Ok(r > 0 && p.revents != 0);
    }
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut b = vec![0u8; n];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        if f.read_exact(&mut b).is_ok() {
            return b;
        }
    }
    // fallback: std's per-process random SipHash keys + time
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let rs = RandomState::new();
    for (i, chunk) in b.chunks_mut(8).enumerate() {
        let mut h = rs.build_hasher();
        h.write_usize(i);
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        let v = h.finish().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    b
}

/// Split `{digest}payload`; "" digest = legacy (16/20-byte, unprefixed).
fn digest_name_and_payload(msg: &[u8]) -> io::Result<(String, &[u8])> {
    if msg.len() == MD5ONLY_MESSAGE_LENGTH || msg.len() == MD5_DIGEST_LEN {
        return Ok((String::new(), msg));
    }
    if msg.first() == Some(&b'{') {
        let lim = msg.len().min(MAX_DIGEST_NAME + 2);
        if let Some(c) = msg[1..lim].iter().position(|&b| b == b'}') {
            let name = &msg[1..1 + c];
            if [&b"md5"[..], b"sha256", b"sha384", b"sha3_256", b"sha3_384"].contains(&name) {
                return Ok((String::from_utf8_lossy(name).into_owned(), &msg[c + 2..]));
            }
        }
    }
    Err(auth_err("unsupported message length, missing digest prefix, or unsupported digest"))
}

fn mac(name: &str, key: &[u8], msg: &[u8]) -> io::Result<Vec<u8>> {
    match name {
        "md5" => Ok(hmac_md5(key, msg)),
        "sha256" => Ok(hmac_sha256(key, msg)),
        other => Err(auth_err(format!("digest '{other}' not implemented by pywire (md5/sha256 only)"))),
    }
}

/// Server half of the handshake (CPython `deliver_challenge`, digest sha256).
pub fn deliver_challenge(c: &mut Connection, authkey: &[u8]) -> io::Result<()> {
    let mut message = b"{sha256}".to_vec();
    message.extend(random_bytes(MESSAGE_LENGTH));
    let mut out = CHALLENGE.to_vec();
    out.extend(&message);
    c.send_bytes(&out)?;
    let response = c.recv_bytes_max(256)?;
    let ok = (|| -> io::Result<()> {
        let (name, got) = digest_name_and_payload(&response)?;
        let name = if name.is_empty() { "md5".to_string() } else { name };
        let expected = mac(&name, authkey, &message)?;
        if expected.len() != got.len() {
            return Err(auth_err(format!("expected '{name}' of length {} got {}", expected.len(), got.len())));
        }
        if !ct_eq(&expected, got) {
            return Err(auth_err("digest received was wrong"));
        }
        Ok(())
    })();
    match ok {
        Ok(()) => c.send_bytes(WELCOME),
        Err(e) => {
            let _ = c.send_bytes(FAILURE);
            Err(e)
        }
    }
}

/// Client half of the handshake (CPython `answer_challenge`).
pub fn answer_challenge(c: &mut Connection, authkey: &[u8]) -> io::Result<()> {
    let msg = c.recv_bytes_max(256)?;
    let Some(message) = msg.strip_prefix(CHALLENGE) else {
        return Err(auth_err("Protocol error, expected challenge"));
    };
    if message.len() < MD5ONLY_MESSAGE_LENGTH {
        return Err(auth_err(format!("challenge too short: {} bytes", message.len())));
    }
    let (name, _) = digest_name_and_payload(message)?;
    let reply = if name.is_empty() {
        hmac_md5(authkey, message) // legacy server: raw HMAC-MD5, no prefix
    } else {
        let mut r = format!("{{{name}}}").into_bytes();
        r.extend(mac(&name, authkey, message)?);
        r
    };
    c.send_bytes(&reply)?;
    let resp = c.recv_bytes_max(256)?;
    if resp != WELCOME {
        return Err(auth_err("digest sent was rejected"));
    }
    Ok(())
}

fn client_handshake(mut c: Connection, authkey: &[u8], timeout: Option<Duration>) -> io::Result<Connection> {
    if timeout.is_some() {
        c.set_read_timeout(timeout)?;
        c.set_write_timeout(timeout)?;
    }
    answer_challenge(&mut c, authkey)?;
    deliver_challenge(&mut c, authkey)?;
    if timeout.is_some() {
        c.set_read_timeout(None)?;
        c.set_write_timeout(None)?;
    }
    Ok(c)
}

/// `multiprocessing.connection.Client((host, port), family="AF_INET", authkey=...)`.
/// `addr` is "host:port".
pub fn client_tcp(addr: &str, authkey: &[u8]) -> io::Result<Connection> {
    let s = TcpStream::connect(addr)?;
    client_handshake(Connection::from_tcp(s), authkey, None)
}

/// Like [`client_tcp`] but with a connect timeout (per resolved address), also
/// applied to the handshake reads/writes. Timeouts are cleared afterwards.
pub fn client_tcp_timeout(addr: &str, authkey: &[u8], timeout: Duration) -> io::Result<Connection> {
    let mut last = io::Error::new(io::ErrorKind::InvalidInput, format!("{addr}: no addresses"));
    for sa in addr.to_socket_addrs()? {
        match TcpStream::connect_timeout(&sa, timeout) {
            Ok(s) => return client_handshake(Connection::from_tcp(s), authkey, Some(timeout)),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// `Client(path, family="AF_UNIX", authkey=...)`.
pub fn client_unix(path: impl AsRef<Path>, authkey: &[u8]) -> io::Result<Connection> {
    let s = UnixStream::connect(path)?;
    client_handshake(Connection::from_unix(s), authkey, None)
}

#[derive(Debug)]
enum Inner {
    Tcp(TcpListener),
    Unix(UnixListener),
}

/// `multiprocessing.connection.Listener` equivalent.
#[derive(Debug)]
pub struct Listener {
    inner: Inner,
    authkey: Option<Vec<u8>>,
}

impl Listener {
    /// Bind "host:port" (port 0 = ephemeral, see [`Listener::local_port`]).
    pub fn bind_tcp(addr: &str, authkey: &[u8]) -> io::Result<Listener> {
        Ok(Listener { inner: Inner::Tcp(TcpListener::bind(addr)?), authkey: Some(authkey.to_vec()) })
    }
    /// Bind a Unix socket path.
    pub fn bind_unix(path: impl AsRef<Path>, authkey: &[u8]) -> io::Result<Listener> {
        Ok(Listener { inner: Inner::Unix(UnixListener::bind(path)?), authkey: Some(authkey.to_vec()) })
    }
    /// Listener without authentication (Python `Listener(authkey=None)`).
    pub fn bind_tcp_noauth(addr: &str) -> io::Result<Listener> {
        Ok(Listener { inner: Inner::Tcp(TcpListener::bind(addr)?), authkey: None })
    }
    pub fn local_port(&self) -> Option<u16> {
        match &self.inner {
            Inner::Tcp(l) => l.local_addr().ok().map(|a| a.port()),
            Inner::Unix(_) => None,
        }
    }
    pub fn local_addr(&self) -> io::Result<std::net::SocketAddr> {
        match &self.inner {
            Inner::Tcp(l) => l.local_addr(),
            Inner::Unix(_) => Err(io::Error::new(io::ErrorKind::Unsupported, "unix listener")),
        }
    }
    /// Accept one connection and authenticate it (deliver then answer).
    pub fn accept(&self) -> io::Result<Connection> {
        let mut c = match &self.inner {
            Inner::Tcp(l) => Connection::from_tcp(l.accept()?.0),
            Inner::Unix(l) => Connection::from_unix(l.accept()?.0),
        };
        if let Some(k) = &self.authkey {
            deliver_challenge(&mut c, k)?;
            answer_challenge(&mut c, k)?;
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_forms() {
        assert_eq!(encode_header(5), vec![0, 0, 0, 5]);
        assert_eq!(encode_header(0x7fff_ffff), vec![0x7f, 0xff, 0xff, 0xff]);
        assert_eq!(encode_header(0x8000_0000), vec![0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0x80, 0, 0, 0]);
    }

    #[test]
    fn recv_long_header_form() {
        let (a, b) = UnixStream::pair().unwrap();
        let mut w = a;
        let mut c = Connection::from_unix(b);
        let payload = b"hello long form";
        let mut m = (-1i32).to_be_bytes().to_vec();
        m.extend((payload.len() as u64).to_be_bytes());
        m.extend(payload);
        w.write_all(&m).unwrap();
        assert!(c.poll(Duration::from_millis(100)).unwrap());
        assert_eq!(c.recv_bytes().unwrap(), payload);
        assert!(!c.poll(Duration::ZERO).unwrap());
        drop(w);
        assert!(c.poll(Duration::from_millis(100)).unwrap()); // EOF counts as readable
        assert_eq!(c.recv_bytes().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn handshake_pairs_and_legacy() {
        // modern both ways over a socketpair
        let (a, b) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut s = Connection::from_unix(a);
            deliver_challenge(&mut s, b"pilot").and_then(|_| answer_challenge(&mut s, b"pilot"))
        });
        let mut c = Connection::from_unix(b);
        answer_challenge(&mut c, b"pilot").unwrap();
        deliver_challenge(&mut c, b"pilot").unwrap();
        t.join().unwrap().unwrap();

        // legacy <=3.11 server: 20-byte unprefixed challenge, raw HMAC-MD5 reply
        let (a, b) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut s = Connection::from_unix(a);
            let msg = random_bytes(20);
            let mut out = CHALLENGE.to_vec();
            out.extend(&msg);
            s.send_bytes(&out).unwrap();
            let r = s.recv_bytes().unwrap();
            let ok = r == hmac_md5(b"pilot", &msg);
            s.send_bytes(if ok { WELCOME } else { FAILURE }).unwrap();
            ok
        });
        let mut c = Connection::from_unix(b);
        answer_challenge(&mut c, b"pilot").unwrap();
        assert!(t.join().unwrap());

        // wrong key
        let (a, b) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut s = Connection::from_unix(a);
            deliver_challenge(&mut s, b"pilot")
        });
        let mut c = Connection::from_unix(b);
        let e = answer_challenge(&mut c, b"nope").unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(t.join().unwrap().unwrap_err().kind(), io::ErrorKind::PermissionDenied);
    }
}
