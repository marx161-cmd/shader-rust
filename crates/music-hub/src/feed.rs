//! The hand-over to ShaderEditor: its SIM FEED file `~/.shader/feeds/<name>.bin` (ShaderEditor-songin
//! opengl/SimFeed.java, v113..v143), written exactly as the app reads it:
//!   header 64 bytes: "RBF1" | version u32 | seq u32 (odd = being written) | n u32 | t_prev f64 | t_cur f64 (CLOCK_MONOTONIC s)
//!   then n records of 80 bytes: name[32] (NUL-padded ASCII) | kind u8 (0 float) | ncomp u8 | interp u8 | pad |
//!   prev[4] f32 | cur[4] f32 | 12 unused bytes.
//! The app maps the file ONCE at its size then -> the file is created at the full size (64 + 256 x 80) and never
//! replaced (a rename would leave the app on the old inode). It plays the snapshots back DELAY_S behind their stamp,
//! Catmull-Rom between snapshots whose record has interp = 1; interp = 0 marks a jump (no smoothing across it).
//! Bytes 48..52 = "MHUB": this file is the hub's (it never writes into a feed another brain owns).
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{fence, Ordering};

pub const HDR: usize = 64;
pub const REC: usize = 80;
pub const MAX_REC: usize = 256;
pub const SIZE: usize = HDR + MAX_REC * REC;
/// SimFeed.DELAY_S in ShaderEditor v143 (was 0.080 in v114..v115, 0.120 since v116)
pub const APP_DELAY_S: f64 = 0.120;

pub struct Rec<'a> {
    pub name: &'a str,
    pub comps: u8,
    pub interp: bool,
    pub v: [f32; 4],
}

pub struct FeedWriter {
    pub path: String,
    ptr: *mut u8,
    seq: u32,
    prev: Vec<(String, [f32; 4])>,
    t_prev: f64,
}

unsafe impl Send for FeedWriter {}

impl Drop for FeedWriter {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, SIZE) };
    }
}

impl FeedWriter {
    /// Err(text) when the file belongs to another writer (RBF1 without our marker) or cannot be mapped.
    pub fn open(path: &str) -> Result<FeedWriter, String> {
        if let Ok(b) = std::fs::read(path) {
            if b.len() >= 52 && &b[0..4] == b"RBF1" && &b[48..52] != b"MHUB" {
                return Err(format!("{path} belongs to another feed writer (a brain); give this shader its own #define FEED name"));
            }
        }
        if let Some(dir) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).map_err(|e| format!("{path}: {e}"))?;
        if f.metadata().map(|m| m.len() as usize).unwrap_or(0) < SIZE {
            f.set_len(SIZE as u64).map_err(|e| format!("{path}: {e}"))?;
        }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), SIZE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("{path}: mmap failed"));
        }
        let ptr = p as *mut u8;
        // continue the existing counter so a reader never sees the same seq with new content
        let seq = u32::from_le(unsafe { std::ptr::read_volatile(ptr.add(8) as *const u32) }).wrapping_add(2) & !1;
        Ok(FeedWriter { path: path.into(), ptr, seq, prev: Vec::new(), t_prev: 0.0 })
    }

    fn put(&mut self, off: usize, b: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.ptr.add(off), b.len()) };
    }

    /// one snapshot, stamped `t_cur` (CLOCK_MONOTONIC s; the app shows it APP_DELAY_S later)
    pub fn write(&mut self, t_cur: f64, recs: &[Rec]) {
        let n = recs.len().min(MAX_REC);
        let same_layout = self.prev.len() == n && self.prev.iter().zip(recs).all(|(p, r)| p.0 == r.name);
        unsafe {
            std::ptr::write_volatile(self.ptr.add(8) as *mut u32, (self.seq | 1).to_le());
        }
        fence(Ordering::SeqCst);
        let mut rec = [0u8; REC];
        for (k, r) in recs.iter().take(n).enumerate() {
            rec.fill(0);
            let nb = r.name.as_bytes();
            let nl = nb.len().min(31);
            rec[..nl].copy_from_slice(&nb[..nl]);
            rec[32] = 0;
            rec[33] = r.comps.clamp(1, 4);
            rec[34] = (r.interp && same_layout) as u8;
            let pv = if same_layout { self.prev[k].1 } else { r.v };
            for c in 0..4 {
                rec[36 + 4 * c..40 + 4 * c].copy_from_slice(&pv[c].to_le_bytes());
                rec[52 + 4 * c..56 + 4 * c].copy_from_slice(&r.v[c].to_le_bytes());
            }
            self.put(HDR + k * REC, &rec);
        }
        let t_prev = if same_layout { self.t_prev } else { t_cur - 1.0 / 60.0 };
        let mut h = [0u8; HDR];
        h[0..4].copy_from_slice(b"RBF1");
        h[4..8].copy_from_slice(&1u32.to_le_bytes());
        h[8..12].copy_from_slice(&(self.seq | 1).to_le_bytes());
        h[12..16].copy_from_slice(&(n as u32).to_le_bytes());
        h[16..24].copy_from_slice(&t_prev.to_le_bytes());
        h[24..32].copy_from_slice(&t_cur.to_le_bytes());
        h[48..52].copy_from_slice(b"MHUB");
        self.put(0, &h);
        fence(Ordering::SeqCst);
        self.seq = self.seq.wrapping_add(2);
        unsafe {
            std::ptr::write_volatile(self.ptr.add(8) as *mut u32, self.seq.to_le());
        }
        self.prev = recs.iter().take(n).map(|r| (r.name.to_string(), r.v)).collect();
        self.t_prev = t_cur;
    }
}

/// what a reader sees (tests / the harness): (seq, t_prev, t_cur, [(name, comps, interp, cur)])
pub type Snapshot = (u32, f64, f64, Vec<(String, u8, bool, [f32; 4])>);

pub fn read(path: &str) -> Option<Snapshot> {
    let b = std::fs::read(path).ok()?;
    if b.len() < HDR || &b[0..4] != b"RBF1" {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let d = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let n = (u(12) as usize).min(MAX_REC);
    let mut recs = Vec::new();
    for k in 0..n {
        let o = HDR + k * REC;
        let nl = b[o..o + 32].iter().position(|c| *c == 0).unwrap_or(32);
        let name = String::from_utf8_lossy(&b[o..o + nl]).into_owned();
        let mut v = [0f32; 4];
        for (c, x) in v.iter_mut().enumerate() {
            *x = f32::from_le_bytes(b[o + 52 + 4 * c..o + 56 + 4 * c].try_into().unwrap());
        }
        recs.push((name, b[o + 33], b[o + 34] != 0, v));
    }
    Some((u(8), d(16), d(24), recs))
}
