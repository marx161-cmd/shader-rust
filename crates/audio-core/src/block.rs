//! The published result: one fixed-size block per row, the only thing the renderer / ShaderEditor / other readers
//! see. The layout is defined ONCE here (`Block::visit`); `layout()` describes it (name, offset, type, count) so the
//! Python and Java readers are generated from it and can never drift from a hand-copied struct.
//! Little-endian, no padding. A host writes it under a seqlock on the `seq` field (odd = mid-write).
use crate::N_BANDS;

pub const MAGIC: u32 = 0x314E_4153; // "SAN1"
pub const VERSION: u32 = 1;

/// the scalar uniforms, by the names the shaders know. (name, count)
pub const SCALARS: &[(&str, usize)] = &[
    ("u_tbeat", 1), ("u_beat_phase", 1), ("u_beat_count", 1), ("u_beat_conf", 1), ("u_beat_bpm", 1), ("u_beat_bar_phase", 1),
    ("beat_source", 1), ("beat_odf", 1), ("u_kick", 1), ("u_drum_mid", 1), ("u_drum_high", 1),
    ("u_stem_drums", 1), ("u_stem_bass", 1), ("u_stem_tonal", 1), ("u_held", 1), ("u_held_pitch", 1),
    ("u_ms_source", 1), ("u_ms_cur_a", 4), ("u_ms_cur_b", 4), ("u_ms_sec_a", 4), ("u_ms_sec_b", 4), ("u_ms_next_a", 4), ("u_ms_next_b", 4),
    ("u_ms_change", 1), ("u_ms_change_age", 1), ("u_ms_next_in", 1), ("u_ms_drop_in", 1), ("u_ms_bar_phase", 1), ("u_ms_repeat", 1), ("u_ms_song_pos", 1),
    ("song_layer", 1), ("music_score", 1), ("mode", 1), ("gate_mode", 1), ("chord_id", 1), ("chord_score", 1), ("tap_bpm", 1), ("rate_hz", 1), ("delay_s", 1),
];
pub const N_SCALARS: usize = 57;
pub const META: [&str; 11] = ["rms", "sub", "bass", "lowmid", "mid", "highmid", "presence", "brilliance", "centroid", "flux", "onset"];
/// the band rows, in this order
pub const ROWS: [&str; 7] = ["bands", "drums", "bass", "tonal", "onset", "kickflat", "clean"];
/// the LIVE drum accents as events, for readers that plan ahead (the pilots): a ring of the newest ones
pub const ACCENT_RING: usize = 16;

#[derive(Clone)]
pub struct Block {
    /// rows written so far (the host also uses it as the seqlock counter base)
    pub seq: u32,
    /// host monotonic time of this write, ns
    pub t_write_ns: i64,
    /// audio time of the drawn row, s (the tap's clock)
    pub t_audio: f64,
    /// the published beat count and its rate (beats/s) at t_write_ns: readers extrapolate at most 0.1 s
    pub beat_count: f64,
    pub beat_rate: f64,
    pub rows: [[f32; N_BANDS]; 7],
    /// chord membership per pitch class (0 = C)
    pub chord: [f32; 12],
    pub meta: [f32; 11],
    pub scalars: [f32; N_SCALARS],
    /// live accents found so far; accent k (0-based) sits in slot k % ACCENT_RING
    pub accent_seq: u32,
    /// when each accent is HEARD, on the host's monotonic clock, s (on the desktop this is up to ~0.6 s ahead of now)
    pub accent_t: [f64; ACCENT_RING],
    pub accent_strength: [f32; ACCENT_RING],
    /// 0 kick, 1 snare / mids, 2 hats
    pub accent_drum: [f32; ACCENT_RING],
}

pub trait Sink {
    fn u32(&mut self, name: &str, v: u32);
    fn i64(&mut self, name: &str, v: i64);
    fn f64(&mut self, name: &str, v: f64);
    fn f64s(&mut self, name: &str, v: &[f64]);
    fn f32s(&mut self, name: &str, v: &[f32]);
}

impl Default for Block {
    fn default() -> Self {
        Block { seq: 0, t_write_ns: 0, t_audio: 0.0, beat_count: 0.0, beat_rate: 2.0, rows: [[0.0; N_BANDS]; 7], chord: [0.0; 12], meta: [0.0; 11], scalars: [0.0; N_SCALARS], accent_seq: 0, accent_t: [0.0; ACCENT_RING], accent_strength: [0.0; ACCENT_RING], accent_drum: [0.0; ACCENT_RING] }
    }
}

impl Block {
    /// THE layout: every field, in file order.
    pub fn visit(&self, s: &mut dyn Sink) {
        s.u32("magic", MAGIC);
        s.u32("version", VERSION);
        s.u32("seq", self.seq);
        s.u32("n_bands", N_BANDS as u32);
        s.i64("t_write_ns", self.t_write_ns);
        s.f64("t_audio", self.t_audio);
        s.f64("beat_count", self.beat_count);
        s.f64("beat_rate", self.beat_rate);
        for (k, name) in ROWS.iter().enumerate() {
            s.f32s(name, &self.rows[k]);
        }
        s.f32s("chord", &self.chord);
        let mut off = 0;
        for (k, name) in META.iter().enumerate() {
            s.f32s(&format!("u_{name}"), &self.meta[k..k + 1]);
        }
        for (name, n) in SCALARS {
            s.f32s(name, &self.scalars[off..off + n]);
            off += n;
        }
        s.u32("accent_seq", self.accent_seq);
        s.f32s("accent_strength", &self.accent_strength);
        s.f32s("accent_drum", &self.accent_drum);
        s.u32("accent_pad", 0);
        s.f64s("accent_t", &self.accent_t);
    }

    pub fn push_accent(&mut self, t_heard: f64, strength: f64, drum: u8) {
        let k = self.accent_seq as usize % ACCENT_RING;
        self.accent_t[k] = t_heard;
        self.accent_strength[k] = strength as f32;
        self.accent_drum[k] = drum as f32;
        self.accent_seq = self.accent_seq.wrapping_add(1);
    }

    pub fn set(&mut self, name: &str, v: &[f64]) {
        let mut off = 0;
        for (n, c) in SCALARS {
            if *n == name {
                assert_eq!(*c, v.len(), "{name}");
                for (k, x) in v.iter().enumerate() {
                    self.scalars[off + k] = *x as f32;
                }
                return;
            }
            off += c;
        }
        panic!("no scalar {name}");
    }

    pub fn get(&self, name: &str) -> &[f32] {
        let mut off = 0;
        for (n, c) in SCALARS {
            if *n == name {
                return &self.scalars[off..off + c];
            }
            off += c;
        }
        panic!("no scalar {name}");
    }

    pub fn to_bytes(&self, out: &mut Vec<u8>) {
        struct B<'a>(&'a mut Vec<u8>);
        impl Sink for B<'_> {
            fn u32(&mut self, _: &str, v: u32) {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            fn i64(&mut self, _: &str, v: i64) {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            fn f64(&mut self, _: &str, v: f64) {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            fn f64s(&mut self, _: &str, v: &[f64]) {
                for x in v {
                    self.0.extend_from_slice(&x.to_le_bytes());
                }
            }
            fn f32s(&mut self, _: &str, v: &[f32]) {
                for x in v {
                    self.0.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out.clear();
        self.visit(&mut B(out));
    }
}

pub struct Field {
    pub name: String,
    pub offset: usize,
    /// "u32" | "i64" | "f64" | "f32"
    pub ty: &'static str,
    pub count: usize,
}

/// every field of the block with its byte offset; the last entry's end = the block size.
pub fn layout() -> (Vec<Field>, usize) {
    struct L(Vec<Field>, usize);
    impl L {
        fn add(&mut self, name: &str, ty: &'static str, size: usize, count: usize) {
            self.0.push(Field { name: name.into(), offset: self.1, ty, count });
            self.1 += size * count;
        }
    }
    impl Sink for L {
        fn u32(&mut self, n: &str, _: u32) {
            self.add(n, "u32", 4, 1)
        }
        fn i64(&mut self, n: &str, _: i64) {
            self.add(n, "i64", 8, 1)
        }
        fn f64(&mut self, n: &str, _: f64) {
            self.add(n, "f64", 8, 1)
        }
        fn f64s(&mut self, n: &str, v: &[f64]) {
            self.add(n, "f64", 8, v.len())
        }
        fn f32s(&mut self, n: &str, v: &[f32]) {
            self.add(n, "f32", 4, v.len())
        }
    }
    let mut l = L(vec![], 0);
    Block::default().visit(&mut l);
    (l.0, l.1)
}

/// the layout as JSON (for `shader-audio --layout` and the generated readers).
pub fn layout_json() -> String {
    let (f, size) = layout();
    let items: Vec<String> = f.iter().map(|x| format!("  {{\"name\": \"{}\", \"offset\": {}, \"type\": \"{}\", \"count\": {}}}", x.name, x.offset, x.ty, x.count)).collect();
    format!("{{\"magic\": {MAGIC}, \"version\": {VERSION}, \"size\": {size}, \"seq_offset\": 8, \"n_bands\": {N_BANDS},\n \"fields\": [\n{}\n ]}}\n", items.join(",\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_is_consistent() {
        assert_eq!(SCALARS.iter().map(|s| s.1).sum::<usize>(), N_SCALARS);
        let (f, size) = layout();
        let mut b = Vec::new();
        Block::default().to_bytes(&mut b);
        assert_eq!(b.len(), size);
        assert_eq!(f.iter().find(|x| x.name == "seq").unwrap().offset, 8);
        assert_eq!(&b[..4], &MAGIC.to_le_bytes());
        let mut names: Vec<&str> = f.iter().map(|x| x.name.as_str()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), f.len(), "duplicate field name");
    }
}
