//! parity helper: `notes-run filters <orders>` prints the delays (108) then the leak matrix (108 x 25);
//! `notes-run clean <orders> <in.f64>` runs the cleanup on rows of 108 levels + 108 drum weights (weights all < 0 =
//! none) at 60 rows/s and prints the 108 clean powers' levels + chord id per row. orders = 10 digits, e.g. 2223344444.
use audio_core::{filters, notes::NoteCleanup, N_BANDS};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut orders = [0u8; 10];
    for (k, c) in a[2].bytes().enumerate() {
        orders[k] = c - b'0';
    }
    let mut out = String::new();
    if a[1] == "filters" {
        out.push_str(&filters::delays_s(N_BANDS, &orders, filters::FS_DEFAULT).iter().map(|x| format!("{x:.15e}")).collect::<Vec<_>>().join(" "));
        out.push('\n');
        for r in filters::leak_matrix(N_BANDS, &orders, filters::FS_DEFAULT) {
            out.push_str(&r.iter().map(|x| format!("{x:.15e}")).collect::<Vec<_>>().join(" "));
            out.push('\n');
        }
    } else {
        let raw = std::fs::read(&a[3]).expect("read");
        let v: Vec<f64> = raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        let mut nc = NoteCleanup::new(&orders, filters::FS_DEFAULT);
        for r in v.chunks_exact(2 * N_BANDS) {
            let row: Vec<f32> = r[..N_BANDS].iter().map(|x| *x as f32).collect();
            let mut w = [0.0; N_BANDS];
            w.copy_from_slice(&r[N_BANDS..]);
            let o = nc.step(&row, if w[0] < 0.0 { None } else { Some(&w) }, 1.0 / 60.0);
            out.push_str(&o.clean.iter().map(|x| format!("{x:.7e}")).collect::<Vec<_>>().join(" "));
            out.push_str(&format!(" {}\n", o.chord_id));
        }
    }
    print!("{out}");
}
