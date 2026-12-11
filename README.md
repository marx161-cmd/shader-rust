# shader-rust

Rust parts of [audio-reactive-shaders](https://github.com/marx161-cmd/audio-reactive-shaders): the live
music analysis as its own process, and the Ringbox world + its autopilot as a Python module. Everything is
optional: the renderer and the shaders run without it (the Python paths stay the default).

Proof of concept, not maintained. Built and run on one Fedora box (and an Android phone for the phone hosts).

## Crates

| crate | what it is |
|---|---|
| `audio-core` | the live music analysis (beat tracking, accents, notes, section moments): band rows in, finished numbers out. Pure: no files, sockets or clocks |
| `shader-audio` | the host process: reads the 120-band tap (`/dev/shm/shader_bands` from [easyeffects-shader-bands](https://github.com/marx161-cmd/easyeffects-shader-bands)), runs `audio-core`, publishes one block at `/dev/shm/shader_analysis` 60 times a second (seqlock; layout from `shader-audio --layout`) |
| `song-core` | the song layer inside `shader-audio --song-layer`: what is playing (MPRIS via `playerctl`), the song index, the per-song analysis packs |
| `music-hub` | a modulation matrix from the playing song's events to shader slots (`mhub` CLI) |
| `shader-go-signal` | desktop play/pause/stop signal for a phone wallpaper over ssh; `shader-audio` reuses its now-playing reader |
| `ringbox-core` | the Ringbox world (`ringbox.mp/sim.py` and its helpers) in Rust |
| `ringbox-pilot` | the autopilot that flies one ship: plans over upcoming events and the music, outputs a virtual gamepad |
| `ringbox-py` | the Python module `ringbox_rs` (pyo3) the renderer loads |
| `pilot-core` | shared pilot pieces (clocks, pose, rhythm) |
| `pywire` | Python `multiprocessing.connection` + pickle 5 with numpy, std only |
| `rebound-sys` | [REBOUND](https://github.com/hannorein/rebound) 5.2.2, vendored C, built with `cc` |

## Build

```sh
cargo build --release          # Linux desktop
```

Phone builds: `cargo build --release --target aarch64-linux-android`, with your NDK clang as the linker
(see `.cargo/config.toml`).

## Use with audio-reactive-shaders

- Live analysis in Rust: run `target/release/shader-audio --song-layer` (e.g. as a user service next to
  EasyEffects) and start the renderer with `SHADER_AUDIO_RUST=1`.
- Ringbox world + autopilot in Rust: copy `target/release/libringbox_rs.so` to
  `~/.local/lib/shader-rust/python/ringbox_rs.so` (or point `RINGBOX_RS_LIB` at its folder). The Ringbox
  shader then flies its autopilot ship; `RINGBOX_RUST=1` also runs the whole world in Rust.
- The phone ssh target in `shader-go-signal` / `music-hub/tools` is the ssh config alias `phone`
  (`PIXEL_SSH` for the shell tool).

## Tests

`cargo test --release`: unit tests and the interop tests. Known failure: `ringbox-core`'s
`losslog::md5_json_npy` pins a hash of `reference/ringbox-brain/.../sim.py` that changed after it was
written. The `parity/` folders compare each port with its Python original and need data that is not in
this repo.

## Credits

- REBOUND by Hanno Rein and contributors, GPL-3.0 (`crates/rebound-sys/vendor/rebound-5.2.2/LICENSE`).
- Rust dependencies from crates.io (pyo3 and others): MIT / Apache-2.0 and similar,
  see `Cargo.lock`.

Licence: GPL-3.0-or-later (`LICENSE`).
