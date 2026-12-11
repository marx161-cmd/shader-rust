# music-hub (v1 + genre taps, 2026-11-25)

Spec: `~/builds/amd/shader-backdrop/docs/2026-11-25-music-hub-spec.md`. A modulation matrix: SOURCES (the playing
song's anchor points, from its v2 pack) drive the SLOTS a shader declares, through ROUTES changed only with `mhub`.
Runs inside `shader-audio` while the flag file `~/.shader/music_hub` exists (checked once a second; without it no
thread, socket or feed file exists). Start with `mhub describe` (one JSON document with everything needed).

## FEED CONTRACT (what a shader sees)

Transport = ShaderEditor SIM FEED: the shader declares `#define FEED <name>` (unique per hub shader; use the file
name), the hub writes `~/.shader/feeds/<name>.bin` 60 times a second. **SIM FEED uniforms reach MULTIPASS shaders
only** (a file with at least one `==image==` / `==name==` section); a single-pass file gets nothing.

| slot | uniform | content |
|---|---|---|
| `level <lo>..<hi>` | `uniform float hub_<slot>;` | the value, always finite and inside lo..hi |
| `trigger` | `uniform vec4 hub_<slot>;` | `x` seconds until the next firing (10000 = none announced), `y` its strength 0..1 (0 when none), `z` seconds since the last firing (10000 = never), `w` that firing's strength |
| (always) | `uniform vec4 hub_info;` | `x` known: 0 nothing / 1 live / 2 pack, `y` playing 0/1, `z` song time s (pack mode), `w` patch generation (changes on every route change / shader change) |
| (always) | `uniform vec4 hub_genre;` | `x` 1 = a genre reading is known for the playing song, 0 = not; `y` share of the strongest style now (0..1); `z` its index in `labels.json` (-1 = none); `w` 0 |

Genre taps (below) are already applied to the slot values: a shader needs no change to be tapped.

Timing: values are computed for the moment the frame is SHOWN (the hub adds ShaderEditor's playback delay,
`SimFeed.DELAY_S` = 0.120 s in v143). A firing is announced exactly `lead` seconds ahead (`x` = lead, counting down
smoothly; ShaderEditor interpolates it) and fires on the first frame at or after the pack's event time (`x` jumps to
the next one or 10000, `z` restarts from 0..1/60). Only the NEXT firing is announced: when firings are closer than the
lead, each becomes visible when the one before it fires — set `gap >= lead` on the slot if every firing must be seen a
full lead ahead. A song seek / song change re-plans (the countdown jumps). Live mode (no pack): hits fire when the
live analysis finds them (late, `x` stays 10000); beats / bars are predicted from the beat clock.

```glsl
#define FEED my_shader
// HUB_SLOT wall_dash : trigger lead 1.2 gap 1.2 : each flock crosses the box and slams the far wall on the event
// HUB_SLOT braid     : level 0..1 smooth 0.2 : how far the trail body winds into a plait
// HUB_ROUTE kick.hit wall_dash 1
// HUB_ROUTE vocals.level braid auto
==image==
uniform vec4 hub_wall_dash;   // (in, strength, since, last strength)
uniform float hub_braid;
...
float fly    = hub_wall_dash.x < 1.2 ? 1.0 - hub_wall_dash.x / 1.2 : 0.0;   // 0 -> 1 during the flight
float impact = hub_wall_dash.w * exp(-hub_wall_dash.z * 8.0);              // flash after the hit
```

## HUB_SLOT / HUB_ROUTE syntax (one line each, in the shader's source)

```
// HUB_SLOT <name> : trigger [lead <s, default 1>] [gap <s, default 0>] [combine strongest|sum] : <one sentence>
// HUB_SLOT <name> : level <lo>..<hi> [smooth <s>] [rest <v, default lo>] [combine sum|strongest] : <one sentence>
// HUB_ROUTE <from> <to> [amount 0..2|auto] [threshold x] [curve x] [invert] [decay s] [when <source> above|below x]
```
`name`: lowercase, digits, `_`, at most 27 characters (the uniform `hub_<name>` must fit 31 bytes). HUB_ROUTE lines
are the shader's shipped patch (`mhub reset` returns to it). Bad lines are skipped and listed in describe's warnings.

## HUB_GENRE: genre taps (2026-11-25)

Routes say HOW MUCH; a list of genre styles per slot says WHETHER the slot is open in the music playing right now
(operator: "the genres are what decides if it is even allowed to happen. If that faucet even gets turned on").

```
// HUB_GENRE <slot> [gain <x>] : <style> | <style> | ...      several lines per slot add up; the last gain counts
// HUB_GENRE wall_dash : Rock---Death Metal | Rock---Thrash | Electronic---Gabber
// HUB_GENRE braid gain 1.5                                    (a gain alone, on its own line)
```
- Style names exactly as in the label list (`mhub genre styles <word>` finds them; they contain commas, hence `|`).
  `Rock---*` = every style of that family. A style may sit on several slots' lists. An unknown name or slot is a
  warning in describe (shader.warnings and genre.warnings) with a did-you-mean; the rest of the line still counts.
- THE READING at song time t: the side file's stored scores (strongest 12 of 400 styles per ~1 s step), weighted by a
  triangle of half-width 1.5 s around t (~2.5 s effective), summed per style, then SHARES: share_i = score_i / the sum
  of all stored scores there (the shares of everything the tagger hears add up to 1).
- OPENING of a slot = (the sum of the shares of the styles on its list) x gain, at most 1. Even weights, deliberately
  not the average over the list.
- EFFECT: trigger slot -> each firing's strength x the opening at its moment; under 0.05 it is held back (never
  announced, does not fire, does not count for `gap`). Level slot WITH routes -> (value - lo) x opening + lo. Level
  slot with a list and NO routes -> lo + (hi - lo) x opening, through the slot's `smooth`. Slot without a list ->
  untouched. No reading for the song (no side file, live mode, no label list) -> every opening = 1 and a route-less
  listed level slot rests at its `rest`.
- `gain` (0..10, default 1): opens a tap wider without touching the list.
- Taps follow the shader's HUB_GENRE lines until changed with `mhub tap ...`; from then on they are saved in the
  patch file (`taps`), and `mhub reset` returns to the shader's lines (routes AND taps). `undo` / `history` cover them.
- Genre SOURCES (level 0..1, usable in routes and `when`): `genre.<style slug>` (e.g. `genre.rock_death_metal`) =
  that style's share now, `genre.<family slug>` (e.g. `genre.rock`, `genre.folk_world_country`) = the family's share.
  `describe` only names them; `mhub describe --genres` lists all 415.
- Verbs: `mhub tap <slot> add <style> [| <style> ...]`, `tap <slot> rm <style>`, `tap <slot> gain <x>`,
  `tap <slot> list`, `tap <slot> clear`; `mhub genre` (the reading now + every tap's opening: one sentence + JSON);
  `mhub genre styles [word | all]`; `mhub watch <slot>` adds the tap's opening (min / max / mean) and, for a trigger,
  how many firings it held back.

### Genre side file (format v1)
Written on comrade by `tools/genre_export.py` (this crate) from `~/stems-work/derived/<song_id>/genre.npz`
(analysis/derive/derive_genre.py: Essentia discogs-effnet + genre_discogs400 on the ORIGINAL mix):
comrade `~/.local/share/shader-backdrop/genre_v1/<pack stem>.gnr` + `labels.json` ({"classes": [400 names]});
phone `~/.shader/genre_v1/`. The hub looks for `<genre dir>/<pack stem>.gnr` (genre dir: phone `~/.shader/genre_v1`;
otherwise `genre_v1` next to the pack's folder; hub-sim `--genre-dir`). Little-endian:
```
 0 "GNR1" | 4 u16 version 1 | 6 u16 K (12) | 8 u32 n steps | 12 f32 hop_s (0.992) | 16 f32 patch_s (2.048)
20 f32 offset_s (0): step k covers pack seconds [offset_s + k*hop_s, + patch_s], centre + patch_s/2
24 u16 n_labels (400) | 26 u16 flags (bit 0 = body zlib) | 28 u32 body bytes as stored
32 body: u16 style index [n*K], then u8 score [n*K] (probability x255); row = step, strongest first
```
Pack <-> genre: the pack's provenance_json `song_id` (= sha1(realpath(original))[:16], the derive id). Timeline: both
are original-file seconds (the pack shifts only its stem layers by `late_s`), so offset 0; checked on 12 songs
(6 with late_s 25 ms): genre novelty vs the pack's loudness change, pooled best lag -0.05 s; lengths agree within 1 s.
Export (safe to re-run; writes only new / changed songs, index `genre_v1/.index.json`):
```
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=1G --unit=hubgenre-$RANDOM choom -n 1000 -- \
  nice -n 19 python3 crates/music-hub/tools/genre_export.py --workers 4 [--check 12]
```
Phone sync (only packs the phone has: the phone's pack names are listed over ssh, then rsync of those side files +
labels.json; never deletes): `crates/music-hub/tools/genre_sync_pixel.sh [--dry-run]`. Re-run export + sync when the
genre run (units derive-genre*) has finished. 2026-11-25: comrade 10,100 side files (45.8 MB), phone 4,000 of its 7,151
packs (18.3 MB).

## Phone: restart when shader-audio dies (2026-11-25)
ShaderEditor fires Cybersyn `external_trigger feed_<feed>` when a VISIBLE SIM FEED shader's feed is stale 3 s (at most
every 15 s). Cybersyn profiles `ShaderAudioAutostartEmberflown` (trigger `feed_emberflown`) and
`ShaderAudioAutostartHubTest` (`feed_hub_test`) run task "shader-audio: ensure" -> `~/.termux/tasker/shader_audio_ensure.sh`
-> `~/shader-audio/ensure.sh` (start-only; logs "(Cybersyn feed wake-up)" in ~/.shader/shader-audio.log). Source:
`tools/phone/` (script + `shader-audio-autostart.yaml`); apply: `cd ~/builds/crossplatform/Cybersyn &&
tools/cybersynctl apply <yaml>`. A new hub shader with its own FEED name needs one more profile in that YAML. Covers
only "a hub shader is on screen"; with another wallpaper a dead shader-audio is not noticed (ShaderEditor falls back to
its Java clock). Tested 2026-11-25: stop.sh while emberflown was visible -> back in 6 s, one instance.

## Which shader is active
ShaderEditor writes `~/.shader/feeds/<feed>.in.bin` every frame for the visible FEED shader (heartbeat on
CLOCK_MONOTONIC). Visible + fresh (< 2 s) feed -> the newest `~/shaders/*.glsl` with that `#define FEED` and HUB_SLOT
lines. Test aid: a path in `~/.shader/hub/pinned_shader` is used while no hub shader is visible.

## Files
Patch per feed: `~/.shader/hub/<feed>.json` (routes + undo + history; atomic writes; change only with mhub).
`mhub` socket: `$PREFIX/tmp/music-hub.sock` (phone), `$XDG_RUNTIME_DIR/music-hub.sock` (desktop); `MHUB_SOCK` overrides.
Headless harness: `hub-sim --pack <npz> --shader <glsl> [--genre-dir d] --check --watch <slot> --describe`; tests:
`cargo test -p music-hub` (tests/genre_taps.rs: the three effects with a synthetic side file on a real pack, the
missing file, the teaching errors, the real side file).
