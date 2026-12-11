//! music-hub: a modulation matrix from the playing song to a shader (plan: shader-backdrop
//! docs/2026-11-25-music-hub-spec.md; contract for shader authors: crates/music-hub/README.md "FEED CONTRACT").
//! SOURCES (sources.rs) = the song's anchor points from its v2 pack (song-core `full`), plus a few live ones;
//! SLOTS (slots.rs) = what the shader declares in `// HUB_SLOT` lines; ROUTES (routes.rs) = source -> slot, amount;
//! the HUB (hub.rs) evaluates them 60 times a second and writes the shader's SIM FEED file (feed.rs); the `mhub`
//! command talks to it over a socket (server.rs). Hosted by shader-audio behind the flag file ~/.shader/music_hub.
pub mod feed;
pub mod genre;
pub mod hub;
pub mod routes;
pub mod server;
pub mod slots;
pub mod sources;
