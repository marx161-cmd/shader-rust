//! ringbox-pilot: shipP's AUTOPILOT, step 1 = the OPTIMIZER PILOT (ctrl_ringbox.mp/scope.md 2026-11-21 "SHIP P
//! AUTOPILOT, STEP 1 = OPTIMIZER PILOT"). PILOT's stage-1 pattern on a ship instead of a free camera:
//!   snapshot (star, moons, shipP)  ->  predict the bodies once per window (shipP is massless)
//!   -> BEAM over event sequences on the song's hits (reachability mask under the thrust limit)
//!   -> exact scorer (the ship flown by the SAME tracker on the SAME pad model as live) -> sep-CMA polish
//!   -> executor: the plan -> virtual Xbox pad (sticks / triggers / boost), which ringbox-core's player_step flies.
//! Reward = PILOT's dumb reward (weighted hits landed +-20 ms on events visible from the ship) + a wreck cost.
//! No world-clock bending: arrival timing is the reachability problem. ringbox-core is only read, never changed here.
pub mod model;
pub mod predict;
pub mod events;
pub mod plan;
pub mod music;
pub mod lights;
pub mod autopilot;
pub mod snap;
pub mod look;

pub use autopilot::{Autopilot, Cfg, Out};
pub use model::{Pad, V3};
pub use snap::{Body, Nuke, ShipSt, Snap, Team, TeamShip};
