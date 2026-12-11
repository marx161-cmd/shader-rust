//! pilot-core: the world-independent PILOT driver (pilot/driver.py + rhythm.py + lifted/pose.py), shared by the phone
//! orrery brain (crates/orrery-brain, TCP planner) and the desktop renderer module (crates/pilot-py, spawned Unix
//! planner). A host supplies the World (rails + constants), the planner link and its rhythm paths; everything else is
//! one state machine with the Python's numbers.
pub mod clock;
pub mod driver;
pub mod link;
pub mod live;
pub mod np;
pub mod npz;
pub mod pose;
pub mod pyfmt;
pub mod rails;
pub mod rhythm;
pub mod scripted;
pub mod tclock;
pub mod world;

use std::sync::Arc;

pub type Log = Arc<dyn Fn(&str) + Send + Sync>;
