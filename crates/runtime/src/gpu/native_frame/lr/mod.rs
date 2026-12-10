//! The live replay: one folder for every new file of that work, so no two pieces add lines to `native_frame/mod.rs`.
//! Each submodule is filled by the piece named in its own first line.

pub(crate) mod carry;
pub(crate) mod host;
pub(crate) mod maps;
pub(crate) mod count;
pub(crate) mod shot;
pub(crate) mod time;
pub(crate) mod regfeed;
pub(crate) mod hdrless;
pub(crate) mod player;
pub(crate) mod cli;
