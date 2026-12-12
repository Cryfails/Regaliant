//! The D16 multisample copy of `fixm6dimp4.rs`, in a module of its own that sorts after every other device test of a single-threaded run.
use super::fixm6dimp4;

#[test]
fn fixm6dimp4_zd16_device_copy_route_round_trips_a_d16_plane() {
    fixm6dimp4::d16_copy_round_trips();
}
