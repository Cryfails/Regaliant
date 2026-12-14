/// Retire effects in dependency order on one and multiple queues. Expose a cycle. An interior label waits without shortening the allocation.
/// Order graphics copy 14 before queue 56 command 512 consumes the 720-byte descriptor range. Refuse a missing edge.
#[test]
fn queue_ordering() {
    super::super::super::submit::run_queue_ordering_fixture();
    super::super::super::submit::check_distinct_timelines();
}
