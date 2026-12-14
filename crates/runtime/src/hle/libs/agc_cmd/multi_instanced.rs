//! The typed call `sceAgcDcbDrawIndexMultiInstanced`: the one draw this library writes as a private packet (no hardware packet carries
//! its ids table). The writer and the reader's boundary share this definition, so the fields the title's call passed are the fields the
//! reader hands on, in the same places. The draw is still issued where the walk reaches its packet (submission order, chained and
//! reused buffers, COND_EXEC and predication as the walk applies them), never at the call: the call cannot know which submission runs
//! the buffer, how often, under which registers or after which waits.

use super::{hi, lo};

/// The arguments after the magic and the operation: count, index address low and high, ids address low and high, instances, initiator.
pub const ARGS: u64 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiInstanced {
    pub count: u32,
    pub index: u64,
    pub ids: u64,
    pub instances: u32,
    /// The draw initiator exactly as `sceAgcDcbDrawIndex` makes it from the call's modifier.
    pub initiator: u32,
}

impl MultiInstanced {
    /// The packet's arguments, in the order `read` takes them.
    pub fn args(&self) -> [u32; ARGS as usize] {
        [self.count, lo(self.index), hi(self.index), lo(self.ids), hi(self.ids), self.instances, self.initiator]
    }

    /// The fields of a packet of `n` arguments (`a(i)`: argument `i` after the operation). Err(n): another count has no defined field.
    pub fn read(n: u64, a: &dyn Fn(u64) -> u32) -> Result<MultiInstanced, u64> {
        if n != ARGS {
            return Err(n);
        }
        let addr = |l: u64| u64::from(a(l)) | u64::from(a(l + 1)) << 32;
        Ok(MultiInstanced { count: a(0), index: addr(1), ids: addr(3), instances: a(5), initiator: a(6) })
    }

    /// The DRAW_INDEX_2 payload `sceAgcDcbDrawIndex` writes for the same index count, address and initiator.
    pub fn draw_index_2(&self) -> [u32; 5] {
        draw_index_2(self.count, self.index, self.initiator)
    }
}

/// DRAW_INDEX_2 payload (PAL `PM4_PFP_DRAW_INDEX_2`): max size, index address low and high, index count, initiator. The library writes
/// a max size of at least 1 (an index count of 0 still names a one-index buffer).
pub fn draw_index_2(count: u32, index: u64, initiator: u32) -> [u32; 5] {
    [count.max(1), lo(index), hi(index), count, initiator]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The arguments the writer emits read back as the same call: every field, an address with a high dword, no ids table (address 0).
    #[test]
    fn written_arguments_read_back_as_the_call() {
        for call in [
            MultiInstanced { count: 6, index: 0x1_2345_6780, ids: 0x2_0000_1000, instances: 3, initiator: 0x20 },
            MultiInstanced { count: 300_000, index: 0x1000, ids: 0, instances: 4096, initiator: 0 },
        ] {
            let args = call.args();
            assert_eq!(MultiInstanced::read(ARGS, &|i| args[i as usize]), Ok(call));
        }
        let args = MultiInstanced { count: 6, index: 0x1_2345_6780, ids: 0x2_0000_1000, instances: 3, initiator: 0x20 }.args();
        assert_eq!(args, [6, 0x2345_6780, 1, 0x1000, 2, 3, 0x20]);
    }

    /// Another argument count (the six an older library wrote, or an extra dword) has no defined field: refused with its count, and no
    /// argument past the count is read.
    #[test]
    fn another_argument_count_is_refused_with_its_count() {
        for n in [6u64, 8] {
            let read = MultiInstanced::read(n, &|i| {
                assert!(i < n, "argument {i} of {n}");
                1
            });
            assert_eq!(read, Err(n));
        }
    }

    /// The payload handed on is `sceAgcDcbDrawIndex`'s own for the same arguments, max size included: equal to the count, and 1 for a
    /// count of 0 (where a payload rebuilt from the count alone would name 0).
    #[test]
    fn handed_on_payload_is_the_draw_index_packet() {
        let draw = |count| MultiInstanced { count, index: 0x1_2345_6780, ids: 0, instances: 1, initiator: 0x20 }.draw_index_2();
        assert_eq!(draw(6), [6, 0x2345_6780, 1, 6, 0x20]);
        assert_eq!(draw(0), [1, 0x2345_6780, 1, 0, 0x20]);
        assert_eq!(draw_index_2(6, 0x1000, 0), [6, 0x1000, 0, 6, 0]);
    }
}
