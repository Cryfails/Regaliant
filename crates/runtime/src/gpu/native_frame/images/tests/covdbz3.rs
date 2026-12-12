// covdbz3: the third pass of the depth and stencil surface coverage. Sources: Mesa `gfx103.json` (DbPRTFaultBehavior, the DB_Z_INFO and
// DB_STENCIL_INFO fields), PAL `gfx9_plus_merged_enum.h` (the same enum), Vulkan Sparse Resources (`residencyNonResidentStrict`).
use super::*;
use super::covdbz::db;
use crate::gpu::native_frame::images::target_spec::{holds_no_nonresident_byte, prt_fault_asked};

/// Rows COVDBZ-0005, 0007, 0016, 0018: PARTIALLY_RESIDENT with FAULT_BEHAVIOR 0 to 3 on each plane. Which plane asks something of a missing page is
/// one rule of the two info words (`prt_fault_asked`); the bind admits every value on every route (covdbz4: the draw is cut over the pages that are not
/// resident, `images/prtfault.rs`, its tests in `covdbz4_prt_*`), so nothing of it is refused at the bind any more. PARTIALLY_RESIDENT 0 and the word
/// of an unbound plane read nothing.
#[test]
fn covdbz3_prt_fault_every_value_on_each_route_and_plane() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut cases = 0;
    for (zinfo_bound, sinfo_bound) in [(true, false), (false, true), (true, true)] {
        for plane in [0x28040u32, 0x28044] {
            for resident in 0..2u32 {
                for fault in 0..4u32 {
                    let mut regs = db(if zinfo_bound { 3 } else { 0 }, sinfo_bound, false);
                    with_bits_for(&mut regs, plane, resident, fault);
                    let bound = if plane == 0x28040 { zinfo_bound } else { sinfo_bound };
                    let asked = bound && resident == 1 && fault != 0;
                    assert_eq!(prt_fault_asked(ctx_reg(&regs, 0x28040), ctx_reg(&regs, 0x28044)), asked, "{plane:#x} r{resident} f{fault}");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 3 * 2 * 2 * 4);
    // The route question is one rule over the three records.
    for (sparse, dense, device_value) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        assert_eq!(holds_no_nonresident_byte(sparse, dense, device_value), !(sparse || dense || device_value));
    }
}

fn with_bits_for(regs: &mut Regs, plane: u32, resident: u32, fault: u32) {
    let word = ctx_reg(regs, plane) & !((1 << 12) | (3 << 9));
    set(regs, plane, word | (resident << 12) | (fault << 9));
}
