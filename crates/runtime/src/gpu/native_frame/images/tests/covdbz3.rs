// covdbz3: the third pass of the depth and stencil surface coverage. Sources: Mesa `gfx103.json` (DbPRTFaultBehavior, the DB_Z_INFO and
// DB_STENCIL_INFO fields), PAL `gfx9_plus_merged_enum.h` (the same enum), Vulkan Sparse Resources (`residencyNonResidentStrict`).
use super::*;
use super::covdbz::db;
use crate::gpu::native_frame::images::target_spec::{holds_no_nonresident_byte, prt_fault_asked, prt_fault_rule};

/// Rows COVDBZ-0005, 0007, 0016, 0018: PARTIALLY_RESIDENT with FAULT_BEHAVIOR 0 to 3 on each plane, on each route the image can have. A fault behaviour
/// acts only on a tile that is not resident, so a plain image (no sparse record, no dense record, no device-value layer) gives the console's result
/// for every value (the bind admits it); FAULT_ZERO is admitted on every route (a missing page reads zero); FAULT_ONE, FAULT_FAIL and FAULT_PASS on an
/// image that does hold a non-resident span are the named `target_prt_fault_unmodeled`. PARTIALLY_RESIDENT 0 and the word of an unbound plane read nothing.
#[test]
fn covdbz3_prt_fault_every_value_on_each_route_and_plane() {
    use crate::gpu::native_frame::targets::refusal::TARGET_PRT_FAULT_UNMODELED as UNMODELED;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The route facts of the held image: (sparse record, dense record, device-value layers).
    let routes: [(&str, (bool, bool, bool), bool); 4] = [
        ("plain", (false, false, false), false),
        ("sparse", (true, false, false), true),
        ("dense", (false, true, false), true),
        ("device value layers", (false, false, true), true),
    ];
    let mut cases = 0;
    for (route_name, route, nonresident) in routes {
        for (zinfo_bound, sinfo_bound) in [(true, false), (false, true), (true, true)] {
            for plane in [0x28040u32, 0x28044] {
                for resident in 0..2u32 {
                    for fault in 0..4u32 {
                        let mut regs = db(if zinfo_bound { 3 } else { 0 }, sinfo_bound, false);
                        with_bits_for(&mut regs, plane, resident, fault);
                        let bound = if plane == 0x28040 { zinfo_bound } else { sinfo_bound };
                        let asked = bound && resident == 1 && fault != 0;
                        assert_eq!(prt_fault_asked(ctx_reg(&regs, 0x28040), ctx_reg(&regs, 0x28044)), asked, "{route_name} {plane:#x} r{resident} f{fault}");
                        let want = if asked && nonresident { Err(UNMODELED) } else { Ok(()) };
                        assert_eq!(prt_fault_rule(&regs, Some(route)), want, "{route_name} {plane:#x} resident {resident} fault {fault}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 4 * 3 * 2 * 2 * 4);
    // The route question is one rule over the three records.
    for (sparse, dense, device_value) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        assert_eq!(holds_no_nonresident_byte(sparse, dense, device_value), !(sparse || dense || device_value));
    }
    // No image held at the base (a bind that made none, an inert setup): nothing to refuse.
    let regs = db(3, false, false);
    let mut asked = regs.clone();
    with_bits_for(&mut asked, 0x28040, 1, 3);
    assert_eq!(prt_fault_rule(&asked, None), Ok(()));
}

fn with_bits_for(regs: &mut Regs, plane: u32, resident: u32, fault: u32) {
    let word = ctx_reg(regs, plane) & !((1 << 12) | (3 << 9));
    set(regs, plane, word | (resident << 12) | (fault << 9));
}
