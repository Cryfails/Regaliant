//! Unit states for the buffer reader's image-sync preflight (`draw.stage.buffer_image_sync`). Each state is a legal image
//! store and arena; the draw fixtures drive the production decision (`adopt_guest_sync`) over them under their own evaluations.
use super::*;
use super::tests::refill::{Arn, entry};
use crate::gpu::native_frame::issue::seam::fakes::OneRun;
use rdna::seal::{Evaluation, On};

type Plan = Result<Vec<(u64, Vec<u32>)>, &'static str>;
type Decide<'a> = &'a dyn Fn(&mut Evaluation<'_, On>) -> Plan;

/// The guest memory the executed-write fixtures of the draw rows write.
const BASE: u64 = crate::mem::GUEST_BASE;

fn one_level() -> Entry {
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 56, width: 512, height: 512, levels: 1, slices: 2, linear_pitch: None,
    }).unwrap();
    entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 2)
}

/// One level of one layer held, as the ledger left it: `filled` levels and layers, a recorded write, a covering write.
fn held(filled: (u32, u32), recorded: bool, proven: bool) -> NativeImages<NoDiag> {
    let mut entry = one_level();
    entry.filled = filled;
    let mut images = NativeImages::<NoDiag>::with_diagnostics();
    images.active.surfaces.clear();
    images.refills.refill.stale.clear();
    let (start, end) = entry.cell_span(0, 0).unwrap();
    images.surf_insert(BASE, entry);
    images.refill_mark(GuestRange { base: start, len: end - start });
    if recorded {
        images.contents.ledger.latest_layer.insert((BASE, 0), super::super::issue::arena::write_stamp());
        images.contents.ledger.recorded.insert((BASE, 0, 0));
    }
    if proven {
        images.contents.ledger.cover.insert((BASE, 0, 0),
            super::cover::Cover::of_rect((0, 0, 512, 512), (512, 512)).unwrap());
    }
    images
}

/// Every state of the preflight with its named case: the range given to the callback and the production decision to run on
/// it. The held surfaces own no device image, so each store lets go of them before it is dropped.
pub(crate) fn sync_cases(visit: &mut dyn FnMut(&'static str, GuestRange, Decide<'_>)) {
    let len = one_level().slice.unwrap();
    // A buffer read of sixteen bytes at the start of the image's first layer.
    let layer = GuestRange { base: BASE, len: 16 };
    let arena = Arn::new(BASE, len as usize);

    // Nothing to read: no byte, so nothing to give.
    let none = NativeImages::<NoDiag>::with_diagnostics();
    visit("empty", GuestRange { base: BASE, len: 0 }, &|e| none.adopt_guest_sync::<On, true>(e, &arena, GuestRange { base: BASE, len: 0 }));

    // No surface meets the range: the arena's bytes are the memory's.
    visit("unmet", layer, &|e| none.adopt_guest_sync::<On, true>(e, &arena, layer));

    // A surface meets it and the arena's bytes are the newest.
    let mut current = held((0, 0), false, false);
    visit("current", layer, &|e| current.adopt_guest_sync::<On, true>(e, &arena, layer));
    current.active.surfaces.clear();

    // The image's bytes are the newest: one layer owed.
    let mut owed = held((0, 0), true, true);
    visit("owed", layer, &|e| owed.adopt_guest_sync::<On, true>(e, &arena, layer));
    owed.active.surfaces.clear();

    // The layer's bytes cannot be given exactly.
    let mut refused = held((5, 4), true, false);
    visit("layer_refused", layer, &|e| refused.adopt_guest_sync::<On, true>(e, &arena, layer));
    refused.active.surfaces.clear();

    // The save names GPU-image memory inside the range that no surface of the store covers.
    let hole = OneRun { base: BASE, bytes: vec![0; len as usize], save_holes: vec![(GuestRange { base: BASE + 8, len: 64 }, "target_dcc".to_string())] };
    visit("range_refused", layer, &|e| none.adopt_guest_sync::<On, true>(e, &hole, layer));
}
