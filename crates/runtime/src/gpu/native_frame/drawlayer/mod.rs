#![allow(dead_code)]
//! The draw layer's front end (step B, part 1): the game's own encoder-layer setters feed a record per draw.
//!
//! The title draws through an encoder layer above the AGC calls (`+914510` full-screen helper, `+914360` and
//! `+914430` indexed draws). Before each draw it sets the shader pair, the attachments, the viewport, blend, raster,
//! depth and the index buffer through setters of its own. This module hooks those setters and the draw wrappers
//! through the port's fingerprinted title hook mechanism (`patch::hook_group`, installed from `titlefix::apply`).
//! Each setter hit keeps the request in the state of its encoder. Each draw hit copies that state, with the draw's own
//! arguments, into a record in a per-thread ring. The values are read at the moment the title states them: no
//! packet is decoded, no writer is proven and no value is looked up later.
//!
//! Default off. With `DS_LIVE_DRAWLAYER=1` (and a live native frame boot) the hooks are installed and one line per flip
//! prints: `NFRAME LIVE drawlayer draws=<n> complete=<n> missing=<fields> flip=<n> dropped=<n>`, capped at
//! `rings::LINE_CAP` lines. With it unset no hook is installed and nothing here runs.
//!
//! The call the draw lane needs (build 2): once per flip, before it builds its draws,
//! `crate::gpu::native_frame::drawlayer::drain_draws(&mut records)` fills `records` with every `DrawRecord` the title
//! threads stated since the last call, oldest draw first (`DrawRecord::order`). A draw joins its record by the title
//! site that issued it (`DrawRecord::kind`: auto, offset, offset with instances), the count and the order of the
//! draws. `drain_descriptor_copies` and `samplers` give the material descriptors and the sampler words the same way.
//! `DrawRecord::topology` maps the title's primitive selector through the existing table.
//!
//! Hooks not built (not proven, or not in the title's encoder layer): the 13 other title draw sites (the rectangle
//! helper `+913bb0`, the indirect families, fur, virtual geometry, particles, decals and the toolkit full-screen
//! draws) are not hooked; the alternate viewport `+913f10`, the scissor override `+992fdf`, the clip stack and the
//! clear `+9133f0`; the raster and depth constructors (`+902357`, `+90245b`) and the stencil override `+a579f0`; the
//! other 19 sampler constructor stores. Their draws and state show as missing fields on the flip line.

pub(crate) mod handlers;
mod rings;
mod sites;
pub(crate) mod state;
#[cfg(test)]
mod tests;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(crate) use rings::{drain_descriptor_copies, drain_draws, samplers, DescriptorCopy, SamplerWords};
pub(crate) use state::{DrawKind, DrawRecord, State};

use sites::{Group, Refused};

/// `DS_LIVE_DRAWLAYER=1`.
pub(crate) fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LIVE_DRAWLAYER").as_deref() == Ok("1"))
}

/// Bit `i` set: group `sites::GROUPS[i]` is installed.
static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// Whether the encoder group (draws and state) is installed.
pub(crate) fn installed() -> bool {
    INSTALLED.load(Relaxed) & 1 != 0
}

/// What the image check found, group by group.
#[derive(Debug)]
pub(crate) struct Plan {
    groups: [Result<(), Refused>; 3],
}

impl Plan {
    pub(crate) fn refused(&self, group: Group) -> Option<&Refused> {
        let index = sites::GROUPS.iter().position(|&other| other == group)?;
        self.groups[index].as_ref().err()
    }
}

/// Checks every group against the title image (`reserved`: spans other units already hook).
pub(crate) fn plan(image: &[u8], reserved: &[(u64, usize)]) -> Plan {
    let read = |rva: u64, len: usize| -> Option<u64> {
        let at = rva as usize;
        image.get(at..at.checked_add(len)?).map(crate::titlefix::fnv1a)
    };
    plan_with(&read, reserved)
}

pub(crate) fn plan_with(read: &sites::ReadHash<'_>, reserved: &[(u64, usize)]) -> Plan {
    Plan { groups: sites::GROUPS.map(|group| sites::check_group(group, read, reserved)) }
}

fn hook_specs(group: Group) -> Vec<crate::patch::GatedHook> {
    sites::sites_of(group)
        .map(|site| crate::patch::GatedHook {
            rva: site.rva,
            len: site.len,
            handler: crate::patch::GatedHandler::Registers(handlers::hit),
            arg: site.hook as u32,
            gate: Some((handlers::gate_address(), 1)),
            timing: None,
        })
        .collect()
}

/// Installs the groups the plan admits. A refused or failed group is named and leaves the others alone.
pub(crate) fn install(p: &mut crate::patch::Patcher<'_>, ranges: &[(u64, u64)], plan: Plan) {
    for (index, group) in sites::GROUPS.into_iter().enumerate() {
        match &plan.groups[index] {
            Err(refused) => {
                crate::warn!(
                    "NFRAME LIVE drawlayer install group={} status=refused rva={:#x} reason=\"{}\"",
                    group.name(), refused.rva(), refused.text()
                );
            }
            Ok(()) => {
                let specs = hook_specs(group);
                match p.hook_group(ranges, &specs) {
                    Ok(()) => {
                        INSTALLED.fetch_or(1 << index, Relaxed);
                        crate::info!("NFRAME LIVE drawlayer install group={} status=installed hooks={}", group.name(), specs.len());
                    }
                    Err((rva, reason)) => {
                        crate::warn!(
                            "NFRAME LIVE drawlayer install group={} status=failed rva={rva:#x} reason=\"{reason}\"",
                            group.name()
                        );
                    }
                }
            }
        }
    }
    if installed() {
        handlers::GATE.store(1, Relaxed);
    }
}

/// The one call `titlefix::apply` makes. Nothing is installed unless `DS_LIVE_DRAWLAYER=1`, the native frame is selected, and
/// the native pass readers (which hook the same encoder functions) are not requested.
pub(crate) fn install_title(
    p: &mut crate::patch::Patcher<'_>, ranges: &[(u64, u64)], native_pass_boot: bool, reserved: &[(u64, usize)],
) {
    if !requested() {
        return;
    }
    if !crate::gpu::native_frame::selected() {
        crate::info!("NFRAME LIVE drawlayer install status=skipped reason=\"the native frame is not selected\"");
        return;
    }
    if native_pass_boot {
        crate::info!("NFRAME LIVE drawlayer install status=skipped reason=\"the native pass readers hook the same functions\"");
        return;
    }
    let plan = plan(p.image_view(), reserved);
    install(p, ranges, plan);
}
