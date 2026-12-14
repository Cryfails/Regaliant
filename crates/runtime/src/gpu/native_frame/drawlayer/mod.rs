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
//! The feed (unit FW, owner G488): each draw hit's record is also kept as this thread's pending record (`feed::pend`). The title's AGC
//! draw import that follows writes its packet and calls `feed::bind`, which joins the record to the packet's address (command buffer,
//! guard and arguments must be the record's, else the mismatch is counted by name). The draw lane decodes the packet and `feed::take`s
//! its record. A draw whose registers the stream left unproven is answered from the record's fields where a field states the register
//! (`answer`); the rest stays refused by name. One more line per flip, `NFRAME LIVE drawlayer feed flip=<n> bound=<n> ...
//! answered=<name=n,...> unanswered=<name(reason)=n,...>`, reads the join and the answers. Trampoline space: the loader gives the main
//! module the native pass's 256 KiB when `DS_LIVE_DRAWLAYER=1` (96 hooks at about 691 bytes do not fit the small space).
//!
//! Every site the title has (unit F2, on top of the encoder layer hooks above):
//!
//! * the other 13 title draw sites: the rectangle helper's draw `+913c7d`, the indirect families, fur, virtual geometry,
//!   particles, decals and the SDK toolkit draws `+1d21659` and `+1d25029` are hooked at their call of the draw guard
//!   (`HookReplay::TailCall`: the title's own return address, no guest stack, no guest call), with the guard's argument
//!   registers; the toolkit functions' entries and the command buffer level setters (indirect argument address, index
//!   address, count and size, instances) are hooked so the record has what the guard does not take;
//! * the alternate viewport `+913f10`, the scissor override `+992fdf`, the clip stack `+ddb750`/`+ddb990` with the
//!   template's top bits, the clear `+9133f0` (a clear record per call), the raster and depth constructors `+902357` and
//!   `+90245b`, the stencil override `+a579f0` and the target bounds `+912040`;
//! * all 20 renderer sampler slots and the 25 other sampler constructor stores (45 call sites of `+902550`).
//!
//! Unit F3 closes the narrow items of F2: every value the title passes its own draw layer functions is recorded at the
//! moment the title passes it, stack arguments included. The toolkit entry `+1d24b00` and the depth constructor read
//! their stack slots through the trampoline's saved `rsp`; the raster and depth constructors keep their inputs in one
//! process wide table (`presets`) keyed by what the setter is later given (the depth output address, the raster preset's
//! whole content, found by pairing the constructor's entry and return hooks); the scissor template is read again at every
//! hook that records its top bits; the alternate viewport keeps its extent word raw beside the extent the title makes of it.
//!
//! The groups install in this order: encoder, material, loader, draws, state, samplers, tables. A group is all or
//! nothing, and the log line `NFRAME LIVE drawlayer install` carries the trampoline space left after each, so a group the
//! arena cannot hold is named, never silently dropped. The flip line gains a second line, `NFRAME LIVE drawlayer sites`,
//! with the hits of every site. Cost: one relaxed counter add per hook hit plus the hook's own work (see `handlers`).

pub(crate) mod answer;
pub(crate) mod feed;
pub(crate) mod handlers;
pub(crate) mod pairs;
mod presets;
mod rings;
mod sites;
pub(crate) mod state;
#[cfg(test)]
mod feed_tests;
#[cfg(test)]
mod pairs_tests;
#[cfg(test)]
mod second_data_tests;
#[cfg(test)]
mod third_tests;
#[cfg(test)]
mod second_tests;
#[cfg(test)]
mod tests;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(crate) use rings::{
    drain_clears, drain_descriptor_copies, drain_draws, samplers, ClearRecord, DescriptorCopy, SamplerWords,
};
pub(crate) use state::{DrawKind, DrawRecord, State};

use sites::{Group, Refused};

/// The draw layer is the route (owner G171, G488): on wherever the native frame is selected. `DS_LIVE_DRAWLAYER=0` turns it off for a
/// comparison boot only; `=1` asks for it explicitly.
pub(crate) fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS_LIVE_DRAWLAYER").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => crate::gpu::native_frame::selected(),
    })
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
    groups: [Result<(), Refused>; sites::GROUPS.len()],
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
        .map(|(index, site)| crate::patch::GatedHook {
            rva: site.rva,
            len: site.len,
            handler: if site.xmm == 0 {
                crate::patch::GatedHandler::Registers(handlers::hit)
            } else {
                // The clear and the raster constructor read `xmm` lanes the trampoline copies out on request.
                crate::patch::GatedHandler::Arguments {
                    call: handlers::hit_with_vectors, xmm: site.xmm, xmm_gate: 1, timing_mask: 0,
                }
            },
            // The site's index in `SITES` (the first part's hooks keep `Hook as u32`, which is the same number).
            arg: index as u32,
            gate: Some((handlers::gate_address(), 1)),
            timing: None,
        })
        .collect()
}

/// How the patcher takes the span at `rva`.
fn replay_of(rva: u64) -> crate::patch::HookReplay {
    match sites::SITES.iter().find(|site| site.rva == rva).map(|site| site.replay) {
        Some(sites::Replay::CallSite) => crate::patch::HookReplay::TailCall { prefix: 0 },
        _ => crate::patch::HookReplay::Plain,
    }
}

/// Installs the groups the plan admits. A refused or failed group is named and leaves the others alone.
pub(crate) fn install(p: &mut crate::patch::Patcher<'_>, ranges: &[(u64, u64)], plan: Plan) {
    handlers::TITLE_BASE.store(p.base, Relaxed);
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
                match p.hook_group_with_replay(ranges, &specs, replay_of) {
                    Ok(()) => {
                        INSTALLED.fetch_or(1 << index, Relaxed);
                        let (used, free) = p.arena_usage();
                        crate::info!(
                            "NFRAME LIVE drawlayer install group={} status=installed hooks={} arena_used={used} arena_free={free}",
                            group.name(), specs.len()
                        );
                    }
                    Err((rva, reason)) => {
                        let (used, free) = p.arena_usage();
                        crate::warn!(
                            "NFRAME LIVE drawlayer install group={} status=failed rva={rva:#x} reason=\"{reason}\" arena_used={used} arena_free={free}",
                            group.name()
                        );
                    }
                }
            }
        }
    }
    // Any group the plan admitted opens the gate: a group that failed leaves the others running.
    if INSTALLED.load(Relaxed) != 0 {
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
