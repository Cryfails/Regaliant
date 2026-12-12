//! Offline count of the draws that each case of the FORCE_DST_ALPHA_1 fold (covcb2b3) concerns (test side, CPU only, no game, no GPU, no replay).
//!
//! `fold_case_count` walks every frame of the saves named by `DS_FOLDSCAN_SAVES` (folders separated by `;`) with the native reader (the census's
//! walk over the file host, as `regvalid_scan.rs` does) and at every draw reads the context registers the draw state reads: for each colour slot
//! with a surface, a blending, non-bypassed equation and CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1, the fold plan (`tables::force_dst_alpha_fold`). The
//! pixel stage's exported slots are not known to this walk: a slot counts as exported when its SPI_SHADER_COL_FORMAT nibble and its CB_SHADER_MASK
//! nibble are non-zero (the compiler sets both for an exported slot). The text (`DS_FOLDSCAN_OUT`) is tab separated `save frame what name count`.
//!
//! Cost: nothing in a frame path; a few register reads per draw in this test.

use crate::gpu::native_frame::census::MirrorHost;
use crate::gpu::native_frame::effects::{Host, LabelBook};
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::targets::ctx;
use crate::gpu::native_frame::trace;
use crate::gpu::native_pass::tables;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

type Counts = BTreeMap<(&'static str, String), u64>;

struct Hook {
    counts: Arc<Mutex<Counts>>,
}

fn is_draw(opcode: u32) -> bool {
    matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI
        | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO)
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        if !is_draw(c.opcode) {
            return;
        }
        let regs = c.regs;
        let mut m = self.counts.lock();
        let mut add = |what: &'static str, name: &str| *m.entry((what, name.to_string())).or_insert(0) += 1;
        add("draws", "");
        let masks = ctx(regs, 0x28238) & ctx(regs, 0x2823C);
        let col_format = ctx(regs, 0x28714);
        let exported = |i: u32| (col_format >> (4 * i)) & 0xF != 0 && (ctx(regs, 0x2823C) >> (4 * i)) & 0xF != 0;
        let written = |i: u32| exported(i) && (masks >> (4 * i)) & 0xF != 0;
        let constants = [0x28414, 0x28418, 0x2841C, 0x28420].map(|a| ctx(regs, a));
        let mut forced = false;
        let mut fold_slots = 0u32;
        let others_written = (1..8).filter(|&i| written(i)).count();
        for i in 0..8u32 {
            let info = ctx(regs, 0x28C70 + 0x3C * i);
            let fmt = (info >> 2) & 0x1F;
            let attrib = ctx(regs, 0x28C74 + 0x3C * i);
            let control = ctx(regs, 0x28780 + 4 * i);
            // Sanity rows: the census would be empty if these registers were read wrongly.
            if fmt != 0 {
                add("slots_with_surface", "");
                if attrib & (1 << 17) != 0 {
                    add("slots_force_bit_any", "");
                }
                if control & (1 << 30) != 0 {
                    add("slots_blend_enabled", "");
                }
                if control & (1 << 30) != 0 && !crate::gpu::native_frame::targetstate::slot_bypasses_blend(info) {
                    add("slots_blend_not_bypassed", "");
                }
            }
            if fmt == 0 || control & (1 << 30) == 0 || crate::gpu::native_frame::targetstate::slot_bypasses_blend(info) || attrib & (1 << 17) == 0 {
                continue;
            }
            forced = true;
            add("slots_forced_blend", "");
            let Ok(format) = tables::color_format(fmt, (info >> 8) & 7, (info >> 11) & 3) else {
                add("slots_format_unmapped", "");
                continue;
            };
            let Ok(e) = tables::blend_equation(control) else {
                add("slots_equation_refused", "");
                continue;
            };
            let mask = ((masks >> (4 * i)) & 0xF) as u8;
            let exp = exported(i);
            let alpha_written = mask & 8 != 0;
            let exact = tables::force_dst_alpha_one(e, format, alpha_written).is_ok();
            // The new plan (`force_dst_alpha_fold`): refused here is a refusal that stays.
            if let Err(why) = tables::force_dst_alpha_fold(e, format, alpha_written, constants) {
                add("new_plan_refused", &format!("{why:?}"));
            }
            if !exp || mask == 0 {
                add("case1_slot_not_written", if !exp { "not_exported" } else { "target_mask_zero" });
                if !exact {
                    add("case1_slot_not_written_and_equation_not_exact", "");
                }
                continue;
            }
            if exact {
                add("slots_equation_exact", "");
                continue;
            }
            fold_slots += 1;
            add("slots_needing_fold", "");
            // The five cases covcb2b2 left refused, read off the equation (the factors after the destination alpha reads 1).
            use ash::vk::{BlendFactor as B, BlendOp as O};
            let second = |f: B| matches!(f, B::SRC1_COLOR | B::ONE_MINUS_SRC1_COLOR | B::SRC1_ALPHA | B::ONE_MINUS_SRC1_ALPHA);
            let source_alpha = |f: B| matches!(f, B::SRC_ALPHA | B::ONE_MINUS_SRC_ALPHA);
            let colour_blend = !matches!(e.color_op, O::MIN | O::MAX);
            let alpha_fold = alpha_written;
            let alpha_reads_second = alpha_fold && !matches!(e.alpha_op, O::MIN | O::MAX) && (second(e.src_alpha) || second(e.dst_alpha));
            let colour_reads_alpha = alpha_fold && colour_blend && (source_alpha(e.src_color) || source_alpha(e.dst_color));
            let colour_reads_second = colour_blend && (second(e.src_color) || second(e.dst_color));
            if alpha_reads_second {
                add("case2_alpha_factor_reads_second_source", "");
            }
            if colour_reads_alpha && colour_reads_second {
                add("case3_colour_factors_source_alpha_and_second_source", "");
            }
            if colour_reads_alpha {
                add("carry_wanted_by_the_old_rule", "");
                if i != 0 || others_written > 0 {
                    add("case5_carry_slot_after_first_or_beside_other_target", "");
                }
            }
            add("fold_factors", &format!("{:?}/{:?}/{:?}|{:?}/{:?}/{:?}", e.src_color, e.dst_color, e.color_op, e.src_alpha, e.dst_alpha, e.alpha_op));
        }
        if forced {
            add("draws_with_forced_blend_slot", "");
        }
        if fold_slots >= 2 {
            add("case4_two_slots_need_a_fold", "");
        }
        if fold_slots > 0 {
            add("draws_needing_a_fold", "");
        }
    }
}

fn scan_frame(dir: &Path, frame: usize, out: &mut String) -> Result<(), String> {
    use std::fmt::Write as _;
    let label = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let save = Arc::new(Save::open(dir)?);
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    host.reset(frame)?;
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let counts: Arc<Mutex<Counts>> = Arc::new(Mutex::new(Counts::new()));
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?.unwrap_or_default();
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in &records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, mirror.clone(), book.clone());
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook { counts: counts.clone() }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                h2.put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    for ((what, name), n) in counts.lock().iter() {
        let _ = writeln!(out, "{label}\t{frame}\t{what}\t{name}\t{n}");
    }
    Ok(())
}

/// Every frame of every save in `DS_FOLDSCAN_SAVES` (nothing when it is not set; reads the saves, minutes).
#[test]
fn fold_case_count() {
    let Ok(saves) = std::env::var("DS_FOLDSCAN_SAVES") else { return };
    let outp = std::env::var("DS_FOLDSCAN_OUT").expect("DS_FOLDSCAN_OUT");
    let mut out = String::new();
    for dir in saves.split(';').filter(|s| !s.is_empty()) {
        let frames = Save::open(Path::new(dir)).expect("open").meta.frames;
        for f in 0..frames {
            scan_frame(Path::new(dir), f, &mut out).unwrap_or_else(|e| panic!("{dir} frame {f}: {e}"));
        }
    }
    let tmp = format!("{outp}.new");
    std::fs::write(&tmp, out).expect("write");
    std::fs::rename(&tmp, &outp).expect("rename");
}
