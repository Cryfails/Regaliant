//! Whole storage volumes. The grid is computed once before any branch. Keep
//! only programs that preserve all three coordinates and reach each output
//! unconditionally. A 3D cell has one layer, never one layer per Z slice.
use super::{Bound, GuestRange, Launch, Plan, Tsharp, tr, vk};
use crate::gpu::native_frame::{images, storeproof};
use rdna::analysis::ResKind;
use rdna::{Enc, Ext, Inst};

#[derive(Debug)]
pub(super) struct Proof {
    local: [u32; 3],
    zero_word: Option<usize>,
    outputs: u64,
}

// The unsigned comparison has to be false for *any* left operand if
// its right operand is zero. Accept only a single, unmodified scalar
// load before the first branch. Use the translated load's actual offset.
fn zero_guard(code: &[Inst], plan: &Plan) -> Option<usize> {
    let (cmp, before) = code.split_last()?;
    if cmp.name()? != "s_cmp_lt_u32" || cmp.ssrc1() >= rdna::OP_VCC_LO {
        return None;
    }
    let s = cmp.ssrc1();
    for i in before.iter().rev() {
        let name = i.name()?;
        if name == "s_waitcnt" {
            continue;
        }
        if i.enc != Enc::Smem || !name.starts_with("s_load_dword") {
            return None;
        }
        if s < i.sdst() || usize::from(s - i.sdst()) >= storeproof::smem_width(name) {
            continue;
        }
        let k = *plan.inst_load.get(&i.pc)?;
        return (name == "s_load_dword" && plan.loads.get(k)?.dwords == 1).then(|| tr::load_offsets(plan)[k] as usize);
    }
    None
}

// A first-instruction guard keeps non-volume shaders off this path.
// No program or dispatch identity participates in this proof.
pub(super) fn prove(code: &[Inst], plan: &Plan, rsrc2: u32) -> Option<Proof> {
    if rsrc2 >> 7 & 7 != 7
        || rsrc2 >> 11 & 3 != 2
        || plan.resources.len() > 16
        || !plan.resources.iter().any(|r| r.kind == ResKind::Image && r.written)
        || !plan.errors.is_empty()
        || !code.last()?.is_endpgm()
        || code.len() >= tr::loop_limit() as usize
    {
        return None;
    }
    let user = ((rsrc2 >> 1) & 31) as u16;
    let mut local = [0; 3];
    let mut grid = [0; 3];
    let mut n = code.iter().take_while(|i| i.name() == Some("s_inst_prefetch")).count();
    for axis in 0..3 {
        let i = code.get(n)?;
        if i.enc != Enc::Vop3
            || i.name()? != "v_lshl_add_u32"
            || i.ext != Ext::None
            || i.vop3_abs() | i.vop3_neg() | i.vop3_omod() | i.vop3_opsel() != 0
            || i.vop3_clamp()
            || i.src(0) != user + axis as u16
            || i.src(2) != rdna::OP_VGPR0 + axis as u16
            || !(128..=143).contains(&i.src(1))
            || i.vdst() < 3
            || grid[..axis].contains(&i.vdst())
        {
            return None;
        }
        local[axis] = 1u32 << (i.src(1) - 128);
        grid[axis] = i.vdst();
        n += 1;
    }
    let mut outputs = 0u64;
    let mut zero_word = None;
    // In a forward-only flow, every path must visit an instruction if
    // no earlier jump spans it. Inspect both arms for coordinate writes.
    // An EXEC restore counts only if every path visits the restore too.
    let mut join = 0;
    let mut full = true;
    while n + 1 < code.len() {
        let i = &code[n];
        let name = i.base_name()?;
        match (i.enc, name) {
            (Enc::Sopp, "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execz") => {
                let target = i.branch_target()?;
                if target <= i.pc {
                    return None;
                }
                let end = code.binary_search_by_key(&target, |j| j.pc).ok()?;
                // A loop with an unknown trip count could exhaust the
                // translator's watchdog. Bypass its body only when the
                // uploaded comparison operand proves zero iterations.
                if join == 0
                    && zero_word.is_none()
                    && name == "s_cbranch_scc0"
                    && end > n + 1
                    && code[end - 1].name()? == "s_branch"
                    && code[end - 1].branch_target()?
                        == code[..n - 1].iter().rev().take_while(|j| j.name() == Some("s_waitcnt")).last().unwrap_or(&code[n - 1]).pc
                {
                    zero_word = Some(zero_guard(&code[..n], plan)?);
                    n = end;
                    continue;
                }
                join = join.max(target);
            }
            (Enc::Sopp, "s_waitcnt" | "s_nop") | (Enc::Sopc, _) => {}
            (Enc::Smem, _)
                if (name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword"))
                    && usize::from(i.sdst()) + storeproof::smem_width(name) <= 108 => {}
            (Enc::Sop1, "s_mov_b32") if i.sdst() < rdna::OP_VCC_LO => {}
            (Enc::Sop1, "s_mov_b64") if i.sdst() == rdna::OP_EXEC_LO && i.ssrc0() == 193 => {
                if i.pc >= join {
                    full = true;
                }
            }
            (Enc::Vopc, _) if i.ext == Ext::None => {
                if name.starts_with("v_cmpx_") {
                    full = false;
                }
            }
            (
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3,
                "v_mov_b32" | "v_add_u32" | "v_add_nc_u32" | "v_cndmask_b32" | "v_cvt_f32_i32" | "v_mul_f32" | "v_mad_f32" | "v_mac_f32"
                | "v_madak_f32" | "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_exp_f32" | "v_min3_f32",
            )
            | (Enc::Mimg, "image_load" | "image_sample_lz") => {
                let start = usize::from(i.vdst());
                let end = start + storeproof::vgprs_written(i, name);
                if grid.iter().any(|&r| (start..end).contains(&usize::from(r))) {
                    return None;
                }
            }
            (Enc::Mimg, "image_store") => {
                let &(res, None) = plan.inst_res.get(&i.pc)? else {
                    return None;
                };
                let r = plan.resources.get(res)?;
                if !full
                    || i.pc < join
                    || i.mimg_dim() != 2
                    || i.mimg_a16()
                    || i.mimg_dmask() != 15
                    || i.w0 & (3 << 16) != 0
                    || r.kind != ResKind::Image
                    || !r.written
                    || r.read
                    || r.atomic
                    || outputs & (1 << res) != 0
                    || (0..3).any(|a| i.mimg_addr_vgpr(a) != u32::from(grid[a as usize]))
                {
                    return None;
                }
                outputs |= 1 << res;
            }
            _ => return None,
        }
        n += 1;
    }
    (outputs != 0 && plan.resources.iter().enumerate().all(|(k, r)| r.written == (outputs & (1 << k) != 0))).then_some(Proof {
        local,
        zero_word,
        outputs,
    })
}

fn disjoint(a: GuestRange, b: GuestRange) -> bool {
    a.base.checked_add(a.len).zip(b.base.checked_add(b.len)).is_some_and(|(end_a, end_b)| end_a <= b.base || end_b <= a.base)
}

impl Proof {
    fn extent(&self, launch: Launch, local: [u32; 3], whole: bool, block: &[u32]) -> Option<[u32; 3]> {
        let Launch::Direct(g) = launch else {
            return None;
        };
        if !whole || local != self.local || g.contains(&0) || self.zero_word.is_some_and(|k| block.get(k) != Some(&0)) {
            return None;
        }
        Some([g[0].checked_mul(local[0])?, g[1].checked_mul(local[1])?, g[2].checked_mul(local[2])?])
    }

    #[inline(never)]
    pub(super) fn covers(&self, launch: Launch, local: [u32; 3], whole: bool, block: &[u32], bound: &[Bound], plan: &Plan) -> bool {
        let Some(size) = self.extent(launch, local, whole, block) else {
            return false;
        };
        // All explicit inputs and outputs must be known. Reject aliases
        // in guest storage even where Vulkan issued different handles.
        if bound.len() != plan.resources.len() || bound.len() > 16 {
            return false;
        }
        let mut spans = [(GuestRange { base: 0, len: 0 }, false); 16];
        for (k, b) in bound.iter().enumerate() {
            let output = self.outputs & (1 << k) != 0;
            let range = match b {
                Bound::Sampler { res, .. } if *res == k && !output => continue,
                Bound::Buffer { res, placed, written: false, .. } if *res == k && !output => placed.range,
                Bound::Image { res, surface, words, written, .. } if *res == k && output == *written => {
                    let t = Tsharp::decode(words);
                    if t.base != surface.base
                        || images::is_unbound_base(t.base)
                        || surface.is_null()
                        || surface.view == vk::ImageView::null()
                        || surface.image == vk::Image::null()
                        || words[6] & images::DCC_ENABLE != 0
                        || !whole_view(&t)
                        || output && (!matches_volume(&t, size, surface.extent) || surface.aspect != vk::ImageAspectFlags::COLOR)
                        || bound[..k].iter().any(|prior| {
                            matches!(prior, Bound::Image { surface: other, written, .. }
                            if (*written || output) && other.image == surface.image)
                        })
                    {
                        return false;
                    }
                    let Ok(bytes) = images::texture_bytes(words) else {
                        return false;
                    };
                    bytes
                }
                _ => return false,
            };
            if range.len == 0 || spans[..k].iter().any(|&(other, w)| other.len != 0 && (output || w) && !disjoint(other, range)) {
                return false;
            }
            spans[k] = (range, output);
        }
        true
    }
}

fn whole_view(t: &Tsharp) -> bool {
    t.ty == 10 && t.base_array == 0 && t.base_level == 0 && t.last_level == 0 && t.max_mip == 0
}

fn matches_volume(t: &Tsharp, size: [u32; 3], extent: vk::Extent3D) -> bool {
    [t.width, t.height, t.depth] == size && [extent.width, extent.height, extent.depth] == size
}

#[cfg(test)]
mod tests {
    use super::*;

    const RSRC2: u32 = (8 << 1) | (7 << 7) | (2 << 11);
    fn program(body: &[u32]) -> Vec<u32> {
        let mut w = Vec::new();
        for axis in 0..3 {
            w.extend([0xd7460004 + axis, (8 + axis) | (130 << 9) | ((256 + axis) << 18)]);
        }
        w.extend_from_slice(body);
        w.extend([0xf0200f10, 0x00000804, 0xbf810000]);
        w
    }
    fn check(w: &[u32]) -> Option<Proof> {
        let code = rdna::decode_native_program(w).ok()?;
        let plan = rdna::analysis::analyze_native(&code, 8, 0, &rdna::analysis::Seeds::of_launch([4; 3], RSRC2));
        prove(&code, &plan, RSRC2)
    }
    #[test]
    fn volume_grid_requires_exact_xyz_and_whole_direct_launch() {
        let w = program(&[]);
        let p = check(&w).unwrap();
        let good = Launch::Direct([8, 4, 8]);
        assert_eq!(p.extent(good, [4; 3], true, &[]), Some([32, 16, 32]));
        assert_eq!(p.extent(good, [4; 3], false, &[]), None);
        assert_eq!(p.extent(good, [4, 4, 2], true, &[]), None);
        assert_eq!(p.extent(Launch::Direct([8, 4, 0]), [4; 3], true, &[]), None);
        assert_eq!(p.extent(Launch::Direct([8, 4, u32::MAX]), [4; 3], true, &[]), None);
        assert_eq!(p.extent(Launch::Base { start: [0, 0, 1], count: [8, 4, 8] }, [4; 3], true, &[]), None);
        assert_eq!(p.extent(Launch::Indirect { buffer: vk::Buffer::null(), offset: 0, word: 0 }, [4; 3], true, &[]), None);
        for (k, mask) in [(5, 1 << 18), (4, 1), (6, 1 << 8), (6, 3 << 3), (7, 1 << 30)] {
            let mut bad = w.clone();
            bad[k] ^= mask;
            assert!(check(&bad).is_none(), "{k} {mask:x}");
        }
    }

    #[test]
    fn volume_grid_requires_reconvergence_and_untouched_coordinates() {
        let mask = 0x7d261280;
        let restore = 0xbefe04c1;
        assert!(check(&program(&[mask, 0xbf880001, 0xbf800000, restore])).is_some());
        for body in [&[mask][..], &[mask, 0xbf880001, restore], &[0xbf840002], &[0x7e0c0280], &[0xbf82ffff]] {
            assert!(check(&program(body)).is_none(), "{body:x?}");
        }
    }

    #[test]
    fn volume_grid_rejects_short_views_and_overlaps() {
        let w = [0x1000, 0xc4700000, 0x3c007, 0xa0900fac, 31, 0x700000, 0, 0];
        let t = Tsharp::decode(&w);
        let e = vk::Extent3D { width: 32, height: 16, depth: 32 };
        assert!(whole_view(&t) && matches_volume(&t, [32, 16, 32], e));
        for size in [[32, 16, 28], [28, 16, 32], [32, 12, 32], [36, 16, 32]] {
            assert!(!matches_volume(&t, size, e));
        }
        assert!(!matches_volume(&t, [32, 16, 32], vk::Extent3D { depth: 16, ..e }));
        for (idx, mask) in [(3, 3 << 28), (3, 1 << 12), (3, 1 << 16), (4, 1 << 16), (5, 1 << 4)] {
            let mut bad = w;
            bad[idx] ^= mask;
            assert!(!whole_view(&Tsharp::decode(&bad)));
        }
        let a = GuestRange { base: 4096, len: 8192 };
        assert!(disjoint(a, GuestRange { base: 12288, len: 64 }));
        assert!(!disjoint(a, GuestRange { base: 12287, len: 64 }));
        assert!(!disjoint(a, a));
        assert!(!disjoint(a, GuestRange { base: u64::MAX, len: 64 }));
    }

    #[test]
    fn volume_grid_loop_needs_the_exact_uploaded_zero() {
        // s_load_dword s12, s[0:1], 0; wait; cmp_lt_u32 0,s12;
        // cbranch_scc0 to store, otherwise repeat the comparison.
        let w = program(&[0xf4000300, 0xfa000000, 0xbf8cc07f, 0xbf0a0c80, 0xbf840001, 0xbf82fffc]);
        let p = check(&w).unwrap();
        let mut block = vec![0; tr::SGPR_DATA_USER as usize + 1];
        let launch = Launch::Direct([8, 4, 8]);
        assert_eq!(p.zero_word, Some(tr::SGPR_DATA_USER as usize));
        assert_eq!(p.extent(launch, [4; 3], true, &block), Some([32, 16, 32]));
        block[tr::SGPR_DATA_USER as usize] = 1;
        assert_eq!(p.extent(launch, [4; 3], true, &block), None);
        assert_eq!(p.extent(launch, [4; 3], true, &[]), None);
    }

    #[test]
    fn volume_grid_two_outputs_need_distinct_complete_bindings() {
        use super::super::Surface;
        use ash::vk::Handle;
        let mut words = program(&[]);
        for k in [1, 3, 5] {
            words[k] += 8;
        }
        words.pop();
        words.extend([0xf0200f10, 0x00020804, 0xbf810000]);
        let code = rdna::decode_native_program(&words).unwrap();
        let rsrc2 = RSRC2 + 16;
        let plan = rdna::analysis::analyze_native(&code, 16, 0, &rdna::analysis::Seeds::of_launch([4; 3], rsrc2));
        let p = prove(&code, &plan, rsrc2).unwrap();
        assert_eq!(p.outputs, 3);
        let image = |res: usize, base: u32, handle: u64| {
            let words = [base, 0xc4700000, 0x3c007, 0xa0900fac, 31, 0x700000, 0, 0];
            let surface = Surface {
                base: u64::from(base) << 8,
                image: vk::Image::from_raw(handle),
                view: vk::ImageView::from_raw(handle),
                format: vk::Format::R16G16B16A16_SFLOAT,
                extent: vk::Extent3D { width: 32, height: 16, depth: 32 },
                aspect: vk::ImageAspectFlags::COLOR,
                image_aspect: vk::ImageAspectFlags::COLOR,
            };
            Bound::Image { res, binding: res as u32, surface, written: true, words, runtime_word: None }
        };
        let accepted = |other, groups| p.covers(Launch::Direct(groups), [4; 3], true, &[], &[image(0, 0x10000, 1), other], &plan);
        assert!(accepted(image(1, 0x20000, 2), [8, 4, 8]));
        assert!(!accepted(image(1, 0x20000, 2), [8, 4, 7]));
        assert!(!accepted(image(0, 0x20000, 2), [8, 4, 8]));
        assert!(!accepted(image(1, 0x10001, 2), [8, 4, 8]));
        assert!(!accepted(image(1, 0x20000, 1), [8, 4, 8]));
    }
}
