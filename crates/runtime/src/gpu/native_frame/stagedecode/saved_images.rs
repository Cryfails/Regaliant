//! Saved T# evidence. Read the guest program and the descriptor words its
//! scalar provenance names, independently of translation and device offers.

use super::*;
use crate::gpu::native_frame::{
    issue::{arena::RangeSet, sched::SavedRegistry}, ranges::RecordedBindings, regs::Space,
};
use rdna::analysis::{Prov, Ptr};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_frame) enum SavedImageGap {
    ShWord(u32),
    StageSelect,
    LegacyStages(u32),
    Program(u64, &'static str),
    Plan(u64),
    ShortDescriptor(u64),
    Table(Option<u64>, &'static str),
    TableBytes(u64, u64),
    Word(usize, Option<u64>, &'static str),
}

pub(in crate::gpu::native_frame) struct SavedImages {
    programs: NativeStages,
    plans: HashMap<(u64, u16, u16), Option<SavedPlan>>,
}

struct SavedPlan {
    plan: Plan,
    forms: Vec<DescriptorForm>,
}

#[derive(Clone, Default)]
struct DescriptorForm {
    short_pc: Option<u32>,
    long: bool,
}

impl SavedPlan {
    fn analyze(code: &[rdna::Inst], count: u16, base: u16) -> Option<Self> {
        if !closed_prefix(code) {
            return None;
        }
        let plan = rdna::analysis::analyze_native(code, count, base, &Default::default());
        let mut forms = vec![DescriptorForm::default(); plan.resources.len()];
        for inst in code.iter().filter(|inst| inst.enc == rdna::Enc::Mimg) {
            let Some(&(binding, _)) = plan.inst_res.get(&inst.pc) else { continue };
            // RDNA2 ISA Tables 41 and 100: R128 (word 0 bit 15) selects
            // four SGPRs. Adjacent scalar words are not T# words 4 to 7.
            if inst.w0 & (1 << 15) != 0 {
                forms[binding].short_pc.get_or_insert(inst.pc);
            } else {
                forms[binding].long = true;
            }
        }
        Some(Self { plan, forms })
    }
}

impl SavedImages {
    pub(in crate::gpu::native_frame) fn new(registry: Arc<SavedRegistry>) -> Self {
        Self::with_programs(NativeStages::on_saved(false, DeviceFacts::default(), registry))
    }

    fn with_programs(programs: NativeStages) -> Self {
        Self { programs, plans: HashMap::new() }
    }

    pub(in crate::gpu::native_frame) fn read(
        &mut self,
        stage: StageKind,
        regs: &Regs,
        mem: &StageMem<'_>,
        covered: &RangeSet,
        mut observe: impl FnMut(usize, usize, Result<Tsharp, SavedImageGap>),
    ) -> Result<(), SavedImageGap> {
        // These are the stage's guest SH inputs cited in stagedecode.rs
        // (RDNA2 ISA 3.12.2 and AMD gc_10_3_0 register headers).
        let mut legacy = None;
        let (pgm, rsrc2, data, base) = match stage {
            // (A tessellation evaluation stage is the same NGG ES program of the draw's registers.)
            StageKind::Vertex | StageKind::TessEval => {
                // AMD gfx103.json VGT_SHADER_STAGES_EN selects the guest
                // register bank. Inactive ES/GS registers can hold old words.
                if !regs.proven_addr(VGT_SHADER_STAGES_EN) {
                    return Err(SavedImageGap::StageSelect);
                }
                let stages = regs.by_addr(VGT_SHADER_STAGES_EN);
                if stages & VGT_STAGES_PRIMGEN_EN == 0 {
                    return Err(SavedImageGap::LegacyStages(stages));
                }
                if stages & VGT_STAGES_LEGACY != 0 {
                    legacy = Some(SavedImageGap::LegacyStages(stages));
                }
                (ES_PGM_LO, GS_RSRC2, GS_USER_DATA, NGG_USER_BASE)
            }
            StageKind::Fragment => (PS_PGM_LO, PS_RSRC2, PS_USER_DATA, 0),
            // (A saved frame's stage roles are vertex, pixel and compute: the geometry program's mesh form is not one of them.)
            StageKind::MeshGs(_) => return Err(SavedImageGap::StageSelect),
            StageKind::Compute => (compute::REG_PGM_LO, compute::REG_RSRC2, compute::REG_USER_DATA, 0),
        };
        let sh_word = |reg| regs.proven(Space::Sh, reg).then(|| sh(regs, reg))
            .ok_or(SavedImageGap::ShWord(reg));
        let addr = program_addr(sh_word(pgm)?, sh_word(pgm + 1)?);
        if addr == 0 && stage != StageKind::Compute {
            return legacy.map_or(Ok(()), Err);
        }
        let rsrc = sh_word(rsrc2)?;
        let count = if stage == StageKind::Compute {
            let count = (rsrc >> 1) & 0x1f;
            if count > compute::MAX_USER_SGPRS {
                return Err(SavedImageGap::Program(addr, "dispatch_user_sgprs"));
            }
            count as u16
        } else {
            user_count(rsrc)
        };
        let code = self.programs.program(mem, addr)
            .map_err(|why| SavedImageGap::Program(addr, why.name))?;
        let plan = self.plans.entry((code.hash, count, base))
            .or_insert_with(|| SavedPlan::analyze(&code.insts, count, base))
            .as_ref().ok_or(SavedImageGap::Program(addr, "stage_code_leaves"))?;
        let mut words = [0u32; 32];
        let user = stage_user_words(regs, data, count, &plan.plan, &mut words);
        let guest = Guest {
            arena: mem.arena, stale: &Default::default(), unrun: None,
            blanket: false, log: None, sub: mem.sub, lax: None, watch: (),
        };
        read_descriptors(plan, user, addr, &guest, covered, |i| sh_word(user_register(data, u32::from(i), plan.plan.user_addr)), &mut observe);
        if !plan.plan.errors.is_empty() { return Err(SavedImageGap::Plan(addr)); }
        legacy.map_or(Ok(()), Err)
    }
}

fn prove_user(
    prov: &Prov,
    sh_word: &impl Fn(u16) -> Result<u32, SavedImageGap>,
) -> Result<(), SavedImageGap> {
    fn pointer(ptr: &Ptr, sh_word: &impl Fn(u16) -> Result<u32, SavedImageGap>) -> Result<(), SavedImageGap> {
        match ptr {
            Ptr::User(i) => { sh_word(*i)?; sh_word(*i + 1)?; Ok(()) }
            Ptr::Mem(ptr, _) => pointer(ptr, sh_word),
            Ptr::Buffer(words, _) => words.iter().try_for_each(|word| prove_user(word, sh_word)),
            Ptr::Pc(_) => Ok(()),
        }
    }
    match prov {
        Prov::User(i) => sh_word(*i).map(|_| ()),
        Prov::Mem(ptr, _) | Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => pointer(ptr, sh_word),
        Prov::Const(_) | Prov::Unknown | Prov::Table(..) => Ok(()),
    }
}

fn read_descriptors(
    saved: &SavedPlan,
    user: &[u32],
    addr: u64,
    guest: &Guest<'_>,
    covered: &RangeSet,
    sh_word: impl Fn(u16) -> Result<u32, SavedImageGap>,
    observe: &mut impl FnMut(usize, usize, Result<Tsharp, SavedImageGap>),
) {
    let plan = &saved.plan;
    let bindings = RecordedBindings::new(plan);
    let mut unknown_backing = None;
    for (binding, (resource, form)) in plan.resources.iter().zip(&saved.forms).enumerate() {
        if let Some(pc) = form.short_pc {
            observe(binding, 0, Err(SavedImageGap::ShortDescriptor(addr + u64::from(pc))));
        }
        if !form.long {
            continue;
        }
        match resource.kind {
            ResKind::Image => {
                // RDNA2 ISA Table 45 defines all eight T# dwords.
                let read = || {
                    let mut raw = [0; 8];
                    for (i, word) in raw.iter_mut().enumerate() {
                        let prov = resource.dwords.get(i)
                            .ok_or(SavedImageGap::Word(i, None, "saved_tsharp_provenance"))?;
                        prove_user(prov, &sh_word)?;
                        *word = match guest.chain_prov(prov, user, addr) {
                            Ok(Val::Known(word)) => word,
                            Ok(Val::Gpu(chain)) => {
                                return Err(SavedImageGap::Word(i, Some(chain.base), "saved_tsharp_gpu_writer_output"));
                            }
                            Err(why) => return Err(SavedImageGap::Word(i, why.addr, why.verdict)),
                        };
                    }
                    Ok(Tsharp::decode(&raw))
                };
                observe(binding, 0, read());
            }
            ResKind::ImageTable => {
                let source = (|| {
                    resource.dwords.iter().try_for_each(|prov| prove_user(prov, &sh_word))?;
                    // Only pointer tables can borrow a byte extent from a
                    // separate V#. Those provenance words must also be known.
                    let backing = if resource.dwords.len() == 2 {
                        *unknown_backing.get_or_insert_with(|| plan.resources.iter()
                            .filter(|r| matches!(r.kind, ResKind::Buffer | ResKind::ImageTable) && r.dwords.len() == 4)
                            .flat_map(|r| &r.dwords)
                            .find_map(|prov| prove_user(prov, &sh_word).err()))
                    } else { None };
                    let source = compute::saved_table_source(guest, plan, binding, &bindings, user, addr, backing.is_none())
                        .map_err(|why| {
                            if resource.proven_extent.is_none() && why.verdict == compute::refusal::IMAGE_TABLE_EXTENT {
                                if let Some(word) = backing { return word; }
                            }
                            SavedImageGap::Table(why.addr, why.verdict)
                        })?;
                    let base = source.saved_base()
                        .ok_or(SavedImageGap::Table(Some(source.base), "saved_tsharp_table_gpu_pointer"))?;
                    Ok((base, source.entries))
                })();
                match source {
                    Ok((base, entries)) => {
                        read_table(guest, covered, base, entries, |slot, result| observe(binding, slot, result));
                    }
                    Err(why) => observe(binding, 0, Err(why)),
                }
            }
            _ => {}
        }
    }
}

fn read_table(
    guest: &Guest<'_>, covered: &RangeSet, base: u64, entries: u64,
    mut observe: impl FnMut(usize, Result<Tsharp, SavedImageGap>),
) {
    // TableSource proved the range. Visit only slots that could be in the
    // save, regardless of the translator's table size or device limits.
    // The union of complete slots in saved spans and the gaps covers every
    // table slot. Guest::word still proves each selected dword and version.
    let mut next = 0;
    for (start, end) in covered.pieces(base, base + 32 * entries) {
        let first = (start - base).div_ceil(32);
        let last = (end - base) / 32;
        if first >= last {
            continue;
        }
        if next < first {
            observe(next as usize, Err(SavedImageGap::TableBytes(base + 32 * next, base + 32 * first)));
        }
        for slot in first..last {
            let entry = base + 32 * slot;
            let read = || {
                let mut raw = [0; 8];
                for (i, word) in raw.iter_mut().enumerate() {
                    let at = entry + 4 * i as u64;
                    *word = guest.word(at)
                        .map_err(|why| SavedImageGap::Word(i, Some(at), why.verdict))?;
                }
                Ok(Tsharp::decode(&raw))
            };
            observe(slot as usize, read());
        }
        next = last;
    }
    if next < entries {
        observe(next as usize, Err(SavedImageGap::TableBytes(base + 32 * next, base + 32 * entries)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{census::NoSurfaces, issue::seam::BufRef};

    const CODE: u64 = crate::mem::GUEST_BASE;
    const TABLE: u64 = CODE + 0x10000;

    struct Program(usize);
    impl ProgramRegistry for Program {
        fn epoch(&self) -> u64 { 0 }
        fn lookup(&self, _: u64) -> Lookup { Lookup::Registered { number: 1, size: self.0 } }
    }

    struct Bytes(Vec<(u64, Vec<u8>)>);
    impl Arena for Bytes {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("no_device") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            let bytes = self.0.iter().find_map(|(start, bytes)| {
                let offset = range.base.checked_sub(*start)? as usize;
                bytes.get(offset..offset.checked_add(out.len())?)
            }).ok_or("fixture_bytes_missing")?;
            out.copy_from_slice(bytes);
            Ok(())
        }
    }

    #[test]
    fn saved_planes_table_keeps_guest_bytes_beyond_the_stage_limit() {
        let op = |table: &[(u16, &str)], name| u32::from(table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0);
        let sop2 = |name, b: u32| (2 << 30) | (op(rdna::tables::SOP2, name) << 23) | (2 << 16) | (b << 8) | 2;
        let image_load = (0x3c << 26) | (op(rdna::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        // s_min_u32; s_lshl_b32; s_load_dwordx8; s_waitcnt; image_load; s_endpgm.
        let last = rdna::translate::IMAGE_TABLE_MAX;
        let code = [sop2("s_min_u32", 255), last, sop2("s_lshl_b32", 133), 0xf40c_0200,
            0x0400_0000, 0xbf8c_c07f, image_load, (4 << 8) | (2 << 16), 0xbf81_0000];
        let mut regs = Regs::new();
        for (reg, word) in [(PS_PGM_LO, (CODE >> 8) as u32), (PS_PGM_LO + 1, (CODE >> 40) as u32),
            (PS_RSRC2, 4 << 1), (PS_USER_DATA, TABLE as u32), (PS_USER_DATA + 1, (TABLE >> 32) as u32),
            (PS_USER_DATA + 2, 0)] {
            assert!(regs.set(Space::Sh, reg, word));
        }
        regs.unprove_range(Space::Sh, PS_USER_DATA + 3, 1);
        let end_slot = TABLE + 32 * u64::from(last);
        let t = [0x10_0000u32, 1 << 20, 0, 9 << 28, 0, 0, 0, 0];
        let mut covered = RangeSet::default();
        covered.add(end_slot, end_slot + 32);
        assert!(compute::table_entries(true, false, Some(32 * (u64::from(last) + 1))).is_err());
        for short in [false, true] {
            let mut words = code;
            words[6] |= u32::from(short) << 15;
            let bytes = Bytes(vec![(CODE, words.iter().flat_map(|w| w.to_le_bytes()).collect()),
                (end_slot, t.iter().flat_map(|w| w.to_le_bytes()).collect())]);
            let mem = StageMem { arena: &bytes, images: &NoSurfaces, sub: None, shaders: None };
            let registry = Arc::new(Program(4 * words.len()));
            let mut images = SavedImages::with_programs(NativeStages::with_registry(false, DeviceFacts::default(), registry));
            let mut evidence = Vec::new();
            images.read(StageKind::Fragment, &regs, &mem, &covered, |_, slot, item| {
                evidence.push((slot, item.map(|t| t.raw)));
            }).unwrap();
            if short {
                assert_eq!(evidence, [(0, Err(SavedImageGap::ShortDescriptor(CODE + 6 * 4)))]);
            } else {
                assert_eq!(evidence, [(0, Err(SavedImageGap::TableBytes(TABLE, end_slot))), (last as usize, Ok(t))]);
            }
        }
    }
}
