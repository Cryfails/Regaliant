//! Straight-line compute exchanges in logical wave order.
//! Every invocation participates, including the tail's unoccupied lanes.

use super::{EmissionHook, Inst, R, StorageClass, T, Word, e, ok, spirv};

impl<H: EmissionHook> T<'_, H> {
    pub(super) fn workgroup_lane_fetch(
        &mut self,
        v: Word,
        lane: Word,
        requires_exec: bool,
    ) -> R<(Word, Word)> {
        let li = self
            .local_index
            .filter(|_| self.uniformity.is_uniform(self.cur_pc) && !self.lane_guard)
            .ok_or_else(|| format!("workgroup_lane_phase_unproven: {:#x}", self.cur_pc))?;
        let u = self.t.u32;
        let threads = self.spec.cs_local_size.into_iter().product::<u32>();
        let (source, mut live) = self.workgroup_lane_source(li, lane, threads)?;
        let meta_pointer = if requires_exec || self.work_item.is_some() {
            let data = match self.xchg_first {
                Some(data) => data,
                None => {
                    let len = self.u(threads);
                    let array = self.b.type_array(u, len);
                    let ptr = self.b.type_pointer(None, StorageClass::Workgroup, array);
                    let data = self.global_var(ptr, StorageClass::Workgroup);
                    self.xchg_first = Some(data);
                    data
                }
            };
            Some((self.b.type_pointer(None, StorageClass::Workgroup, u), data))
        } else {
            None
        };
        self.workgroup_barrier()?;
        let dst = self.workgroup_lane_slot(li)?;
        ok(self.b.store(dst, v, None, []))?;
        let zero = self.u(0);
        if let Some((ptr, data)) = meta_pointer {
            let valid = if requires_exec {
                self.active()?
            } else {
                self.work_item.unwrap()
            };
            let one = self.u(1);
            let valid = e(self.b.select(u, None, valid, one, zero))?;
            let dst = e(self.b.access_chain(ptr, None, data, [li]))?;
            ok(self.b.store(dst, valid, None, []))?;
        }
        self.workgroup_barrier()?;
        if let Some((ptr, data)) = meta_pointer {
            let src = e(self.b.access_chain(ptr, None, data, [source]))?;
            let valid = e(self.b.load(u, None, src, None, []))?;
            let valid = e(self.b.i_not_equal(self.t.bool_, None, valid, zero))?;
            live = e(self.b.logical_and(self.t.bool_, None, live, valid))?;
        }
        let src = self.workgroup_lane_slot(source)?;
        let result = e(self.b.load(u, None, src, None, []))?;
        let result = e(self.b.select(u, None, live, result, zero))?;
        Ok((result, live))
    }

    pub(super) fn workgroup_lane_read(&mut self, ins: &Inst, v: Word, lane: Word) -> R<Word> {
        let li = self
            .local_index
            .filter(|_| self.uniformity.is_uniform(ins.pc))
            .ok_or_else(|| {
                format!(
                    "workgroup_lane_phase_unproven: {:#x}: v_readlane_b32",
                    ins.pc
                )
            })?;
        let threads: u32 = self.spec.cs_local_size.into_iter().product();
        let u = self.t.u32;
        let undef = self.b.undef(u, None);
        // An existing invocation may be outside EXEC. Its VGPR is still
        // the source of readlane. A padded or missing invocation has no VGPR.
        let value = match self.work_item {
            Some(exists) => e(self.b.select(u, None, exists, v, undef))?,
            None => v,
        };
        self.workgroup_barrier()?;
        let dst = self.workgroup_lane_slot(li)?;
        ok(self.b.store(dst, value, None, []))?;
        self.workgroup_barrier()?;
        let (source, exists) = self.workgroup_lane_source(li, lane, threads)?;
        let src = self.workgroup_lane_slot(source)?;
        let result = e(self.b.load(u, None, src, None, []))?;
        e(self.b.select(u, None, exists, result, undef))
    }

    fn workgroup_lane_source(&mut self, li: Word, lane: Word, threads: u32) -> R<(Word, Word)> {
        let u = self.t.u32;
        let mask = if self.spec.wave64 { 63 } else { 31 };
        let base_mask = self.u(!mask);
        let lane_mask = self.u(mask);
        let base = e(self.b.bitwise_and(u, None, li, base_mask))?;
        let lane = e(self.b.bitwise_and(u, None, lane, lane_mask))?;
        let index = e(self.b.bitwise_or(u, None, base, lane))?;
        let limit = self.u(threads);
        let exists = e(self.b.u_less_than(self.t.bool_, None, index, limit))?;
        let safe_index = e(self.b.select(u, None, exists, index, li))?;
        Ok((safe_index, exists))
    }

    fn workgroup_lane_slot(&mut self, index: Word) -> R<Word> {
        let u = self.t.u32;
        let scratch = match self.xchg {
            Some(scratch) => scratch,
            None => {
                let threads: u32 = self.spec.cs_local_size.into_iter().product();
                let wave = if self.spec.wave64 { 64 } else { 32 };
                let len = self.u(threads + threads.div_ceil(wave));
                let array = self.b.type_array(u, len);
                let array_ptr = self.b.type_pointer(None, StorageClass::Workgroup, array);
                let scratch = self.global_var(array_ptr, StorageClass::Workgroup);
                self.xchg = Some(scratch);
                scratch
            }
        };
        let ptr = self.b.type_pointer(None, StorageClass::Workgroup, u);
        e(self.b.access_chain(ptr, None, scratch, [index]))
    }

    pub(super) fn workgroup_first_lane_read(&mut self, ins: &Inst, value: Word) -> R<Word> {
        let li = self
            .local_index
            .filter(|_| self.uniformity.is_uniform(ins.pc))
            .ok_or_else(|| {
                format!(
                    "workgroup_lane_phase_unproven: {:#x}: v_readfirstlane_b32",
                    ins.pc
                )
            })?;
        let u = self.t.u32;
        let wave = self.u(if self.spec.wave64 { 64 } else { 32 });
        let limit = self.u(self.spec.cs_local_size.into_iter().product::<u32>());
        let wave_id = e(self.b.u_div(u, None, li, wave))?;
        let lane = e(self.b.u_mod(u, None, li, wave))?;
        let base = e(self.b.i_sub(u, None, li, lane))?;
        let first_index = e(self.b.i_add(u, None, limit, wave_id))?;
        let first_slot = self.workgroup_lane_slot(first_index)?;
        let zero = self.u(0);
        let leader = e(self.b.i_equal(self.t.bool_, None, lane, zero))?;
        self.workgroup_barrier()?;
        self.guarded(leader, &mut |tr| ok(tr.b.store(first_slot, wave, None, [])))?;
        let value_slot = self.workgroup_lane_slot(li)?;
        ok(self.b.store(value_slot, value, None, []))?;
        self.workgroup_barrier()?;
        let active = self.active()?;
        self.guarded(active, &mut |tr| {
            let scope = tr.u(spirv::Scope::Workgroup as u32);
            e(tr.b.atomic_u_min(u, None, first_slot, scope, zero, lane))?;
            Ok(())
        })?;
        self.workgroup_barrier()?;
        let first = e(self.b.load(u, None, first_slot, None, []))?;
        let empty = e(self.b.i_equal(self.t.bool_, None, first, wave))?;
        let first = e(self.b.select(u, None, empty, zero, first))?;
        let source = e(self.b.i_add(u, None, base, first))?;
        let source = self.workgroup_lane_slot(source)?;
        e(self.b.load(u, None, source, None, []))
    }
}
