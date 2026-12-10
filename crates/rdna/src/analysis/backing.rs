//! Runtime SMEM bindings share a raw buffer only where analysis gives them the same
//! provenance. RDNA2 ISA §§7.2.1 and 8.1.5 define the separate address calculations.

use super::{BackingReach, Plan, Prov, ResKind};
use std::collections::{HashMap, HashSet};

pub(super) fn collect(plan: &mut Plan, accesses: Vec<(u32, usize, Option<u32>)>, range_flow: bool) {
    let mut table_pcs = HashSet::new();
    let mut siblings = HashMap::new();
    for (table, res) in plan.resources.iter().enumerate() {
        if res.kind != ResKind::ImageTable || res.dwords.len() != 2 {
            continue;
        }
        let Some(pc) = res.table else { continue };
        let Some(&(backing, _)) = plan.inst_res.get(&pc) else { continue };
        let [Prov::PtrLo(table_ptr, table_bias), Prov::PtrHi(table_hi, table_hi_bias)] = res.dwords.as_slice() else { continue };
        let [Prov::PtrLo(raw_ptr, raw_bias), Prov::PtrHi(raw_hi, raw_hi_bias)] = plan.resources[backing].dwords.as_slice() else { continue };
        if table_ptr != raw_ptr || table_ptr != table_hi || raw_ptr != raw_hi
            || table_bias != table_hi_bias || raw_bias != raw_hi_bias
        {
            continue;
        }
        if let Some(delta) = table_bias.checked_sub(*raw_bias) {
            plan.table_backings.push((table, backing, delta));
            table_pcs.insert(pc);
            siblings.insert(backing, if range_flow { BackingReach::Empty } else { BackingReach::Unknown });
        }
    }
    for (pc, resource, end) in accesses {
        if !table_pcs.contains(&pc) {
            if let Some(reach) = siblings.get_mut(&resource) {
                reach.include(end);
            }
        }
    }
    plan.table_siblings.extend(siblings);
    plan.table_siblings.sort_unstable_by_key(|&(resource, _)| resource);
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_analysis_keeps_both_table_pcs_on_one_backing() {
        let opcode = |table: crate::tables::Table, name| table.iter()
            .find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32;
        let sop2 = |name, d: u32, a: u32, b: u32| (2u32 << 30) | (opcode(crate::tables::SOP2, name) << 23) | (d << 16) | (b << 8) | a;
        let image = (0x3c << 26) | (opcode(crate::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        let core = [
            sop2("s_and_b32", 2, 2, 129),
            sop2("s_lshl_b32", 2, 2, 133),
            0xf40c_0200, 0x0400_0000,
            0xbf8c_c07f, image, 4 << 8 | 2 << 16,
            0xf40c_0200, 0x0400_0064,
            0xbf8c_c07f, image, 4 << 8 | 2 << 16,
        ];
        for unknown_sibling in [false, true] {
            let mut words = core.to_vec();
            let edge = if unknown_sibling { 6 << 25 } else { 2 << 25 };
            words.extend([0xf400_0500, edge, 0xbf81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = super::super::analyze_native(&code, 8, 0, &Default::default());
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert_eq!(plan.table_backings, [(1, 0, 0), (2, 0, 100)]);
            assert_eq!(plan.resources[1].proven_extent, Some(64));
            assert_eq!(plan.resources[2].proven_extent, Some(64));
            assert_eq!(plan.table_siblings, [(0, if unknown_sibling { BackingReach::Unknown } else { BackingReach::End(36) })]);
            let legacy = super::super::analyze(&code, 8, 0);
            assert!(legacy.table_backings.is_empty());
        }
    }
}
