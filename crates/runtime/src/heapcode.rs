//! The guest heap class's tree code, by address range (research only; used by the fatal-fault report of `heapprobe`, nothing runs
//! unless a fatal access violation lands inside one of these ranges).
//!
//! Rounds 5 to 10 found the heap's crash at three different instructions (eboot+0x802aff in the allocate, eboot+0x80315f in the free,
//! eboot+0x802cb0 in the best-fit search the allocate calls) and every one of them is a read in the same free tree. This table names
//! every function of the class that reads or changes the tree (the root pointer is at `heap+0x88`, whose address is also the tree's
//! empty marker; the node count is at `heap+0xb0`), so that a fault at any instruction of them is answered the same way, not only at
//! the three sites seen.
//!
//! Every range and register below was read from the game's own instructions (`objdump -D -M intel` of the image's text from eboot+0x800000,
//! no source of the game is held):
//!  - The heap object is the first argument (`rdi`) of every entry. A function that keeps it in another register moves it there in
//!    its first instructions, so the table splits such a function at that instruction: the allocate (0x802610) moves it to `r12` at
//!    0x80262d; the free (0x802f90) to `rbx` at 0x802fae; the tree reset (0x801f40) to `rbx` at 0x801f58; the chunk growth (0x8020d0)
//!    to `rbx` at 0x8020e3; the region add (0x802420) to `rbx` at 0x80243b; the unlocked insert (0x802320) to `r14` at 0x802331; the
//!    leftover setter (0x8033f0) to `rbx` at 0x803401. None of them writes that register again (checked over each range).
//!  - The allocate's tail from 0x802bd9 holds `heap + 0x20` in `r12` (`add r12,0x20` at 0x802bd9, only on the path through 0x802bd4);
//!    from 0x802c19 on both paths join, so `r12` is the heap or `heap + 0x20` (the allocate epilogue hook accepts both).
//!  - The best-fit search 0x802c40 (called by the allocate at 0x802713, which is the return address 0x802718 of boot 10's fault) keeps the
//!    heap in `rdi` for its whole range: its only write to `rdi` is `mov rdi,rcx` at 0x802d96, followed at once by the call into the
//!    tree-remove helper, and `rcx` is `rdi+0x88` there.
//!  - The coalescing helper 0x8032b0 (called by the free at 0x80308c) keeps the heap in `rdi` except across its two calls into the
//!    tree-remove helper (0x8032dc..0x8032f6 and 0x803345..0x803358: only register moves, no memory access, so no fault lands there).
//!  - The tree-remove helper 0x8034b0 and the two rebalance helpers (0x803dc0 after an insert, called by the allocate at 0x802a2d and
//!    0x802b80 and by the free at 0x8031e0; 0x803f80 after a removal, called by 0x8034b0 at 0x803672) take the TREE HEAD in `rdi`, which
//!    is `heap + 0x88` (the callers `lea rdi,[heap+0x88]` before the call, and 0x803f6a reads the root as `[rdi]`); they never change it.
//!
//! Not in the table, on purpose: the chunk-list helpers (0x801a10, 0x801b80, 0x801d00: the chunk list is at `heap+0x50..0x60`, no tree),
//! the destructor (0x802080: it calls the reset), the statistics dump (0x803820), the block-split leaf functions at 0x802e60 and 0x802eb0
//! (no call, jump or relocation reaches them, and they take a block, not a heap), and the in-order iteration helpers from 0x803980.

/// General registers in the order of the hook trampoline's saved file (x86-64 encoding order).
pub const RCX: usize = 1;
pub const RDX: usize = 2;
pub const RBX: usize = 3;
pub const RSI: usize = 6;
pub const RDI: usize = 7;
pub const R9: usize = 9;
pub const R10: usize = 10;
pub const R11: usize = 11;
pub const R12: usize = 12;
pub const R14: usize = 14;

const NAMES: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

pub fn reg_name(i: usize) -> &'static str {
    NAMES.get(i).copied().unwrap_or("?")
}

/// One stretch of one function: the pcs `lo..hi` (eboot offsets) and where the heap object is held over them: each candidate is
/// (register, bytes to subtract from it); the heap is `reg - sub`.
pub struct Seg {
    pub func: &'static str,
    pub lo: u64,
    pub hi: u64,
    pub heap: &'static [(usize, u64)],
}

const fn s(func: &'static str, lo: u64, hi: u64, heap: &'static [(usize, u64)]) -> Seg {
    Seg { func, lo, hi, heap }
}

const IN_RDI: &[(usize, u64)] = &[(RDI, 0)];
const IN_RBX: &[(usize, u64)] = &[(RBX, 0)];
const IN_R12: &[(usize, u64)] = &[(R12, 0)];
const IN_R14: &[(usize, u64)] = &[(R14, 0)];
/// The tree head `heap + 0x88` in `rdi`.
const HEAD_RDI: &[(usize, u64)] = &[(RDI, 0x88)];

pub static SEGS: &[Seg] = &[
    s("tree reset (0x801f40)", 0x801f40, 0x801f58, IN_RDI),
    s("tree reset (0x801f40)", 0x801f58, 0x802071, IN_RBX),
    s("chunk growth (0x8020d0)", 0x8020d0, 0x8020e3, IN_RDI),
    s("chunk growth (0x8020d0)", 0x8020e3, 0x8022b2, IN_RBX),
    s("chunk init (0x8022c0)", 0x8022c0, 0x802318, IN_RDI),
    s("unlocked insert (0x802320)", 0x802320, 0x802331, IN_RDI),
    s("unlocked insert (0x802320)", 0x802331, 0x802411, IN_R14),
    s("region add (0x802420)", 0x802420, 0x80243b, IN_RDI),
    s("region add (0x802420)", 0x80243b, 0x802600, IN_RBX),
    s("allocate (0x802610)", 0x802610, 0x80262d, IN_RDI),
    s("allocate (0x802610)", 0x80262d, 0x802bd9, IN_R12),
    s("allocate tail (0x802610)", 0x802bd9, 0x802c19, &[(R12, 0x20)]),
    s("allocate epilogue (0x802610)", 0x802c19, 0x802c3c, &[(R12, 0), (R12, 0x20)]),
    s("best-fit search (0x802c40)", 0x802c40, 0x802dda, IN_RDI),
    s("leftover take (0x802de0)", 0x802de0, 0x802e55, IN_RDI),
    s("free (0x802f90)", 0x802f90, 0x802fb1, IN_RDI),
    s("free (0x802f90)", 0x802fb1, 0x8032ac, IN_RBX),
    s("coalesce (0x8032b0)", 0x8032b0, 0x8033e9, IN_RDI),
    s("leftover set (0x8033f0)", 0x8033f0, 0x803401, IN_RDI),
    s("leftover set (0x8033f0)", 0x803401, 0x803476, IN_RBX),
    s("tree remove wrapper (0x803480)", 0x803480, 0x8034a5, IN_RDI),
    s("tree remove (0x8034b0)", 0x8034b0, 0x803696, HEAD_RDI),
    s("insert rebalance (0x803dc0)", 0x803dc0, 0x803f7c, HEAD_RDI),
    s("remove rebalance (0x803f80)", 0x803f80, 0x8041dc, HEAD_RDI),
];

/// A fault inside the heap's tree code.
#[derive(Debug, PartialEq, Eq)]
pub struct Hit {
    pub func: &'static str,
    pub heap: u64,
    /// The register the heap came from and what was subtracted from it.
    pub via: (usize, u64),
}

/// Where a fault at eboot offset `off` with registers `regs` lies in the tree code, and the heap object it names. When a stretch has
/// two candidates the first one `plausible` accepts is taken (the first when none is).
pub fn locate(off: u64, regs: &[u64; 16], plausible: &dyn Fn(u64) -> bool) -> Option<Hit> {
    let seg = SEGS.iter().find(|g| g.lo <= off && off < g.hi)?;
    let cands: Vec<(usize, u64, u64)> = seg.heap.iter().map(|&(r, sub)| (r, sub, regs[r].wrapping_sub(sub))).collect();
    let &(r, sub, heap) = cands.iter().find(|c| plausible(c.2)).unwrap_or(&cands[0]);
    Some(Hit { func: seg.func, heap, via: (r, sub) })
}

/// The instructions of the tree code that READ a node's size word while descending (the walk's read of the link just loaded), with
/// the register holding the size searched and the register holding the node read:
///  - 0x802aff, 0x80315f: the insert walks of the allocate and the free (`rdx` the size, `rcx` = `r9` the node);
///  - 0x802cb0: the best-fit search's first descent, `mov rbx,[r9-8]` (`rsi` the size asked for, `r9` the node);
///  - 0x802ce0: its second descent, `mov rbx,[r10-8]` (`r11` the size plus its alignment slack, `r10` the node).
/// Anywhere else in the tree code the report does not know which size the code was searching, and walks the whole tree.
pub fn walk_site(off: u64) -> Option<(usize, usize)> {
    match off {
        0x802aff | 0x80315f => Some((RDX, RCX)),
        0x802cb0 => Some((RSI, R9)),
        0x802ce0 => Some((R11, R10)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs_with(set: &[(usize, u64)]) -> [u64; 16] {
        let mut r = [0x1111_0000_0000_0001u64; 16];
        for &(i, v) in set {
            r[i] = v;
        }
        r
    }

    const HEAP: u64 = 0x10_2097_fe00;

    /// Every stretch answers for its first, middle and last pc with the heap its register holds; the pc just outside answers
    /// something else or nothing.
    #[test]
    fn every_stretch_names_the_heap_from_its_register() {
        for g in SEGS {
            for pc in [g.lo, (g.lo + g.hi) / 2, g.hi - 1] {
                for &(reg, sub) in g.heap {
                    // Only that register holds the heap (the others hold a different value), so the answer proves the register.
                    let regs = regs_with(&[(reg, HEAP + sub)]);
                    let want = Hit { func: g.func, heap: HEAP, via: (reg, sub) };
                    let got = locate(pc, &regs, &|h| h == HEAP).unwrap_or_else(|| panic!("{} at {pc:#x}", g.func));
                    assert_eq!(got, want, "{} at {pc:#x}", g.func);
                }
            }
        }
    }

    /// The table has no overlap, and a stretch never starts below the end of an earlier one in the same function.
    #[test]
    fn the_stretches_do_not_overlap_and_are_ordered() {
        for w in SEGS.windows(2) {
            assert!(w[0].lo < w[0].hi && w[0].hi <= w[1].lo, "{} {:#x}..{:#x} then {} {:#x}", w[0].func, w[0].lo, w[0].hi, w[1].func, w[1].lo);
        }
        assert!(SEGS.last().is_some_and(|g| g.lo < g.hi));
    }

    /// The three fault sites seen (and the others the walk reads at) fall in the functions the module note names, with the register
    /// the note names: boot 10's 0x802cb0 in the best-fit search (rdi), boot 5/7 0x802aff in the allocate (r12), boots 6/9 0x80315f in the free (rbx).
    #[test]
    fn the_seen_fault_sites_are_covered_with_their_heap_register() {
        let chk = |pc: u64, reg: usize, func: &str| {
            let regs = regs_with(&[(reg, HEAP)]);
            let h = locate(pc, &regs, &|h| h == HEAP).unwrap_or_else(|| panic!("{pc:#x} not covered"));
            assert_eq!((h.heap, h.via, h.func.starts_with(func)), (HEAP, (reg, 0), true), "{pc:#x} {}", h.func);
        };
        chk(0x802cb0, RDI, "best-fit search");
        chk(0x802ce0, RDI, "best-fit search");
        chk(0x802aff, R12, "allocate");
        chk(0x80315f, RBX, "free");
    }

    /// The helpers that take the tree head: the heap is rdi - 0x88, and a head that is not the heap + 0x88 is not mistaken.
    #[test]
    fn the_tree_helpers_take_the_head_in_rdi() {
        for pc in [0x8034b0, 0x803500, 0x803695, 0x803dc0, 0x803f7b, 0x803f80, 0x8041db] {
            let regs = regs_with(&[(RDI, HEAP + 0x88)]);
            let h = locate(pc, &regs, &|_| true).unwrap();
            assert_eq!((h.heap, h.via), (HEAP, (RDI, 0x88)), "{pc:#x}");
        }
    }

    /// The allocate's epilogue holds the heap or the heap + 0x20 in r12: the candidate that is a heap is chosen, the first when
    /// neither is; before 0x802bd9 the heap is r12 itself, and the stretch behind the add holds only heap + 0x20.
    #[test]
    fn the_allocate_tail_chooses_the_candidate_that_is_a_heap() {
        let is_heap = |h: u64| h == HEAP;
        let at = |pc: u64, r12: u64| locate(pc, &regs_with(&[(R12, r12)]), &is_heap).unwrap();
        assert_eq!(at(0x802c2a, HEAP).heap, HEAP);
        assert_eq!(at(0x802c2a, HEAP + 0x20).heap, HEAP);
        assert_eq!(at(0x802c2a, 0x5555).heap, 0x5555, "neither is a heap: the first candidate");
        assert_eq!(at(0x802c02, HEAP + 0x20).heap, HEAP);
        assert_eq!(at(0x802bd8, HEAP).heap, HEAP);
    }

    /// Outside the tree code nothing is answered: padding between functions, the chunk-list helpers, a pc below and above the class.
    #[test]
    fn code_outside_the_tree_functions_is_not_covered() {
        let regs = regs_with(&[]);
        for pc in [0x801a10, 0x801b80, 0x801d00, 0x802080, 0x802c3c, 0x802c3f, 0x802dda, 0x802e60, 0x802eb0, 0x8032ac, 0x8032af, 0x803820, 0x803980, 0x8041dc, 0x8041f0, 0x900000, 0x7f9f0e] {
            assert!(locate(pc, &regs, &|_| true).is_none(), "{pc:#x}");
        }
    }

    /// Only the four instructions that read a node's size word while descending name the size searched.
    #[test]
    fn the_walk_sites_name_the_size_and_the_node_registers() {
        assert_eq!(walk_site(0x802aff), Some((RDX, RCX)));
        assert_eq!(walk_site(0x80315f), Some((RDX, RCX)));
        assert_eq!(walk_site(0x802cb0), Some((RSI, R9)));
        assert_eq!(walk_site(0x802ce0), Some((R11, R10)));
        assert_eq!(walk_site(0x802cb1), None);
        assert_eq!(walk_site(0x8034b0), None);
        assert_eq!(reg_name(R9), "r9");
        assert_eq!(reg_name(99), "?");
    }
}
