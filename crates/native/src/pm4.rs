//! N4's command processor front: the engine's command buffers read as PM4
//! (docs/NATIVE-DESIGN.md part N4). A lean walk: packets decoded into the
//! register state and the commands an executor records (draws, dispatches,
//! synchronization, CP writes, calls of other command buffers), without the
//! translated front end's preparation, placement or batching.
//!
//! Packet facts (gfx10 PM4 type 3, the port's `hle::libs::agc_cmd` from
//! AMD's open-source headers): header bits 31-30 = 3, 29-16 the payload
//! dwords minus one, 15-8 the opcode, bit 1 the compute shader type, bit 0
//! the predicate; type 2 (0x8000_0000) is a one-dword filler. Register
//! writes name dword offsets from their space's base (SH 0x2C00, context
//! 0xA000 / 4, uconfig 0xC000), as the port's register indices do.
//! The port's private NOPs (`[NOP, DS_MAGIC, op, args...]`) carry driver
//! operations without a hardware packet (flips, markers, the branch).

/// PM4 type-3 opcodes the walk names.
pub mod op {
    pub const NOP: u32 = 0x10;
    pub const SET_BASE: u32 = 0x11;
    pub const CLEAR_STATE: u32 = 0x12;
    pub const INDEX_BUFFER_SIZE: u32 = 0x13;
    pub const DISPATCH_DIRECT: u32 = 0x15;
    pub const DISPATCH_INDIRECT: u32 = 0x16;
    pub const SET_PREDICATION: u32 = 0x20;
    pub const COND_EXEC: u32 = 0x22;
    pub const DRAW_INDIRECT: u32 = 0x24;
    pub const DRAW_INDEX_INDIRECT: u32 = 0x25;
    pub const INDEX_BASE: u32 = 0x26;
    pub const DRAW_INDEX_2: u32 = 0x27;
    pub const CONTEXT_CONTROL: u32 = 0x28;
    pub const INDEX_TYPE: u32 = 0x2A;
    pub const DRAW_INDIRECT_MULTI: u32 = 0x2C;
    pub const DRAW_INDEX_AUTO: u32 = 0x2D;
    pub const NUM_INSTANCES: u32 = 0x2F;
    pub const DRAW_INDEX_MULTI_AUTO: u32 = 0x30;
    pub const DRAW_INDEX_OFFSET_2: u32 = 0x35;
    pub const WRITE_DATA: u32 = 0x37;
    pub const DRAW_INDEX_INDIRECT_MULTI: u32 = 0x38;
    pub const WAIT_REG_MEM: u32 = 0x3C;
    pub const INDIRECT_BUFFER: u32 = 0x3F;
    pub const COPY_DATA: u32 = 0x40;
    pub const PFP_SYNC_ME: u32 = 0x42;
    pub const COND_WRITE: u32 = 0x45;
    pub const EVENT_WRITE: u32 = 0x46;
    pub const EVENT_WRITE_EOP: u32 = 0x47;
    pub const RELEASE_MEM: u32 = 0x49;
    pub const DMA_DATA: u32 = 0x50;
    pub const ACQUIRE_MEM: u32 = 0x58;
    pub const REWIND: u32 = 0x59;
    pub const LOAD_UCONFIG_REG: u32 = 0x5E;
    pub const LOAD_SH_REG: u32 = 0x5F;
    pub const LOAD_CONTEXT_REG: u32 = 0x61;
    pub const LOAD_SH_REG_INDEX: u32 = 0x63;
    pub const SET_CONFIG_REG: u32 = 0x68;
    pub const SET_CONTEXT_REG: u32 = 0x69;
    pub const SET_CONTEXT_REG_INDEX: u32 = 0x6A;
    pub const SET_SH_REG: u32 = 0x76;
    pub const SET_SH_REG_OFFSET: u32 = 0x77;
    pub const SET_UCONFIG_REG: u32 = 0x79;
    pub const SET_UCONFIG_REG_INDEX: u32 = 0x7A;
    pub const WAIT_REG_MEM64: u32 = 0x93;
    pub const SET_SH_REG_INDEX: u32 = 0x9B;
    pub const LOAD_CONTEXT_REG_INDEX: u32 = 0x9F;
}

/// The port's private NOP payload marker ("DSHP").
pub const DS_MAGIC: u32 = 0x5048_5344;

/// A packet as it lies in its command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    pub op: u32,
    pub compute: bool,
    pub predicated: bool,
    pub payload: &'a [u32],
    /// Dword index of the header in the walked buffer.
    pub at: usize,
}

/// A PM4 header for `op` with `payload` dwords (tests and writers).
pub fn header(op: u32, payload: u32, compute: bool) -> u32 {
    (3 << 30) | ((payload.max(1) - 1) << 16) | (op << 8) | ((compute as u32) << 1)
}

/// The memory address a WAIT_REG_MEM (`wide`: WAIT_REG_MEM64) polls, from its
/// address dwords: the GPU polls the dword (qword) its address's upper bits
/// name, the low bits not part of it (POLL_ADDRESS_LO[31:2]). One title wait
/// on queue 0x50 named a flag's address plus one: taken as written, no write
/// ever met it and the game stood still (run 20261210-133045).
pub fn wait_addr(lo: u32, hi: u32, wide: bool) -> u64 {
    (lo & if wide { !7 } else { !3 }) as u64 | (hi as u64) << 32
}

/// Walks a command buffer's packets. Malformed input ends the walk with an
/// error naming where.
pub struct Walk<'a> {
    words: &'a [u32],
    i: usize,
}

impl<'a> Walk<'a> {
    pub fn new(words: &'a [u32]) -> Walk<'a> {
        Walk { words, i: 0 }
    }
}

impl<'a> Iterator for Walk<'a> {
    type Item = Result<Packet<'a>, String>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let at = self.i;
            let h = *self.words.get(at)?;
            match h >> 30 {
                // Type 2: a filler dword.
                2 => {
                    self.i += 1;
                    continue;
                }
                3 => {
                    let n = ((h >> 16) & 0x3FFF) as usize + 1;
                    let Some(payload) = self.words.get(at + 1..at + 1 + n) else {
                        self.i = self.words.len();
                        return Some(Err(format!("packet at dword {at} ({:#x}) runs past the buffer", (h >> 8) & 0xFF)));
                    };
                    self.i = at + 1 + n;
                    return Some(Ok(Packet { op: (h >> 8) & 0xFF, compute: h & 2 != 0, predicated: h & 1 != 0, payload, at }));
                }
                t => {
                    self.i = self.words.len();
                    return Some(Err(format!("type-{t} header {h:#010x} at dword {at}")));
                }
            }
        }
    }
}

/// Register spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Sh,
    Context,
    Uconfig,
    Config,
}

/// The register files a queue's packets write (dword indices from each
/// space's base), with the writes since the last command noted.
pub struct Regs {
    pub sh: Vec<u32>,
    pub ctx: Vec<u32>,
    pub uconfig: Vec<u32>,
    /// The context registers' version: a number of this register file's own (`id`, a copy keeps
    /// it) and the count of context values changed in it (`set` counts a write only where the
    /// value changes; `ctx_changed` for writes past `set`). State made from the context registers
    /// alone stays right while both stay the same.
    pub id: u64,
    pub ctx_ver: u64,
    /// The last packet that set a compute group register (COMPUTE_NUM_THREAD_X/Y/Z), for a group
    /// out of the GPU's range (`GroupSrc`).
    pub group_src: GroupSrc,
}

/// The packet that set a compute group register last: its op, its dword index in its buffer, the
/// register-pair table it loaded them from (0: none), its pair count or payload length, its
/// first payload words, and the group registers' pairs as it read them. A dispatch of more than
/// 1,024 threads a group (more than the PS5's GPU runs) lost the device twice (2026-12-08 run
/// -170409, 2026-12-09 -101946): this names where its registers came from.
#[derive(Clone, Copy, Default, Debug)]
pub struct GroupSrc {
    pub op: u32,
    pub at: usize,
    pub table: u64,
    pub n: u32,
    pub words: [u32; 6],
    pub pairs: [(u32, u32); 3],
}

static REGS_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Default for Regs {
    fn default() -> Regs {
        Regs { sh: vec![0; 0x400], ctx: vec![0; 0x400], uconfig: vec![0; 0x1000], id: REGS_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed), ctx_ver: 0, group_src: GroupSrc::default() }
    }
}

impl Regs {
    pub fn get(&self, s: Space, r: u32) -> u32 {
        match s {
            Space::Sh => self.sh.get(r as usize).copied().unwrap_or(0),
            Space::Context => self.ctx.get(r as usize).copied().unwrap_or(0),
            Space::Uconfig | Space::Config => self.uconfig.get(r as usize).copied().unwrap_or(0),
        }
    }
    /// The context registers written past `set` (a clear, a copy put back).
    pub fn ctx_changed(&mut self) {
        self.ctx_ver += 1;
    }
    fn set(&mut self, s: Space, r: u32, v: u32) -> bool {
        let f = match s {
            Space::Sh => &mut self.sh,
            Space::Context => {
                return match self.ctx.get_mut(r as usize) {
                    Some(x) => {
                        if *x != v {
                            *x = v;
                            self.ctx_ver += 1;
                        }
                        true
                    }
                    None => false,
                };
            }
            Space::Uconfig | Space::Config => &mut self.uconfig,
        };
        match f.get_mut(r as usize) {
            Some(x) => {
                *x = v;
                true
            }
            None => false,
        }
    }
}

// AMD gfx_v8_0_ring_emit_fence_gfx. The high address and selectors
// share a word. Keep the event/cache controls, with release operands
// in the same slots for both the pre-walk and the live walk.
fn eop_operands(event: u32, lo: u32, hi: u32, data_lo: u32, data_hi: u32) -> Words {
    Words::new(&[event, hi & 0xffff_0000, lo, hi & 0xffff, data_lo, data_hi])
}

#[test]
fn br_precise_cpu_eop_operands() {
    for selector in 0u32..8 {
        let control = (selector << 29) | (2 << 24);
        let words = eop_operands(0x38514, 8, control | 0x9876, 7, 11);
        assert_eq!(&*words, &[0x38514, control, 8, 0x9876, 7, 11]);
    }
}

/// A packet's payload words as a command keeps them: up to `WORDS_INLINE` in place (nearly every
/// effect and indirect draw), more on the heap. A copy on the heap a packet was ~3% of the walk in
/// heavy views (run -020852).
#[derive(Clone, PartialEq, Eq)]
pub enum Words {
    Inline(u8, [u32; WORDS_INLINE]),
    Heap(Vec<u32>),
}

pub const WORDS_INLINE: usize = 15;

impl Words {
    pub fn new(s: &[u32]) -> Words {
        if s.len() <= WORDS_INLINE {
            let mut w = [0u32; WORDS_INLINE];
            w[..s.len()].copy_from_slice(s);
            Words::Inline(s.len() as u8, w)
        } else {
            Words::Heap(s.to_vec())
        }
    }
}

impl std::ops::Deref for Words {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        match self {
            Words::Inline(n, w) => &w[..*n as usize],
            Words::Heap(v) => v,
        }
    }
}

impl std::fmt::Debug for Words {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

/// What a packet asks of the executor (register writes are applied by the
/// walk itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// A direct dispatch of this many groups (DISPATCH_DIRECT), and its initiator.
    Dispatch { groups: [u32; 3], initiator: u32 },
    /// An indirect dispatch: its arguments' address (the packet's own, or
    /// the dispatch base SET_BASE 2 set plus its offset).
    DispatchIndirect { addr: u64, initiator: u32 },
    /// A draw: `kind` its opcode, `count` vertices or indices, `index_base`
    /// for indexed draws from INDEX_BASE (DRAW_INDEX_OFFSET_2's offset added).
    Draw { kind: u32, count: u32, offset: u32, initiator: u32 },
    /// An indirect draw from the indirect base (`offset`), `count` draws for multi forms.
    DrawIndirect { kind: u32, offset: u32, count: u32, stride: u32, payload: Words },
    /// A call of another command buffer; `chain`: a jump (INDIRECT_BUFFER's
    /// chain bit, 20 of its control word): the CP runs nothing after it in
    /// this buffer, as main's `Flow::Chain`.
    Call { addr: u64, dwords: u32, chain: bool },
    /// Synchronization and CP effects, as their payload: the executor's to
    /// perform in order (WAIT_REG_MEM, RELEASE_MEM, ACQUIRE_MEM, EVENT_WRITE,
    /// WRITE_DATA, COPY_DATA, DMA_DATA, COND_EXEC, COND_WRITE, ...).
    Effect { op: u32, payload: Words },
    /// A private NOP: the port's driver operation and its arguments.
    Private { op: u32, args: Words },
    /// CLEAR_STATE: the context registers back to their clear-state values
    /// (the walker's to apply: the values are the driver's).
    ClearState,
}

/// VGT_INDEX_TYPE's dword in the UCONFIG space (from its base): the index
/// size is a register, which the INDEX_TYPE packet and register writes
/// (SET_UCONFIG_REG, LOAD_UCONFIG_REG's pairs) both set, as main's command
/// processor keeps it. The title's GPU-driven scene draws set 32-bit indices
/// through the register: read from the packet alone they were drawn as
/// 16-bit ones.
pub const VGT_INDEX_TYPE: u32 = 0x243;

/// Draw state the packets set outside the register files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawState {
    pub index_base: u64,
    pub index_size: u32,
    pub index_type: u32,
    pub instances: u32,
    /// SET_BASE bases: 1 the indirect draw base, 2 the indirect dispatch base (by index).
    pub bases: [u64; 4],
}

/// Applies one packet: register writes into `regs` (`read` gives the guest
/// memory the indirect register loads name: {offset, value} pairs, as the
/// port's Agc writers and the translated command processor use them), draw
/// state into `ds`; returns the command it asks for, if any.
pub fn apply(p: &Packet, regs: &mut Regs, ds: &mut DrawState, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Result<Option<Command>, String> {
    let w = p.payload;
    let arg = |k: usize| w.get(k).copied().ok_or_else(|| format!("{:#x} at {}: short payload", p.op, p.at));
    let set_regs = |regs: &mut Regs, s: Space| -> Result<(), String> {
        let base = arg(0)? & 0xFFFF;
        for (k, &v) in w[1..].iter().enumerate() {
            if !regs.set(s, base + k as u32, v) {
                return Err(format!("{:#x} at {}: register {:#x} out of range", p.op, p.at, base + k as u32));
            }
        }
        Ok(())
    };
    Ok(match p.op {
        op::SET_SH_REG | op::SET_SH_REG_INDEX => {
            set_regs(regs, Space::Sh)?;
            let base = arg(0)? & 0xFFFF;
            if base <= 0x209 && base + (w.len() as u32 - 1) > 0x207 {
                let mut words = [0u32; 6];
                let k = w.len().min(6);
                words[..k].copy_from_slice(&w[..k]);
                regs.group_src = GroupSrc { op: p.op, at: p.at, table: 0, n: w.len() as u32, words, pairs: [(0, 0); 3] };
            }
            None
        }
        op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => {
            set_regs(regs, Space::Context)?;
            None
        }
        op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => {
            set_regs(regs, Space::Uconfig)?;
            let base = arg(0)? & 0xFFFF;
            if (base..base + (w.len() as u32 - 1)).contains(&VGT_INDEX_TYPE) {
                ds.index_type = regs.get(Space::Uconfig, VGT_INDEX_TYPE);
            }
            None
        }
        op::SET_CONFIG_REG => {
            set_regs(regs, Space::Config)?;
            None
        }
        op::LOAD_SH_REG_INDEX | op::LOAD_CONTEXT_REG_INDEX | op::LOAD_UCONFIG_REG => {
            let space = match p.op {
                op::LOAD_SH_REG_INDEX => Space::Sh,
                op::LOAD_CONTEXT_REG_INDEX => Space::Context,
                _ => Space::Uconfig,
            };
            let a = arg(0)? as u64 | ((arg(1)? as u64 & 0xFFFF) << 32);
            let n = arg(2)? as usize;
            // (On the stack up to 64 pairs: a list on the heap a packet was ~1% of the walk.)
            let mut stack = [0u32; 128];
            let mut heap = Vec::new();
            let pairs: &mut [u32] = if 2 * n <= stack.len() {
                &mut stack[..2 * n]
            } else {
                heap.resize(2 * n, 0);
                &mut heap
            };
            if n > 0 && !read(a, pairs) {
                return Err(format!("{:#x} at {}: register pairs at {a:#x} ({n}) not readable", p.op, p.at));
            }
            let mut group: Option<GroupSrc> = None;
            for k in 0..n {
                regs.set(space, pairs[2 * k] & 0xFFFF, pairs[2 * k + 1]);
                if space == Space::Uconfig && pairs[2 * k] & 0xFFFF == VGT_INDEX_TYPE {
                    ds.index_type = pairs[2 * k + 1];
                }
                let r = pairs[2 * k] & 0xFFFF;
                if space == Space::Sh && (0x207..=0x209).contains(&r) {
                    let g = group.get_or_insert_with(|| {
                        let mut words = [0u32; 6];
                        let m = w.len().min(6);
                        words[..m].copy_from_slice(&w[..m]);
                        GroupSrc { op: p.op, at: p.at, table: a, n: n as u32, words, pairs: [(0, 0); 3] }
                    });
                    g.pairs[(r - 0x207) as usize] = (pairs[2 * k], pairs[2 * k + 1]);
                }
            }
            if let Some(g) = group {
                regs.group_src = g;
            }
            None
        }
        op::INDEX_BASE => {
            ds.index_base = arg(0)? as u64 | ((arg(1)? as u64 & 0xFFFF) << 32);
            None
        }
        op::INDEX_BUFFER_SIZE => {
            ds.index_size = arg(0)?;
            None
        }
        op::INDEX_TYPE => {
            ds.index_type = arg(0)?;
            regs.set(Space::Uconfig, VGT_INDEX_TYPE, ds.index_type);
            None
        }
        op::NUM_INSTANCES => {
            ds.instances = arg(0)?;
            None
        }
        op::SET_BASE => {
            let k = (arg(0)? & 0xF) as usize;
            if k < ds.bases.len() {
                ds.bases[k] = arg(1)? as u64 | ((arg(2)? as u64) << 32);
            }
            None
        }
        op::DISPATCH_DIRECT => Some(Command::Dispatch { groups: [arg(0)?, arg(1)?, arg(2)?], initiator: arg(3)? }),
        op::DISPATCH_INDIRECT => {
            if w.len() >= 3 {
                Some(Command::DispatchIndirect { addr: arg(0)? as u64 | ((arg(1)? as u64 & 0xFFFF) << 32), initiator: arg(2)? })
            } else {
                Some(Command::DispatchIndirect { addr: ds.bases[2] + arg(0)? as u64, initiator: arg(1)? })
            }
        }
        op::DRAW_INDEX_AUTO => Some(Command::Draw { kind: p.op, count: arg(0)?, offset: 0, initiator: arg(1)? }),
        op::DRAW_INDEX_2 => {
            // [max size, base lo, base hi, count, initiator]
            ds.index_base = arg(1)? as u64 | ((arg(2)? as u64 & 0xFFFF) << 32);
            ds.index_size = arg(0)?;
            Some(Command::Draw { kind: p.op, count: arg(3)?, offset: 0, initiator: arg(4)? })
        }
        op::DRAW_INDEX_OFFSET_2 => Some(Command::Draw { kind: p.op, count: arg(2)?, offset: arg(1)?, initiator: arg(3)? }),
        op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => Some(Command::DrawIndirect { kind: p.op, offset: arg(0)?, count: 1, stride: 0, payload: Words::new(w) }),
        op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => Some(Command::DrawIndirect { kind: p.op, offset: arg(0)?, count: w.get(3).copied().unwrap_or(1), stride: w.get(6).copied().unwrap_or(0), payload: Words::new(w) }),
        op::INDIRECT_BUFFER => Some(Command::Call { addr: (arg(0)? & !3) as u64 | ((arg(1)? as u64 & 0xFFFF) << 32), dwords: arg(2)? & 0xF_FFFF, chain: arg(2)? & (1 << 20) != 0 }),
        op::NOP => match (w.first(), w.get(1)) {
            (Some(&DS_MAGIC), Some(&pop)) => Some(Command::Private { op: pop, args: Words::new(&w[2..]) }),
            _ => None,
        },
        op::WAIT_REG_MEM | op::WAIT_REG_MEM64 | op::RELEASE_MEM | op::ACQUIRE_MEM | op::EVENT_WRITE | op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA | op::COND_EXEC | op::COND_WRITE | op::PFP_SYNC_ME | op::REWIND | op::SET_PREDICATION | op::LOAD_SH_REG | op::LOAD_CONTEXT_REG | op::SET_SH_REG_OFFSET => Some(Command::Effect { op: p.op, payload: Words::new(w) }),
        op::EVENT_WRITE_EOP if crate::exec::br_precise() => {
            Some(Command::Effect {
                op: p.op,
                payload: eop_operands(arg(0)?, arg(1)?, arg(2)?, arg(3)?, arg(4)?),
            })
        }
        op::CLEAR_STATE => Some(Command::ClearState),
        op::CONTEXT_CONTROL | op::DRAW_INDEX_MULTI_AUTO => None,
        o => return Err(format!("opcode {o:#x} at {} is not handled", p.at)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(v: &mut Vec<u32>, op: u32, payload: &[u32], compute: bool) {
        v.push(header(op, payload.len() as u32, compute));
        v.extend_from_slice(payload);
    }

    #[test]
    fn walks_registers_and_commands() {
        let mut v = Vec::new();
        // COMPUTE_PGM_LO/HI (SH 0x20C), then user data at 0x240.
        pkt(&mut v, op::SET_SH_REG, &[0x20C, 0x0800_0000, 0x10], true);
        pkt(&mut v, op::SET_SH_REG, &[0x240, 1, 2, 3], true);
        v.push(0x8000_0000); // a type-2 filler
        pkt(&mut v, op::DISPATCH_DIRECT, &[4, 1, 1, 0x41], true);
        pkt(&mut v, op::NOP, &[DS_MAGIC, 1, 7, 8], false);
        pkt(&mut v, op::INDIRECT_BUFFER, &[0x1234_5670, 0x10, 0x40], false);
        let mut regs = Regs::default();
        let mut ds = DrawState::default();
        let mut cmds = Vec::new();
        for p in Walk::new(&v) {
            if let Some(c) = apply(&p.unwrap(), &mut regs, &mut ds, &mut |_, _| false).unwrap() {
                cmds.push(c);
            }
        }
        assert_eq!(regs.get(Space::Sh, 0x20C), 0x0800_0000);
        assert_eq!(regs.get(Space::Sh, 0x20D), 0x10);
        assert_eq!(&regs.sh[0x240..0x243], &[1, 2, 3]);
        assert_eq!(
            cmds,
            vec![
                Command::Dispatch { groups: [4, 1, 1], initiator: 0x41 },
                Command::Private { op: 1, args: Words::new(&[7, 8]) },
                Command::Call { addr: 0x10_1234_5670, dwords: 0x40, chain: false },
            ]
        );
    }

    #[test]
    fn refuses_a_packet_past_the_end_and_other_types() {
        let v = vec![header(op::SET_SH_REG, 4, false), 0x240, 1];
        let r: Vec<_> = Walk::new(&v).collect();
        assert!(r[0].is_err());
        let v = vec![0x4000_0000];
        assert!(Walk::new(&v).next().unwrap().is_err());
    }

    #[test]
    fn loads_register_pairs_from_memory() {
        let mut v = Vec::new();
        pkt(&mut v, op::LOAD_SH_REG_INDEX, &[0x1000, 0x10, 2], false);
        let (mut regs, mut ds) = (Regs::default(), DrawState::default());
        let pairs = [0x0C8u32, 0x1234, 0x0C9, 0x10];
        let mut read = |a: u64, out: &mut [u32]| {
            if a == 0x10_0000_1000 && out.len() == 4 {
                out.copy_from_slice(&pairs);
                true
            } else {
                false
            }
        };
        for p in Walk::new(&v) {
            apply(&p.unwrap(), &mut regs, &mut ds, &mut read).unwrap();
        }
        assert_eq!((regs.get(Space::Sh, 0x0C8), regs.get(Space::Sh, 0x0C9)), (0x1234, 0x10));
    }

    #[test]
    fn indexed_draw_state() {
        let mut v = Vec::new();
        pkt(&mut v, op::INDEX_BASE, &[0x2000_0000, 0x13], false);
        pkt(&mut v, op::INDEX_TYPE, &[1], false);
        pkt(&mut v, op::DRAW_INDEX_OFFSET_2, &[1000, 30, 12, 0], false);
        let (mut regs, mut ds) = (Regs::default(), DrawState::default());
        let mut last = None;
        for p in Walk::new(&v) {
            last = apply(&p.unwrap(), &mut regs, &mut ds, &mut |_, _| false).unwrap().or(last);
        }
        assert_eq!(ds.index_base, 0x13_2000_0000);
        assert_eq!(ds.index_type, 1);
        assert_eq!(last, Some(Command::Draw { kind: op::DRAW_INDEX_OFFSET_2, count: 12, offset: 30, initiator: 0 }));
    }

    #[test]
    fn clear_state_and_private_context_ops() {
        let mut v = Vec::new();
        pkt(&mut v, op::CLEAR_STATE, &[0], false);
        pkt(&mut v, op::NOP, &[DS_MAGIC, 12, 1], false);
        let (mut regs, mut ds) = (Regs::default(), DrawState::default());
        let cmds: Vec<Command> = Walk::new(&v).filter_map(|p| apply(&p.unwrap(), &mut regs, &mut ds, &mut |_, _| false).unwrap()).collect();
        assert_eq!(cmds, vec![Command::ClearState, Command::Private { op: 12, args: Words::new(&[1]) }]);
    }

    #[test]
    fn index_type_register() {
        // The register written directly, then by pairs from memory, then by the packet: the
        // last write wins, as a register.
        let mut v = Vec::new();
        pkt(&mut v, op::INDEX_TYPE, &[0], false);
        pkt(&mut v, op::SET_UCONFIG_REG, &[VGT_INDEX_TYPE - 1, 7, 1], false);
        let (mut regs, mut ds) = (Regs::default(), DrawState::default());
        for p in Walk::new(&v) {
            apply(&p.unwrap(), &mut regs, &mut ds, &mut |_, _| false).unwrap();
        }
        assert_eq!(ds.index_type, 1);
        assert_eq!(regs.get(Space::Uconfig, VGT_INDEX_TYPE), 1);
        let mut v = Vec::new();
        pkt(&mut v, op::LOAD_UCONFIG_REG, &[0x1000, 0, 1], false);
        let mut read = |a: u64, out: &mut [u32]| {
            if a == 0x1000 && out.len() == 2 {
                out.copy_from_slice(&[VGT_INDEX_TYPE, 0]);
                true
            } else {
                false
            }
        };
        for p in Walk::new(&v) {
            apply(&p.unwrap(), &mut regs, &mut ds, &mut read).unwrap();
        }
        assert_eq!(ds.index_type, 0);
        let mut v = Vec::new();
        pkt(&mut v, op::INDEX_TYPE, &[1], false);
        for p in Walk::new(&v) {
            apply(&p.unwrap(), &mut regs, &mut ds, &mut |_, _| false).unwrap();
        }
        assert_eq!((ds.index_type, regs.get(Space::Uconfig, VGT_INDEX_TYPE)), (1, 1));
    }

    #[test]
    fn wait_addr_drops_low_bits() {
        assert_eq!(wait_addr(0x852f_f101, 0x14, false), 0x14_852f_f100);
        assert_eq!(wait_addr(0x852f_f100, 0x14, false), 0x14_852f_f100);
        assert_eq!(wait_addr(0x852f_f10c, 0x14, true), 0x14_852f_f108);
    }
}
