//! Explicit register writes between the accepted flip cuts.

use std::cell::{Cell, RefCell};
use std::fmt::Write;

use crate::hle::libs::agc_cmd::op;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

use crate::gpu::cp::Space;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Field {
    Restart,
    SampleMask,
    AlphaToCoverage,
    DepthClamp,
    LogicOp,
    Discard,
    BiasClamp,
    LineWidth,
}

impl Field {
    const ALL: [Self; 8] = [
        Self::Restart, Self::SampleMask, Self::AlphaToCoverage,
        Self::DepthClamp, Self::LogicOp, Self::Discard, Self::BiasClamp, Self::LineWidth,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Restart => "primitive_restart",
            Self::SampleMask => "sample_mask",
            Self::AlphaToCoverage => "alpha_to_coverage",
            Self::DepthClamp => "depth_clamp",
            Self::LogicOp => "logic_op",
            Self::Discard => "rasterizer_discard",
            Self::BiasClamp => "bias_clamp",
            Self::LineWidth => "line_width",
        }
    }

    pub(super) fn for_state(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|field| match *field {
            Self::LogicOp => name == "blend.logic_op_enable",
            Self::BiasClamp => false, // Census evidence only.
            _ => name.rsplit_once('.').is_some_and(|(_, name)| name == field.name()),
        })
    }

    pub(super) const fn reset(self) -> (u64, &'static str) {
        match self {
            Self::Restart => (0, "GE_MULTI_PRIM_IB_RESET_EN uconfig 0x24b, agc_defaults.rs:69 (public research table, the only source; this family is always a triangle list)"),
            Self::SampleMask => (0xffff_ffff, "PA_SC_AA_MASK 0x30e/0x30f, agc_defaults.rs:127 (public research table; only bit 0 matters at one sample)"),
            Self::AlphaToCoverage => (0, "DB_ALPHA_TO_MASK 0x2dc bit 0, agc_defaults.rs:50 (public research table, the only source)"),
            Self::DepthClamp => (1, "DB_RENDER_OVERRIDE 0x003 bit 16 = 0, agc_defaults.rs:157 (public research table, the only source for the value; bit position from the public kernel header gc_10_3_0_sh_mask.h); Vulkan depthClampEnable true is a host mapping"),
            Self::LogicOp => (0, "CB_COLOR_CONTROL 0x202, agc_defaults.rs:73; corroborated: the five title writers +0x1d21dea, +0x1d2250d, +0x1d229ca, +0x1d22e2f, +0x1d232f5 all write 0xCC"),
            Self::Discard => (0, "PA_CL_CLIP_CNTL bit 22, agc_defaults.rs:94 (public research table); corroborated: the old core skips a draw with the bit set and the frame draws"),
            Self::BiasClamp => (0, "PA_SU_POLY_OFFSET_CLAMP context 0x2df, agc_defaults.rs:136 (public research table, float +0.0)"),
            Self::LineWidth => (line_width_bits(LINE_WIDTH_RESET) as u64, "PA_SU_LINE_CNTL context 0x282 (0x28A08), agc_defaults.rs:129 reset 0x00000008. INFERRED width in pixels from Mesa radeonsi si_state.c: WIDTH[15:0] = si_pack_float_12p4(line_width / 2)"),
        }
    }
}

const fn line_width_bits(word: u32) -> u32 {
    ((word & 0xffff) as f32 / 8.0).to_bits()
}

// Full context reset words, with both the register and value from agc_defaults.rs.
// A write of any value invalidates this evidence, including a write of the reset.
const RAW_RESETS: [(u32, u32); 6] = [
    (0x000, 0),          // DB_RENDER_CONTROL
    (0x201, 0),          // DB_EQAA
    (0x206, 0x43f),      // PA_CL_VTE_CNTL
    (0x292, 2),          // PA_SC_MODE_CNTL_0
    (0x293, 0x0602_0000), // PA_SC_MODE_CNTL_1
    (0x2f8, 0),          // PA_SC_AA_CONFIG
];

pub(super) const LINE_WIDTH_RESET: u32 = 8;

const FIELDS: usize = Field::ALL.len();
const VALUE_FIELDS: usize = Field::BiasClamp as usize;
const REGISTERS: [&[&str]; FIELDS] = [
    &["0x24b", "0x2a5"], &["0x30e", "0x30f"], &["0x2dc"], &["0x003"], &["0x202"], &["0x204"], &["0x2df"], &["0x282"],
];

struct Counts {
    writes: [[AtomicU64; 2]; VALUE_FIELDS],
    violating: [AtomicU64; VALUE_FIELDS],
    clip_pairs: [AtomicU64; 4],
    bias_clamp: AtomicU64,
    line_width: AtomicU64,
    raw_writes: [AtomicU64; RAW_RESETS.len()],
}

impl Counts {
    const fn new() -> Self {
        Self {
            writes: [const { [const { AtomicU64::new(0) }; 2] }; VALUE_FIELDS],
            violating: [const { AtomicU64::new(0) }; VALUE_FIELDS],
            clip_pairs: [const { AtomicU64::new(0) }; 4],
            bias_clamp: AtomicU64::new(0),
            line_width: AtomicU64::new(0),
            raw_writes: [const { AtomicU64::new(0) }; RAW_RESETS.len()],
        }
    }

    fn write(&self, space: Space, register: u32, value: u32) {
        let (field, index, violation) = match (space, register) {
            (Space::Uc, 0x24b) => (Field::Restart, 0, true),
            (Space::Ctx, 0x2a5) => (Field::Restart, 1, true),
            (Space::Ctx, 0x30e) => (Field::SampleMask, 0, true),
            (Space::Ctx, 0x30f) => (Field::SampleMask, 1, true),
            (Space::Ctx, 0x2dc) => (Field::AlphaToCoverage, 0, true),
            (Space::Ctx, 0x003) => (Field::DepthClamp, 0, value & (1 << 16) != 0),
            (Space::Ctx, 0x202) => (Field::LogicOp, 0, (value >> 16) & 0xff != 0xcc),
            (Space::Ctx, 0x2df) => {
                // Even an explicit write of the reset value violates the census.
                self.bias_clamp.fetch_add(1, Relaxed);
                return;
            }
            (Space::Ctx, 0x282) => {
                self.line_width.fetch_add(1, Relaxed);
                return;
            }
            (Space::Ctx, 0x204) => {
                // Print the bits in the order named in the trace: 26 then 27.
                let pair = ((value >> 25) & 2) | ((value >> 27) & 1);
                self.clip_pairs[pair as usize].fetch_add(1, Relaxed);
                (Field::Discard, 0, value & (1 << 22) != 0)
            }
            (Space::Ctx, register) => {
                if let Some(index) = RAW_RESETS.iter().position(|&(raw, _)| raw == register) {
                    self.raw_writes[index].fetch_add(1, Relaxed);
                }
                return;
            }
            _ => return,
        };
        self.writes[field as usize][index].fetch_add(1, Relaxed);
        if violation { self.violating[field as usize].fetch_add(1, Relaxed); }
    }

    fn read(&self) -> Totals {
        let bias_clamp = self.bias_clamp.load(Relaxed);
        let line_width = self.line_width.load(Relaxed);
        let mut writes = [[0; 2]; FIELDS];
        let mut violating = [0; FIELDS];
        writes[..VALUE_FIELDS].copy_from_slice(
            &self.writes.each_ref().map(|row| row.each_ref().map(|word| word.load(Relaxed))),
        );
        violating[..VALUE_FIELDS].copy_from_slice(&self.violating.each_ref().map(|word| word.load(Relaxed)));
        writes[Field::BiasClamp as usize][0] = bias_clamp;
        violating[Field::BiasClamp as usize] = bias_clamp;
        writes[Field::LineWidth as usize][0] = line_width;
        violating[Field::LineWidth as usize] = line_width;
        Totals { writes, violating, clip_pairs: self.clip_pairs.each_ref().map(|word| word.load(Relaxed)),
            raw_writes: self.raw_writes.each_ref().map(|word| word.load(Relaxed)) }
    }
}

#[derive(Clone, Copy)]
struct Totals {
    writes: [[u64; 2]; FIELDS],
    violating: [u64; FIELDS],
    clip_pairs: [u64; 4],
    raw_writes: [u64; RAW_RESETS.len()],
}

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) struct Summary {
    armed: bool,
    totals: Option<Totals>,
    /// What one title walk proved of its own setter state. The window's counts above are unchanged.
    walk: Option<WalkFacts>,
}

/// Setter state one title walk proved from its own issue calls, beside the window census. A fact
/// is the title's value of a reset row with its proof, or the reason the walk has none; it is never
/// taken from the census, the reset table or another walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct WalkFacts {
    /// DX_RASTERIZATION_KILL (PA_CL_CLIP_CNTL bit 22) of the one clip word every issue call of the
    /// walk read, under the clip writers' image and window proof and the walk's receipt.
    discard: Result<bool, &'static str>,
    /// RESET_EN (GE_MULTI_PRIM_IB_RESET_EN bit 0) of the walk's own restart evidence. `None`: no
    /// evidence was routed to the walk and the census decides; once routed, the walk always answers.
    restart: Option<Result<bool, &'static str>>,
}

/// GE_MULTI_PRIM_IB_RESET_EN fields: RESET_EN (bit 0) and MATCH_ALL_BITS (bit 1, `drawstate::restart_mode`).
const RESET_EN_FIELDS: u32 = 3;
pub(in crate::gpu::native_pass) const RESTART_WORD_UNCONVERTED: &str = "primitive_restart_word_unconverted";

impl WalkFacts {
    /// `word`: the walk's proved PA_CL_CLIP_CNTL, or why it has none.
    pub(in crate::gpu::native_pass) fn clip_word(word: Result<u32, &'static str>) -> Self {
        Self { discard: word.map(|word| word & (1 << 22) != 0), restart: None }
    }

    /// `word`: the walk's proved GE_MULTI_PRIM_IB_RESET_EN, or why it has none. With RESET_EN clear
    /// no index is compared (`drawstate::restart_mode`), whatever MATCH_ALL_BITS holds. A word with
    /// any other bit set has no meaning here and stays unconverted.
    pub(in crate::gpu::native_pass) fn with_restart(self, word: Result<u32, &'static str>) -> Self {
        let restart = word.and_then(|word| match word & !RESET_EN_FIELDS {
            0 => Ok(word & 1 != 0),
            _ => Err(RESTART_WORD_UNCONVERTED),
        });
        Self { restart: Some(restart), ..self }
    }

    /// The walk's own answer for `field`. `None`: the walk proved nothing of it and the census decides.
    fn allow(self, field: Field) -> Option<Result<(), &'static str>> {
        match (field, self.discard, self.restart) {
            (Field::Discard, Ok(false), _) => Some(Ok(())),
            (Field::Discard, Ok(true), _) => Some(Err("console_reset_title_differs")),
            // The reset row carries restart off; a title that restarts is not that row.
            (Field::Restart, _, Some(Ok(false))) => Some(Ok(())),
            (Field::Restart, _, Some(Ok(true))) => Some(Err("console_reset_title_differs")),
            (Field::Restart, _, Some(Err(reason))) => Some(Err(reason)),
            _ => None,
        }
    }
}

impl Summary {
    #[cfg(test)]
    pub(super) fn fixture(violation: Option<Field>) -> Self {
        let counts = Counts::new();
        match violation {
            Some(Field::BiasClamp) => counts.bias_clamp.store(1, Relaxed),
            Some(Field::LineWidth) => counts.line_width.store(1, Relaxed),
            Some(field) => counts.violating[field as usize].store(1, Relaxed),
            None => {}
        }
        Self { armed: true, totals: Some(counts.read()), walk: None }
    }

    /// The census with what one title walk proved of its own state.
    pub(in crate::gpu::native_pass) fn with_walk(self, facts: WalkFacts) -> Self {
        Self { walk: Some(facts), ..self }
    }

    pub(super) fn allow(self, field: Field) -> Result<(), &'static str> {
        if let Some(answer) = self.walk.and_then(|facts| facts.allow(field)) {
            return answer;
        }
        match (self.armed, self.totals) {
            (false, _) => Err("console_reset_census_off"),
            (true, None) => Err("console_reset_census_unavailable"),
            (true, Some(totals)) if totals.violating[field as usize] != 0 => Err("console_reset_setter_seen"),
            (true, Some(_)) => Ok(()),
        }
    }

    pub(super) fn raw_reset(self, register: u32) -> Option<u32> {
        let totals = self.totals.filter(|_| self.armed)?;
        if register == 0x282 {
            return (totals.writes[Field::LineWidth as usize][0] == 0).then_some(LINE_WIDTH_RESET);
        }
        RAW_RESETS.iter().zip(totals.raw_writes)
            .find_map(|(&(index, reset), writes)| (index == register && writes == 0).then_some(reset))
    }

    pub(super) fn render(self, out: &mut String, label: &str) {
        if !self.armed { return; }
        let number = |value: Option<u64>| value.map_or_else(|| "unavailable".into(), |n| n.to_string());
        for field in Field::ALL {
            let name = field.name();
            let i = field as usize;
            let regs = REGISTERS[i].join(",");
            let writes = number(self.totals.map(|t| t.writes[i].into_iter().sum()));
            let violating = number(self.totals.map(|t| t.violating[i]));
            let _ = write!(out, "NPASS SETTER label={label} field={name} regs={regs} writes={writes} violating={violating}");
            let per_register = REGISTERS[i].iter().enumerate().map(|(index, reg)|
                format!("{reg}:{}", number(self.totals.map(|t| t.writes[i][index]))))
                .collect::<Vec<_>>().join(",");
            let _ = write!(out, " reg_writes={per_register}");
            if field == Field::Discard {
                let [a, b, c, d] = std::array::from_fn::<_, 4, _>(|i| number(self.totals.map(|t| t.clip_pairs[i])));
                let _ = write!(out, " clip_pairs=00:{a},01:{b},10:{c},11:{d}");
            }
            out.push('\n');
        }
        let violating = number(self.totals.map(|t| t.violating.into_iter().sum()));
        let windows = u8::from(self.totals.is_some());
        let _ = writeln!(out, "NPASS SETTER_TOTAL label={label} fields={FIELDS} violating={violating} windows={windows}");
    }
}


/// The two gfx10 context registers that enable fixed-function streamout.
pub(super) const STREAMOUT_REGISTERS: [u32; 2] = [0x2e5, 0x2e6];
const STREAMOUT_BUFFER_UPDATE: u32 = 0x34;

/// Only a settled write with a game-proven source carries a value. A register
/// copy can name the same destination without proving the value it writes.
#[derive(Clone, Copy)]
pub(super) struct StreamoutWrite {
    pub(super) space: Space,
    pub(super) register: u32,
    pub(super) game_value: Option<u32>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct StreamoutCounts {
    pub(super) writes: [u64; 2],
    pub(super) violating: u64,
    pub(super) opcode_34: u64,
}

/// Evidence belongs to one ordered execution stream within one arm epoch.
/// The observer supplies only accepted packets, in their execution order.
pub(super) struct StreamoutEvidence {
    epoch: u64,
    through: u64,
    coverage_start: Option<u64>,
    disabled: [bool; 2],
    gap: bool,
    counts: StreamoutCounts,
}

impl StreamoutEvidence {
    pub(super) fn new(epoch: u64, before: u64) -> Self {
        Self { epoch, through: before, coverage_start: None, disabled: [false; 2],
            gap: false, counts: StreamoutCounts::default() }
    }

    pub(super) fn settled_packet(&mut self, cut: u64, opcode: u32, writes: impl IntoIterator<Item = StreamoutWrite>) {
        if self.through.checked_add(1) != Some(cut) { self.coverage_gap(); }
        self.through = cut;
        if opcode == STREAMOUT_BUFFER_UPDATE { self.counts.opcode_34 += 1; }
        for write in writes { self.write(write); }
    }

    fn write(&mut self, StreamoutWrite { space, register, game_value }: StreamoutWrite) {
        if space != Space::Ctx { return; }
        let Some(index) = STREAMOUT_REGISTERS.iter().position(|&reg| reg == register) else { return; };
        self.counts.writes[index] += 1;
        match game_value {
            Some(0) => self.disabled[index] = true,
            Some(_) => {
                self.disabled[index] = false;
                self.counts.violating += 1;
            }
            None => self.coverage_gap(),
        }
        if self.disabled == [true; 2] && self.coverage_start.is_none() && !self.gap {
            self.coverage_start = Some(self.through);
        }
    }

    /// A restore, skipped writer, or untracked adoption breaks the prefix.
    pub(super) fn coverage_gap(&mut self) { self.gap = true; }

    pub(super) fn counts(&self) -> StreamoutCounts { self.counts }

    pub(super) fn streamout_none(&self, epoch: u64, issue_prefix: u64) -> Result<(), &'static str> {
        let counts = self.counts();
        (epoch != 0 && epoch == self.epoch && issue_prefix == self.through
            && self.coverage_start.is_some_and(|start| start <= issue_prefix)
            && !self.gap && counts.violating == 0 && counts.opcode_34 == 0)
            .then_some(()).ok_or("streamout_unproven")
    }
}

// Independent of the existing setter census and the native-route arm. Both
// comparison sides collect and pay for the same hooks between FIRST and LAST.
static STREAMOUT_ACTIVE: AtomicU64 = AtomicU64::new(0);
const STREAMOUT_SHARDS: usize = 64;
static NEXT_SHARD: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct StreamoutCost {
    epoch: u64,
    calls: u64,
    ticks: u64,
    opcode_34: u64,
}

#[repr(align(64))]
struct CostShard(parking_lot::Mutex<StreamoutCost>);
static STREAMOUT_COST: [CostShard; STREAMOUT_SHARDS] = [const {
    CostShard(parking_lot::Mutex::new(StreamoutCost { epoch: 0, calls: 0, ticks: 0, opcode_34: 0 }))
}; STREAMOUT_SHARDS];

thread_local! {
    static STREAMOUT: RefCell<Option<StreamoutEvidence>> = const { RefCell::new(None) };
    static STREAMOUT_STAMP: Cell<Option<StreamoutStamp>> = const { Cell::new(None) };
    static COST_SHARD: usize = NEXT_SHARD.fetch_add(1, Relaxed) as usize % STREAMOUT_SHARDS;
}

pub(in crate::gpu) struct StreamoutScope(Option<StreamoutEvidence>);

pub(in crate::gpu) fn streamout_scope() -> StreamoutScope {
    // An independently executed chunk starts with inherited, unknown state.
    // Nested recording also breaks the parent's ordered prefix.
    let mut parent = STREAMOUT.replace(None);
    if let Some(parent) = &mut parent { parent.coverage_gap(); }
    StreamoutScope(parent)
}

impl Drop for StreamoutScope {
    fn drop(&mut self) { STREAMOUT.replace(self.0.take()); }
}

fn measure_streamout<T>(opcode_34: bool, observe: impl FnOnce(u64, &mut StreamoutEvidence) -> T) -> Option<T> {
    let epoch = STREAMOUT_ACTIVE.load(Acquire);
    if epoch == 0 { return None; }
    use crate::gpu::core2::tsc;
    let start = tsc();
    let result = STREAMOUT.with_borrow_mut(|state| {
        if state.as_ref().is_none_or(|state| state.epoch != epoch) {
            *state = Some(StreamoutEvidence::new(epoch, 0));
        }
        observe(epoch, state.as_mut().unwrap())
    });
    COST_SHARD.with(|&shard| {
        let mut cost = STREAMOUT_COST[shard].0.lock();
        if STREAMOUT_ACTIVE.load(Acquire) != epoch { return; }
        if cost.epoch != epoch {
            *cost = StreamoutCost { epoch, ..StreamoutCost::default() };
        }
        cost.calls += 1;
        cost.opcode_34 += u64::from(opcode_34);
        cost.ticks += tsc().saturating_sub(start);
    });
    Some(result)
}

#[derive(Clone, Copy)]
struct StreamoutStamp {
    epoch: u64,
    cut: u64,
    draw: Option<u64>,
}

pub(in crate::gpu) struct StreamoutPacket(Option<StreamoutStamp>);

pub(in crate::gpu) fn streamout_packet(opcode: u32, header: u32, at: u64) -> StreamoutPacket {
    let stamp = measure_streamout(opcode == STREAMOUT_BUFFER_UPDATE, |epoch, state| {
        if header & 1 != 0 || !streamout_accounted(opcode) { state.coverage_gap(); }
        state.settled_packet(state.through + 1, opcode, []);
        let draw = (opcode == op::DRAW_INDEX_INDIRECT).then_some(at);
        StreamoutStamp { epoch, cut: state.through, draw }
    });
    StreamoutPacket(STREAMOUT_STAMP.replace(stamp))
}

impl Drop for StreamoutPacket {
    fn drop(&mut self) { STREAMOUT_STAMP.set(self.0); }
}

pub(super) fn streamout_at(epoch: u64, at: u64) -> bool {
    let Some(stamp) = STREAMOUT_STAMP.get() else { return false; };
    epoch == stamp.epoch && stamp.draw == Some(at) && STREAMOUT_ACTIVE.load(Acquire) == epoch
        && STREAMOUT.with_borrow(|state| state.as_ref().is_some_and(|state| state.streamout_none(epoch, stamp.cut).is_ok()))
}

pub(in crate::gpu) fn streamout_gap() {
    measure_streamout(false, |_, state| state.coverage_gap());
}

#[inline]
pub(in crate::gpu) fn streamout_write(space: Space, register: u32, game_value: Option<u32>) {
    if space == Space::Ctx && STREAMOUT_REGISTERS.contains(&register) {
        measure_streamout(false, |epoch, state| {
            // A packet can start before FIRST and finish inside the window.
            // Its writes cannot establish coverage without its header and cut.
            let game_value = STREAMOUT_STAMP.get().filter(|stamp| stamp.epoch == epoch && stamp.cut == state.through)
                .and(game_value);
            state.write(StreamoutWrite { space, register, game_value });
        });
    }
}

#[inline]
pub(in crate::gpu) fn streamout_address(address: u32, game_value: Option<u32>) {
    use crate::gpu::cp::CTX_BASE;
    let address = if (1..=0xffff).contains(&address) { address * 4 } else { address };
    if (CTX_BASE..0x30000).contains(&address) {
        streamout_write(Space::Ctx, (address - CTX_BASE) / 4, game_value);
    }
}

/// Unknown writers, resets and rewinds break coverage. The decoded CP paths
/// supply the actual writes for the accounted context setters and copies.
fn streamout_accounted(opcode: u32) -> bool {
    matches!(opcode,
        op::NOP | op::SET_BASE | op::INDEX_BUFFER_SIZE | op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT
        | op::SET_PREDICATION | op::COND_EXEC | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
        | op::INDEX_BASE | op::DRAW_INDEX_2 | op::INDEX_TYPE | op::DRAW_INDIRECT_MULTI
        | op::DRAW_INDEX_AUTO | op::NUM_INSTANCES | op::DRAW_INDEX_OFFSET_2 | op::WRITE_DATA
        | op::DRAW_INDEX_INDIRECT_MULTI | op::WAIT_REG_MEM | op::COPY_DATA | op::PFP_SYNC_ME
        | op::EVENT_WRITE | op::RELEASE_MEM | op::DMA_DATA | op::ACQUIRE_MEM | op::LOAD_UCONFIG_REG
        | op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_OFFSET
        | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX | op::WAIT_REG_MEM64 | op::SET_SH_REG_INDEX
        | op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | STREAMOUT_BUFFER_UPDATE)
}

pub(super) fn streamout_stop() { STREAMOUT_ACTIVE.store(0, Release); }

pub(super) fn render_streamout_cost(out: &mut String, label: &str, epoch: u64) {
    if !super::requested_at_boot() { return; }
    let mut totals = StreamoutCost::default();
    for shard in &STREAMOUT_COST {
        let cost = shard.0.lock();
        if cost.epoch != epoch { continue; }
        totals.calls += cost.calls;
        totals.ticks += cost.ticks;
        totals.opcode_34 += cost.opcode_34;
    }
    let StreamoutCost { calls, ticks, opcode_34, .. } = totals;
    let ns_total = ticks as f64 * 1e9 / crate::hle::kernel::time::tsc_hz().max(1) as f64;
    let ns_per_call = ns_total / calls.max(1) as f64;
    let _ = writeln!(out, "NPASS STREAMOUT_CENSUS_COST label={label} calls={calls} ns_total={ns_total:.3} ns_per_call={ns_per_call:.3} opcode_34={opcode_34}");
}

static ARMED: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static FINISHED: AtomicU64 = AtomicU64::new(0);
static STARTED_PACKETS: AtomicU64 = AtomicU64::new(0);
static FINISHED_PACKETS: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static OPEN_AT: AtomicU64 = AtomicU64::new(0);
static CLOSE_AT: AtomicU64 = AtomicU64::new(0);
static SETTLED: AtomicBool = AtomicBool::new(false);
static COUNTS: Counts = Counts::new();

pub(super) fn arm(epoch: u64, enabled: bool) {
    ARMED.store(if enabled { epoch } else { 0 }, Release);
    FINISHED.store(0, Relaxed);
}

pub(super) fn stop() {
    ARMED.store(0, Release);
    ACTIVE.store(0, Release);
}

pub(super) fn cut(epoch: u64, sequence: u64, first: u64, last: u64) {
    if last != 0 && (sequence == first || sequence == last) && super::requested_at_boot() {
        STREAMOUT_ACTIVE.store(if sequence == first { epoch } else { 0 }, Release);
    }
    if ARMED.load(Relaxed) != epoch || last == 0 { return; }
    if sequence == first {
        let start = STARTED_PACKETS.load(Acquire);
        let settled = IN_FLIGHT.load(Acquire) == 0 && start == FINISHED_PACKETS.load(Acquire);
        // No old writers can be admitted between the reset and publication.
        if settled {
            for cell in COUNTS.writes.iter().flatten().chain(&COUNTS.violating).chain(&COUNTS.clip_pairs)
                .chain([&COUNTS.bias_clamp, &COUNTS.line_width]).chain(&COUNTS.raw_writes)
            {
                cell.store(0, Relaxed);
            }
        }
        OPEN_AT.store(start, Relaxed);
        SETTLED.store(settled, Relaxed);
        ACTIVE.store(epoch, Release);
    } else if sequence == last {
        ACTIVE.store(0, Release);
        let end = STARTED_PACKETS.load(Acquire);
        let settled = IN_FLIGHT.load(Acquire) == 0 && end == FINISHED_PACKETS.load(Acquire);
        SETTLED.fetch_and(settled, Relaxed);
        CLOSE_AT.store(end, Relaxed);
        FINISHED.store(epoch, Release);
    }
}

pub(super) fn summary(armed: bool, epoch: u64, complete: bool) -> Summary {
    let totals = (armed && complete && FINISHED.load(Acquire) == epoch
        && SETTLED.load(Relaxed) && OPEN_AT.load(Relaxed) < CLOSE_AT.load(Relaxed))
        .then(|| COUNTS.read());
    Summary { armed, totals, walk: None }
}

pub(in crate::gpu) struct Packet;

impl Packet {
    #[inline]
    pub(in crate::gpu) fn begin() -> Option<Self> {
        let epoch = ACTIVE.load(Relaxed);
        if epoch == 0 { return None; }
        IN_FLIGHT.fetch_add(1, AcqRel);
        if ACTIVE.load(Acquire) != epoch {
            IN_FLIGHT.fetch_sub(1, Release);
            return None;
        }
        STARTED_PACKETS.fetch_add(1, Relaxed);
        Some(Self)
    }

    pub(in crate::gpu) fn write(&self, space: Space, register: u32, value: u32) {
        COUNTS.write(space, register, value);
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        FINISHED_PACKETS.fetch_add(1, Release);
        IN_FLIGHT.fetch_sub(1, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_bias_clamp_counts_zero_value_and_ignores_adjacent_scale() {
        // The live census shares its arm and cut counters across all CPs.
        const CHILD: &str = "NPASS_SETTER_LOAD_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let module = module_path!().split_once("::").unwrap().1;
            let test = format!("{module}::indirect_bias_clamp_counts_zero_value_and_ignores_adjacent_scale");
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(result.status.success(), "{}\n{}", String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr));
            return;
        }

        crate::mem::np12_unarmed_fixture(|address, _| {
            let mut cp = crate::gpu::cp::Cp::new("setter-fixture", false);
            for (epoch, field, register, value, hits) in [
                (1, Field::BiasClamp, 0x2df, 0, 1),
                (2, Field::BiasClamp, 0x2e0, 1.0f32.to_bits(), 0),
                (3, Field::LineWidth, 0x282, 0, 1),
                (4, Field::LineWidth, 0x283, 0, 0),
                (5, Field::LineWidth, 0x282, 8, 1),
            ] {
                // The fixture owns the mapped guest page for the LOAD pair.
                unsafe { std::ptr::copy_nonoverlapping([register, value].as_ptr(), address as *mut u32, 2); }
                arm(epoch, true);
                cut(epoch, 10, 10, 11);
                cp.load_context_pairs_fixture(address);
                assert_eq!(cp.reg(Space::Ctx, register), value);
                cut(epoch, 11, 10, 11);

                let mut out = String::new();
                summary(false, epoch, true).render(&mut out, "L");
                assert!(out.is_empty());
                summary(true, epoch, true).render(&mut out, "L");
                let name = field.name();
                let [reg] = REGISTERS[field as usize] else { unreachable!() };
                let row = format!("NPASS SETTER label=L field={name} regs={reg} writes={hits} violating={hits} reg_writes={reg}:{hits}");
                assert!(out.lines().any(|line| line == row), "missing {row} in:\n{out}");
                let total = format!("NPASS SETTER_TOTAL label=L fields=8 violating={hits} windows=1");
                assert!(out.lines().any(|line| line == total), "missing {total} in:\n{out}");
            }
            stop();
        });
    }

    fn streamout_write(register: u32, game_value: Option<u32>) -> StreamoutWrite {
        StreamoutWrite { space: Space::Ctx, register, game_value }
    }

    #[test]
    fn streamout_requires_two_game_disables_and_the_current_ordered_cut() {
        let mut evidence = StreamoutEvidence::new(7, 100);
        let refused = Err("streamout_unproven");
        evidence.settled_packet(101, 0x69, [streamout_write(0x2e5, Some(0))]);
        assert_eq!(evidence.streamout_none(7, 101), refused);
        evidence.settled_packet(102, 0x69, [streamout_write(0x2e6, Some(0))]);
        evidence.settled_packet(103, 0x10, []);
        assert_eq!(evidence.streamout_none(7, 103), Ok(()));
        assert_eq!(evidence.streamout_none(7, 102), refused);
        assert_eq!(evidence.streamout_none(7, 104), refused);
        assert_eq!(evidence.streamout_none(8, 103), refused);
        assert_eq!(evidence.counts(), StreamoutCounts { writes: [1, 1], violating: 0, opcode_34: 0 });
    }

    #[test]
    fn streamout_refuses_unsettled_sources_and_counts_repeated_updates() {
        let clean = || {
            let mut evidence = StreamoutEvidence::new(7, 100);
            evidence.settled_packet(101, 0x69, STREAMOUT_REGISTERS.map(|reg| streamout_write(reg, Some(0))));
            evidence
        };
        let refused = Err("streamout_unproven");
        for register in STREAMOUT_REGISTERS {
            let mut evidence = clean();
            evidence.settled_packet(102, 0x40, [streamout_write(register, None)]);
            assert_eq!(evidence.streamout_none(7, 102), refused);
            let mut evidence = clean();
            evidence.settled_packet(102, 0x69, [streamout_write(register, Some(1))]);
            evidence.settled_packet(103, 0x69, [streamout_write(register, Some(0))]);
            assert_eq!(evidence.counts().violating, 1);
            assert_eq!(evidence.streamout_none(7, 103), refused);
        }
        let mut evidence = clean();
        evidence.settled_packet(102, 0x34, []);
        evidence.settled_packet(103, 0x34, []);
        assert_eq!(evidence.counts().opcode_34, 2);
        assert_eq!(evidence.streamout_none(7, 103), refused);
        let mut evidence = clean();
        evidence.coverage_gap();
        assert_eq!(evidence.streamout_none(7, 101), refused);
        let mut evidence = clean();
        evidence.settled_packet(103, 0x10, []);
        assert_eq!(evidence.streamout_none(7, 103), refused);
    }

    #[test]
    fn raw_state_reset_needs_a_complete_census_without_a_write() {
        let counts = Counts::new();
        for (register, reset) in RAW_RESETS.into_iter().chain([(0x282, LINE_WIDTH_RESET)]) {
            assert_eq!(Summary::default().raw_reset(register), None);
            assert_eq!(Summary { armed: true, totals: None, walk: None }.raw_reset(register), None);
            assert_eq!(Summary { armed: true, totals: Some(counts.read()), walk: None }.raw_reset(register), Some(reset));
            counts.write(Space::Ctx, register, reset);
            assert_eq!(Summary { armed: true, totals: Some(counts.read()), walk: None }.raw_reset(register), None);
        }
    }

    #[test]
    fn counts_each_violating_setter_and_guards_reset_values() {
        let counts = Counts::new();
        let summary = |armed| Summary { armed, totals: Some(counts.read()), walk: None };
        for (field, space, reg, value) in [
            (Field::Restart, Space::Uc, 0x24b, 0),
            (Field::SampleMask, Space::Ctx, 0x30f, u32::MAX),
            (Field::AlphaToCoverage, Space::Ctx, 0x2dc, 0),
            (Field::DepthClamp, Space::Ctx, 0x003, 1 << 16),
            (Field::LogicOp, Space::Ctx, 0x202, 0xcd << 16),
            (Field::Discard, Space::Ctx, 0x204, 1 << 22),
        ] {
            assert_eq!(summary(false).allow(field), Err("console_reset_census_off"));
            assert_eq!(summary(true).allow(field), Ok(()));
            counts.write(space, reg, value);
            assert_eq!(summary(true).allow(field), Err("console_reset_setter_seen"));
        }
        counts.write(Space::Ctx, 0x204, 1 << 27);
        counts.write(Space::Ctx, 0x204, 1 << 26);
        counts.write(Space::Ctx, 0x204, (1 << 26) | (1 << 27));
        counts.write(Space::Ctx, 0x202, 0xcc << 16);
        counts.write(Space::Ctx, 0x003, 1 << 29);
        counts.write(Space::Ctx, 0x24b, 1);
        assert_eq!(counts.read().clip_pairs, [1; 4]);
        assert_eq!(counts.read().violating, [1, 1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(counts.read().writes[Field::LogicOp as usize], [2, 0]);
        assert_eq!(counts.read().writes[Field::Restart as usize], [1, 0]);
    }

    #[test]
    fn a_walk_types_only_the_discard_row_and_only_from_its_proved_clip_word() {
        // The title's closed-window word and an open one, both with DX_RASTERIZATION_KILL clear.
        for word in [0x0408_0000, 0x0008_0000] {
            let walk = WalkFacts::clip_word(Ok(word));
            // Positive: the walk's own word proves the discard reset holds with the census off.
            assert_eq!(Summary::default().with_walk(walk).allow(Field::Discard), Ok(()));
            // The census is not reset or rewritten by the walk: its other rows keep their answers.
            assert_eq!(Summary::default().with_walk(walk).allow(Field::Restart), Err("console_reset_census_off"));
            assert_eq!(Summary::fixture(Some(Field::SampleMask)).with_walk(walk).allow(Field::SampleMask),
                Err("console_reset_setter_seen"));
            for field in [Field::Restart, Field::SampleMask, Field::AlphaToCoverage, Field::DepthClamp, Field::LogicOp] {
                assert_eq!(walk.allow(field), None, "{field:?} has no walk source");
            }
        }
        // Negative: a set kill bit refuses even beside a clean census.
        let killed = WalkFacts::clip_word(Ok(0x0448_0000));
        assert_eq!(Summary::fixture(None).with_walk(killed).allow(Field::Discard), Err("console_reset_title_differs"));
        // An unproved word proves nothing: the census answers exactly as without the walk.
        let unproved = WalkFacts::clip_word(Err("depth_clip_window_unrouted"));
        for census in [Summary::default(), Summary::fixture(None), Summary::fixture(Some(Field::Discard))] {
            assert_eq!(census.with_walk(unproved).allow(Field::Discard), census.allow(Field::Discard));
        }
        assert_eq!(Summary::default().with_walk(unproved).allow(Field::Discard), Err("console_reset_census_off"));
    }

    #[test]
    fn a_walks_routed_restart_word_answers_the_restart_row_without_the_census() {
        let clip = WalkFacts::clip_word(Err("depth_clip_window_unrouted"));
        // Positive: RESET_EN clear, with and without MATCH_ALL_BITS, holds the reset row whatever
        // the census says, a census that saw a setter included.
        for word in [0, 2] {
            let walk = clip.with_restart(Ok(word));
            for census in [Summary::default(), Summary::fixture(None), Summary::fixture(Some(Field::Restart))] {
                assert_eq!(census.with_walk(walk).allow(Field::Restart), Ok(()), "{word:#x}");
            }
            // Only the restart row gains an answer; discard keeps the clip word's.
            assert_eq!(walk.allow(Field::Discard), None);
            for field in [Field::SampleMask, Field::AlphaToCoverage, Field::DepthClamp, Field::LogicOp] {
                assert_eq!(walk.allow(field), None, "{field:?}");
            }
        }
        // Negative: a title that restarts is not the reset row, even beside a clean census.
        for word in [1, 3] {
            assert_eq!(Summary::fixture(None).with_walk(clip.with_restart(Ok(word))).allow(Field::Restart),
                Err("console_reset_title_differs"));
        }
        // Bits outside the two fields, or no proved word, refuse by the walk's own name, never by the census.
        assert_eq!(Summary::fixture(None).with_walk(clip.with_restart(Ok(4))).allow(Field::Restart),
            Err(RESTART_WORD_UNCONVERTED));
        assert_eq!(Summary::fixture(None).with_walk(clip.with_restart(Err("primitive_restart_window_unrouted")))
            .allow(Field::Restart), Err("primitive_restart_window_unrouted"));
        // Control: no routed evidence leaves the census in charge exactly as before.
        assert_eq!(Summary::default().with_walk(clip).allow(Field::Restart), Err("console_reset_census_off"));
        assert_eq!(Summary::fixture(None).with_walk(clip).allow(Field::Restart), Ok(()));
        // The discard fact is unchanged by a restart word.
        let both = WalkFacts::clip_word(Ok(0x0408_0000)).with_restart(Ok(1));
        assert_eq!(Summary::default().with_walk(both).allow(Field::Discard), Ok(()));
    }
}
