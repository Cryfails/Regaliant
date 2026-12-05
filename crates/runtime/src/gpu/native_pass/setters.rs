//! Explicit register writes between the accepted flip cuts.

use std::fmt::Write;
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
        Self { armed: true, totals: Some(counts.read()) }
    }

    pub(super) fn allow(self, field: Field) -> Result<(), &'static str> {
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
const STREAMOUT_REGISTERS: [u32; 2] = [0x2e5, 0x2e6];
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
        for StreamoutWrite { space, register, game_value } in writes {
            if space != Space::Ctx { continue; }
            let Some(index) = STREAMOUT_REGISTERS.iter().position(|&reg| reg == register) else { continue; };
            self.counts.writes[index] += 1;
            match game_value {
                Some(0) => self.disabled[index] = true,
                Some(_) => {
                    self.disabled[index] = false;
                    self.counts.violating += 1;
                }
                None => self.coverage_gap(),
            }
        }
        if self.disabled == [true; 2] && self.coverage_start.is_none() && !self.gap {
            self.coverage_start = Some(cut);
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
    Summary { armed, totals }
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
            assert_eq!(Summary { armed: true, totals: None }.raw_reset(register), None);
            assert_eq!(Summary { armed: true, totals: Some(counts.read()) }.raw_reset(register), Some(reset));
            counts.write(Space::Ctx, register, reset);
            assert_eq!(Summary { armed: true, totals: Some(counts.read()) }.raw_reset(register), None);
        }
    }

    #[test]
    fn counts_each_violating_setter_and_guards_reset_values() {
        let counts = Counts::new();
        let summary = |armed| Summary { armed, totals: Some(counts.read()) };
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
}
