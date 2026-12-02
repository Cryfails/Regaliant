//! Shader declarations from the title's successful bundle registration.

const PIXEL: u8 = 1;
const VERTEX: u8 = 2;
const HEADER_BYTES: usize = 0x60;
const MAX_EXTENT: u32 = 2 * 1024 * 1024;
const MAX_SEMANTICS: usize = 32;

const PS_WAVE: u32 = 0x1b6;
const VS_WAVE: u32 = 0x2d5;
const PS_INPUT_ADDR: u32 = 0x1b4;
const COLOR_FORMAT: u32 = 0x1c5;
const EXPORT_CONTROL: u32 = 0x203;
const Z_FORMAT: u32 = 0x1c4;

// RPERF-D095. One group contains both export-control and Z-format inputs.
pub(super) const HEADER_PAIR_GROUPS: usize = 5;
pub(super) const HEADER_PAIR_REGISTERS: [u32; 6] = [
    PS_WAVE, VS_WAVE, PS_INPUT_ADDR, COLOR_FORMAT, EXPORT_CONTROL, Z_FORMAT,
];
const PS_PAIRS: [u32; 5] = [PS_WAVE, PS_INPUT_ADDR, COLOR_FORMAT, EXPORT_CONTROL, Z_FORMAT];

type Read<'a> = dyn Fn(u64, &mut [u8]) -> Option<()> + 'a;

fn bytes<const N: usize>(read: &Read<'_>, base: u64, offset: u64) -> Option<[u8; N]> {
    let mut result = [0; N];
    read(base.checked_add(offset)?, &mut result)?;
    Some(result)
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

fn address(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

fn half(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    header: u64,
    entry: u64,
    size: u32,
    header_size: u32,
    stage: u8,
}

impl Layout {
    fn decode(header: u64, data: &[u8; HEADER_BYTES]) -> Option<Self> {
        let entry = address(data, 0x10);
        let size = word(data, 0x44);
        let header_size = word(data, 0x40);
        let stage = data[0x5a];
        let aligned_size = (u64::from(size) + 0xff) & !0xff;
        if word(data, 0) != 0x3433_3231 || word(data, 4) != 0x18
            || stage > VERTEX || !(1..=MAX_EXTENT).contains(&size)
            || !(HEADER_BYTES as u32..=MAX_EXTENT).contains(&header_size)
            || header & 0xff != 0 || entry == 0
            || header.checked_sub(aligned_size) != Some(entry)
        {
            return None;
        }
        header.checked_add(u64::from(header_size))?;
        Some(Self { header, entry, size, header_size, stage })
    }

    fn contains(self, ptr: u64, len: usize) -> bool {
        ptr >= self.header + HEADER_BYTES as u64
            && ptr.checked_add(len as u64).is_some_and(|end| {
                end <= self.header + u64::from(self.header_size)
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pair {
    #[default]
    Missing,
    Value(u32),
    Unreadable,
}

impl Pair {
    fn see(&mut self, value: Option<u32>) {
        *self = match (*self, value) {
            (Self::Missing, Some(value)) => Self::Value(value),
            (Self::Value(prior), Some(value)) if prior == value => Self::Value(value),
            _ => Self::Unreadable,
        };
    }

    fn get(self) -> Option<u32> {
        match self {
            Self::Value(value) => Some(value),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExportKinds {
    depth: bool,
    stencil_test: bool,
    stencil_op: bool,
    coverage_to_mask: bool,
    sample_mask: bool,
    z_format: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HeaderPairs {
    wave: Option<u8>,
    input_address: Option<u32>,
    color_formats: Option<[u8; 8]>,
    early_tests: Option<bool>,
    exports: Option<ExportKinds>,
}

const fn wave(value: u32, wave32_bit: u32) -> u8 {
    if value & (1 << wave32_bit) == 0 { 64 } else { 32 }
}

fn pixel_pairs(layout: Layout, list: u64, count: u8, read: &Read<'_>) -> HeaderPairs {
    if count == 0 || list & 3 != 0 || !layout.contains(list, usize::from(count) * 8) {
        return HeaderPairs::default();
    }
    let mut pairs = [Pair::Missing; PS_PAIRS.len()];
    for index in 0..u64::from(count) {
        let offset = index * 8;
        let Some(reg) = bytes(read, list, offset).map(u32::from_le_bytes) else {
            // An unreadable ID could be a conflicting definition of any member.
            return HeaderPairs::default();
        };
        if let Some(index) = PS_PAIRS.iter().position(|&id| id == reg) {
            pairs[index].see(bytes(read, list, offset + 4).map(u32::from_le_bytes));
        }
    }
    let [control, address, colors, exports, z] = pairs.map(Pair::get);
    HeaderPairs {
        wave: control.map(|value| wave(value, 15)),
        input_address: address,
        color_formats: colors.and_then(|value| {
            let formats = std::array::from_fn(|slot| ((value >> (4 * slot)) & 0xf) as u8);
            formats.iter().all(|&format| format <= 9).then_some(formats)
        }),
        early_tests: exports.map(|value| value & (1 << 12) != 0),
        exports: exports.zip(z).and_then(|(flags, z)| {
            let z_format = (z & 0xf) as u8;
            if z_format > 9 || (flags & 0x107 != 0 && z_format == 0) {
                return None;
            }
            Some(ExportKinds {
                depth: flags & 1 != 0,
                stencil_test: flags & 2 != 0,
                stencil_op: flags & 4 != 0,
                coverage_to_mask: flags & (1 << 7) != 0,
                sample_mask: flags & (1 << 8) != 0,
                z_format,
            })
        }),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Semantics {
    words: [u32; MAX_SEMANTICS],
    count: u8,
}

impl Semantics {
    fn read(layout: Layout, ptr: u64, count: u32, read: &Read<'_>) -> Option<Self> {
        let count = count as usize;
        if count > MAX_SEMANTICS {
            return None;
        }
        let mut raw = [0; MAX_SEMANTICS * 4];
        let len = count * 4;
        if len != 0 {
            if ptr & 3 != 0 || !layout.contains(ptr, len) {
                return None;
            }
            read(ptr, &mut raw[..len])?;
        }
        Some(Self { words: std::array::from_fn(|i| word(&raw, i * 4)), count: count as u8 })
    }

    fn entries(&self) -> &[u32] {
        &self.words[..usize::from(self.count)]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Interpolant {
    location: Option<u8>,
    default_value: u8,
    flat: bool,
    halves: u8,
    high_default: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Interpolation {
    slots: [Interpolant; MAX_SEMANTICS],
    count: u8,
}

fn interpolation(vertex: Semantics, pixel: Semantics) -> Interpolation {
    let mut slots = [Interpolant::default(); MAX_SEMANTICS];
    for (&input, slot) in pixel.entries().iter().zip(&mut slots) {
        let output = vertex.entries().iter().find(|&&output| output & 0xff == input & 0xff);
        let halves = ((input >> 20) & 3) as u8;
        let high_missing = halves & 2 != 0 && output.is_none_or(|&v| v & (1 << 21) == 0);
        *slot = Interpolant {
            location: output.map(|&v| ((v >> 8) & 0x1f) as u8),
            default_value: ((input >> 28) & 3) as u8,
            flat: input & ((1 << 22) | (1 << 24)) != 0,
            halves,
            high_default: high_missing.then_some(((input >> 30) & 3) as u8),
        };
    }
    Interpolation { slots, count: pixel.count }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UserRange {
    start: u16,
    end: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Declaration {
    layout: Layout,
    user_range: Option<UserRange>,
    modifier: Option<u64>,
    semantics: Option<Semantics>,
    pairs: HeaderPairs,
}

impl Declaration {
    fn read(layout: Layout, data: &[u8; HEADER_BYTES], read: &Read<'_>) -> Self {
        let specials = address(data, 0x28);
        let specials_valid = half(data, 0x58) == 0x30 && layout.contains(specials, 0x30);
        let user_range = if specials_valid {
            bytes::<4>(read, specials, 0x14).and_then(|raw| {
                let start = half(&raw, 0);
                let end = half(&raw, 2);
                (start <= end && end <= 32).then_some(UserRange { start, end })
            })
        } else {
            None
        };
        let mut declaration = Self {
            layout, user_range, modifier: None, semantics: None, pairs: HeaderPairs::default(),
        };
        match layout.stage {
            VERTEX => {
                declaration.semantics = Semantics::read(
                    layout, address(data, 0x38), u32::from(half(data, 0x56)), read,
                );
                if specials_valid {
                    declaration.modifier = bytes(read, specials, 0x18).map(u64::from_le_bytes);
                    declaration.pairs.wave = bytes::<8>(read, specials, 8).and_then(|pair| {
                        (word(&pair, 0) == VS_WAVE).then(|| wave(word(&pair, 4), 22))
                    });
                }
            }
            PIXEL => {
                declaration.semantics = Semantics::read(
                    layout, address(data, 0x30), word(data, 0x50), read,
                );
                declaration.pairs = pixel_pairs(layout, address(data, 0x18), data[0x5b], read);
            }
            _ => {}
        }
        declaration
    }
}

// The title's decoder at +1d0a820. A readable absence compares as zero.
fn instance_location(modifier: u64) -> u32 {
    if modifier & 0x14 == 4 { 0x8c + ((modifier >> 19) & 0x1f) as u32 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: u64 = 0x3000;
    const A: u64 = 0x2e00;
    const SPECIALS: usize = 0x60;
    const CX: usize = 0x100;
    const SEMANTICS: usize = 0xa0;
    const SH: u64 = H + 0x180;
    const MATERIAL_PS: usize = 17_629;
    const MATERIAL_VS: usize = 17_629;
    const MATERIAL_CS: usize = 885;
    const EARLY_PS: usize = 465;
    const OTHER_RECORDS: usize = 11_631;

    struct Header([u8; 0x200]);

    impl Header {
        fn new(stage: u8) -> Self {
            let mut h = Self([0; 0x200]);
            h.put(0, 0x3433_3231);
            h.put(4, 0x18);
            h.ptr(0x10, A);
            h.ptr(0x18, H + CX as u64);
            h.ptr(0x20, SH);
            h.ptr(0x28, H + SPECIALS as u64);
            h.put(0x40, 0x200);
            h.put(0x44, 0x180);
            h.0[0x58] = 0x30;
            h.0[0x5a] = stage;
            h.0[SPECIALS + 0x16] = if stage == VERTEX { 3 } else { 2 };
            if stage == VERTEX {
                h.put(SPECIALS + 8, VS_WAVE);
                h.ptr(SPECIALS + 0x18, 0x4010_0004);
            }
            h
        }

        fn put(&mut self, at: usize, word: u32) {
            self.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }

        fn ptr(&mut self, at: usize, value: u64) {
            self.0[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn cx(&mut self, pairs: &[(u32, u32)]) {
            self.0[0x5b] = pairs.len() as u8;
            for (i, &(reg, value)) in pairs.iter().enumerate() {
                self.put(CX + 8 * i, reg);
                self.put(CX + 8 * i + 4, value);
            }
        }

        fn pixel(early: bool, colors: u32) -> Self {
            let mut h = Self::new(PIXEL);
            h.cx(&[
                (Z_FORMAT, 0), (COLOR_FORMAT, colors), (0x1b3, 0xabad1dea),
                (PS_INPUT_ADDR, 0x102), (PS_WAVE, 0), (0x1b8, 0xabad1dea),
                (EXPORT_CONTROL, u32::from(early) << 12), (0x8f, 0xabad1dea),
                (0x310, 0xabad1dea),
            ]);
            h
        }

        fn decode(&self) -> Option<Declaration> {
            let fixed = self.0[..HEADER_BYTES].try_into().unwrap();
            let layout = Layout::decode(H, fixed)?;
            Some(Declaration::read(layout, fixed, &|at, out| {
                let lo = usize::try_from(at.checked_sub(H)?).ok()?;
                let hi = lo.checked_add(out.len())?;
                assert!(hi <= (SH - H) as usize, "attempt to read the SH list or code");
                if (CX..CX + usize::from(self.0[0x5b]) * 8).contains(&lo) && (lo - CX) % 8 == 4 {
                    assert!(PS_PAIRS.contains(&word(&self.0, lo - 4)), "unapproved CX value");
                }
                out.copy_from_slice(self.0.get(lo..hi)?);
                Some(())
            }))
        }
    }

    #[test]
    fn trace_5b_material_fixtures_and_census_totals() {
        // TRACE-5B gives the material stage counts and the early-PS split.
        // The particle/engine population has no per-selector histogram.
        assert_eq!(MATERIAL_PS + MATERIAL_VS + MATERIAL_CS, 36_143);
        assert_eq!(MATERIAL_PS + MATERIAL_VS + MATERIAL_CS + OTHER_RECORDS, 47_774);
        assert_eq!(HEADER_PAIR_GROUPS, 5);
        assert_eq!(HEADER_PAIR_REGISTERS, [0x1b6, 0x2d5, 0x1b4, 0x1c5, 0x203, 0x1c4]);
        let mut early_count = 0;
        for i in 0..MATERIAL_PS {
            let formats = [0x4, 0x41111, 0x94, 0x441111, 0x0];
            let color = formats[i % formats.len()];
            let ps = Header::pixel(i < EARLY_PS, color).decode().unwrap();
            assert_eq!(ps.layout.entry, A);
            assert_eq!(ps.pairs.wave, Some(64));
            assert_eq!(ps.pairs.input_address, Some(0x102));
            let packed = ps.pairs.color_formats.unwrap().into_iter().enumerate()
                .fold(0, |word, (slot, format)| word | (u32::from(format) << (4 * slot)));
            assert_eq!(packed, color);
            early_count += usize::from(ps.pairs.early_tests.unwrap());
        }
        assert_eq!(early_count, EARLY_PS);
        let vs = Header::new(VERTEX).decode().unwrap();
        assert_eq!(vs.pairs.wave, Some(64));
        assert_eq!(instance_location(vs.modifier.unwrap()), 0x8e);
        assert_eq!(Header::new(0).decode().unwrap().pairs, HeaderPairs::default());
    }

    #[test]
    fn exact_wave_and_export_bits_and_invalid_selectors() {
        let mut ps = Header::new(PIXEL);
        ps.cx(&[
            (PS_WAVE, (1 << 14) | (1 << 16)), (PS_INPUT_ADDR, 0x8020),
            (COLOR_FORMAT, 0x9876_5432), (EXPORT_CONTROL, (1 << 11) | (1 << 13)),
            (Z_FORMAT, 0x90),
        ]);
        let decoded = ps.decode().unwrap().pairs;
        assert_eq!(decoded.wave, Some(64));
        assert_eq!(decoded.color_formats, Some([2, 3, 4, 5, 6, 7, 8, 9]));
        assert_eq!(decoded.early_tests, Some(false));
        assert_eq!(decoded.exports.unwrap().z_format, 0);
        ps.put(CX + 4, 1 << 15);
        ps.put(CX + 8 * 3 + 4, 0x1187);
        ps.put(CX + 8 * 4 + 4, 9);
        let decoded = ps.decode().unwrap().pairs;
        assert_eq!(decoded.wave, Some(32));
        assert_eq!(decoded.early_tests, Some(true));
        assert_eq!(decoded.exports, Some(ExportKinds {
            depth: true, stencil_test: true, stencil_op: true,
            coverage_to_mask: true, sample_mask: true, z_format: 9,
        }));
        ps.put(CX + 8 * 4 + 4, 0xa);
        assert_eq!(ps.decode().unwrap().pairs.exports, None);
        let mut vs = Header::new(VERTEX);
        vs.put(SPECIALS + 12, (1 << 21) | (1 << 23));
        assert_eq!(vs.decode().unwrap().pairs.wave, Some(64));
        vs.put(SPECIALS + 12, 1 << 22);
        assert_eq!(vs.decode().unwrap().pairs.wave, Some(32));
        vs.put(SPECIALS + 8, 0x2d6);
        assert_eq!(vs.decode().unwrap().pairs.wave, None);
    }

    #[test]
    fn missing_and_conflicting_pairs_are_not_readable() {
        let mut ps = Header::new(PIXEL);
        ps.cx(&[(PS_WAVE, 0), (PS_WAVE, 1 << 15), (COLOR_FORMAT, 0xf)]);
        assert_eq!(ps.decode().unwrap().pairs, HeaderPairs::default());
        ps.cx(&[(PS_WAVE, 0), (PS_WAVE, 0)]);
        assert_eq!(ps.decode().unwrap().pairs.wave, Some(64));
        ps.0[0x5b] = u8::MAX;
        assert_eq!(ps.decode().unwrap().pairs, HeaderPairs::default());
        ps.ptr(0x10, A + 0x100);
        assert!(ps.decode().is_none());
    }

    #[test]
    fn instance_uses_the_title_slot_and_distinguishes_absence() {
        let mut vs = Header::new(VERTEX);
        vs.ptr(SPECIALS + 0x18, (7 << 19) | 4);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), Some(0x93));
        vs.ptr(SPECIALS + 0x18, (7 << 19) | 0x14);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), Some(0));
        vs.ptr(0x28, 0);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), None);
    }

    #[test]
    fn interpolation_changes_with_the_vertex_partner() {
        let mut ps = Header::pixel(false, 0);
        ps.put(0x50, 1);
        ps.ptr(0x30, H + SEMANTICS as u64);
        ps.put(SEMANTICS, 17 | (2 << 20) | (1 << 24) | (1 << 28) | (3 << 30));
        let mut vs = Header::new(VERTEX);
        vs.0[0x56] = 1;
        vs.ptr(0x38, H + SEMANTICS as u64);
        vs.put(SEMANTICS, 17 | (6 << 8) | (2 << 20));
        let ps = ps.decode().unwrap().semantics.unwrap();
        let first = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(first.slots[0], Interpolant {
            location: Some(6), default_value: 1, flat: true, halves: 2, high_default: None,
        });
        vs.put(SEMANTICS, 17 | (11 << 8));
        let second = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(second.slots[0].location, Some(11));
        assert_eq!(second.slots[0].high_default, Some(3));
        vs.put(SEMANTICS, 18 | (11 << 8));
        let missing = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(missing.slots[0].location, None);
        assert_eq!(missing.slots[0].default_value, 1);
    }
}
