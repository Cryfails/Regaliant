use rdna::{Enc, Inst};

/// What a pixel program whose control flow `prove_pixel` verified exports to each colour slot (the depth and the colour
/// overwrite proofs read it: `covers_color`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pixel {
    packed: [u8; 8],
    unpacked: [u8; 8],
}

impl Pixel {
    pub(super) fn export(&mut self, i: &Inst) {
        // A no-write export (`export_enable_empty_color_no_write`) stores nothing to its slot: the value an earlier export left there stays.
        if i.enc != Enc::Exp || i.exp_target() >= 8 || rdna::translate::export_writes_nothing(i) {
            return;
        }
        let slot = i.exp_target() as usize;
        let en = i.exp_en() as u8;
        // RDNA 2 ISA §11.1, Table 56: unpacked EN enables VSRC0..3. Packed EN=3 enables RG, EN=C
        // enables BA, and EN=F enables both. The translated MRT store replaces its vector at each EXP,
        // so only the final reachable store to a slot can prove the value left there (translate/mem.rs).
        if i.exp_compr() {
            self.packed[slot] = if matches!(en, 3 | 12 | 15) { en } else { 0 };
            self.unpacked[slot] = 0;
        } else {
            self.packed[slot] = 0;
            self.unpacked[slot] = en;
        }
    }

    pub fn covers_color(&self, slot: usize, format: u8, enabled: u8, required: u8) -> bool {
        // SPI_SHADER_EX_FORMAT (gfx103.json): ZERO, 32_R, 32_GR, 32_AR, five packed ABGR
        // formats, and 32_ABGR. A mismatched COMPR or a reserved format supplies no evidence.
        let exported = match format {
            1 => self.unpacked[slot] & 0b0001,
            2 => self.unpacked[slot] & 0b0011,
            3 => self.unpacked[slot] & 0b1001,
            4..=8 => self.packed[slot],
            9 => self.unpacked[slot],
            _ => 0,
        };
        required != 0 && (exported & enabled) & required == required
    }

    /// Test builds only: a program that exports to `slot` with these EN bits (packed: COMPR set).
    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn test_export(mut self, slot: usize, compr: bool, en: u8) -> Self {
        if compr {
            self.packed[slot] = en;
            self.unpacked[slot] = 0;
        } else {
            self.unpacked[slot] = en;
            self.packed[slot] = 0;
        }
        self
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn test_mrt0() -> Self {
        let mut pixel = Self::default();
        pixel.packed[0] = 15;
        pixel
    }
}
