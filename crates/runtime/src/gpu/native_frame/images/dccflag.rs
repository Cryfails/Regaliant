//! One compressed-surface rule at every check, and the compression flag set before the first check of a texture use (fdccflag2).
//!
//! A surface is compressed when its frame-start hole says so (`Entry::metadata`: DCC or HTILE metadata held the contents when the frame
//! began) or when a use of it said its compression is on (`Entry::dcc`: T# word 6 bit 21 `Compression Enable`, RDNA2 ISA Table 45, or the
//! DCC or HTILE registers of a target; set for the surface's life, `NativeImages::note_compression`). A proven or saved start leaves
//! `metadata` false, so a check that tests it alone lets such a surface through: [`Entry::compressed`] is the one test every check makes
//! (`refill_plan`, `refill_mark`, and the sync of the surface's bytes to the arena in `guestsync.rs`).
//!
//! The flag is set before the first check of the use that says it: `texture_used` checks the cells the arena holds newer bytes of
//! (`refill_for_texture`) before the surface is resolved, and the old order noted the T#'s flag only after that check, so the first use of a
//! surface as a compressed texture was checked as plain. [`NativeImages::note_texture_compression`] notes it first.
//!
//! Every site that decides whether a surface is compressed calls it (fdccflag3): `refill_plan`, `refill_mark` and the sync check in
//! `guestsync.rs` (fdccflag2), the whole-memory fill ([`NativeImages::fill_clear_bases`], `memory_filled` in `images.rs`) and the first touch
//! of a surface in a frame ([`NativeImages::touch_refilled`], `touch` in `ledger.rs`). A fill over a compressed surface's memory is a write
//! of the console's compressed bytes (the same bytes the sync check refuses), not a clear of its texels, so such a surface is never cleared
//! as plain by one. The sites that stay on `Entry::metadata` mean the frame-start hole itself, not compression: the field's own declaration
//! (`images.rs`), the hole's definition (`create.rs`: `start_hole.is_some()`), the
//! start hole a replacement of a surface inherits (`planes.rs`: the hole is a fact of the frame's start; the compression flag lasts the
//! surface life and is not a hole), and this rule. `touch`'s `metadata` argument is the use's own registers, not an entry test. The
//! `no_entry_metadata_test_outside_the_hole_sites` test fails when a metadata test appears anywhere else.
//!
//! Cost per texture or storage bind: one test of a T# word; when `Compression Enable` is set, one T# base decode and one lookup (the
//! lookup `note_compression` already makes). No CPU or GPU work per draw beyond that, nothing is recorded.

use super::*;

impl Entry {
    /// The surface's data bytes are the console's compressed bytes, not texels: its frame-start hole says so, or a use did.
    pub(super) fn compressed(&self) -> bool {
        self.metadata || self.dcc
    }
}

impl NativeImages {
    /// The surfaces a fill of the guest memory `lo..hi` clears as texels: used this frame, held whole inside the fill, and not compressed
    /// (a compressed surface's memory holds the console's compressed bytes, which a fill byte is not the texels of). One pass over the
    /// surfaces per fill, as before.
    pub(super) fn fill_clear_bases(&self, lo: u64, hi: u64) -> Vec<u64> {
        self.surfaces.iter().filter(|(_, e)| e.touched == self.frame_no && !e.compressed() && e.range.is_some_and(|(b, l)| lo <= b && b + l <= hi)).map(|(b, _)| *b).collect()
    }

    /// A surface of an earlier frame whose whole memory a recorded dispatch filled since, with a byte its format can be cleared to, and
    /// whose bytes are texels (neither this use nor the surface says compression is on): made again, cleared.
    pub(super) fn touch_refilled(&self, e: &Entry, use_compressed: bool) -> bool {
        !use_compressed && !e.compressed() && e.range.is_some_and(|(b, l)| self.fill_over(b, b + l).is_some_and(|byte| fill_clear_value(e.format, byte).is_ok()))
    }
}

impl NativeImages {
    /// The T# of a texture or storage use says its compression is on: noted for the surface at its base, before the use's first check.
    /// A T# without the bit, and a base no surface is held at, change nothing (a surface made by this use is noted after it is made).
    pub(super) fn note_texture_compression(&mut self, tsharp: &[u32; 8]) {
        if tsharp[6] & DCC_ENABLE == 0 {
            return;
        }
        let base = Tsharp::decode(tsharp).base;
        self.note_compression(base, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};

    const BASE: u64 = 0x10_0000;
    const STEP: u64 = 0x100_0000;

    /// A 2-layer RGBA8 surface at `base`, no device image (null handles), with `edit` applied.
    fn entry(base: u64, edit: impl FnOnce(&mut Entry)) -> Entry {
        let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 64, height: 64, levels: 3, slices: 2, linear_pitch: None }, GAME_PIPES).expect("layout");
        let ss = layout.slice_size;
        let mut e = Entry {
            cube_ok: false,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            width: 64,
            height: 64,
            levels: 3,
            layers: 2,
            sw_mode: layout.sw,
            depth: 1,
            volume: false,
            aspect: vk::ImageAspectFlags::COLOR,
            made: Made::Texture,
            views: HashMap::new(),
            last: None,
            bound_writer: None,
            pending: Vec::new(),
            deferred: Vec::new(),
            filled: (0, 2),
            metadata: false,
            dcc: false,
            touched: 0,
            native_made: false,
            created_holes: false,
            alias_holes: Default::default(),
            prior_shape_wrote: false,
            stale: false,
            incomplete: false,
            saved_gpu: false,
            range: Some((base, ss * 2)),
            slice: Some(ss),
            slice_extent: None,
            stencil: None,
            layout: Ok(layout),
            stencil_hole: false,
            stencil_fill: None,
            stencil_absorbed: false,
            stencil_tiled: false,
            stencil_sw_mode: 0,
        };
        edit(&mut e);
        e
    }

    /// Four surfaces, one per value of (metadata, dcc), at `BASE + i * STEP`; a proven start leaves `metadata` false.
    fn store() -> NativeImages {
        let mut s = NativeImages::new();
        for (i, (metadata, dcc)) in [(false, false), (false, true), (true, false), (true, true)].into_iter().enumerate() {
            let base = BASE + i as u64 * STEP;
            s.surf_insert(base, entry(base, |e| (e.metadata, e.dcc) = (metadata, dcc)));
        }
        s
    }

    fn done(mut s: NativeImages) {
        s.surfaces.clear();
    }

    fn sorted(mut v: Vec<u64>) -> Vec<u64> {
        v.sort_unstable();
        v
    }

    /// A whole-memory fill clears the plain surface and no compressed one, whatever the start was: the dcc surface with a proven start
    /// (`metadata` false) is refused the clear like the one with the frame-start hole. Must change nothing: the plain surface is cleared, a fill
    /// that does not hold a surface whole, or a surface not used this frame, clears none.
    #[test]
    fn a_whole_memory_fill_clears_a_plain_surface_and_no_compressed_one() {
        let s = store();
        let all = (BASE, BASE + 4 * STEP);
        assert_eq!(sorted(s.fill_clear_bases(all.0, all.1)), vec![BASE], "only (metadata false, dcc false) is plain");
        assert!(s.fill_clear_bases(BASE + STEP, BASE + 2 * STEP).is_empty(), "the dcc surface with a proven start is not cleared as plain");
        assert!(s.fill_clear_bases(BASE + 2 * STEP, BASE + 3 * STEP).is_empty(), "the frame-start hole surface is not cleared");
        assert!(s.fill_clear_bases(BASE + 3 * STEP, BASE + 4 * STEP).is_empty(), "both set is not cleared");
        assert_eq!(s.fill_clear_bases(BASE, BASE + STEP), vec![BASE]);
        assert!(s.fill_clear_bases(BASE, BASE + 0x1000).is_empty(), "a fill short of the surface's whole memory clears none");
        done(s);
        let mut s = store();
        s.frame_no = 1;
        assert!(s.fill_clear_bases(BASE, BASE + 4 * STEP).is_empty(), "a surface not used this frame is not cleared");
        done(s);
    }

    /// A surface of an earlier frame whose memory a dispatch filled is made again only when plain: not when its entry says compressed (either
    /// flag) and not when this use's registers do. Must change nothing: with no fill, nothing is refilled; the plain surface is.
    #[test]
    fn a_first_touch_remakes_a_filled_surface_only_when_it_is_plain() {
        let mut s = store();
        let at = |i: u64| BASE + i * STEP;
        for i in 0..4 {
            assert!(!s.touch_refilled(&s.surfaces[&at(i)], false), "no fill recorded");
        }
        s.fills_add(BASE, BASE + 4 * STEP, 0);
        let got: Vec<bool> = (0..4).map(|i| s.touch_refilled(&s.surfaces[&at(i)], false)).collect();
        assert_eq!(got, vec![true, false, false, false], "plain, dcc with a proven start, metadata, both");
        assert!(!s.touch_refilled(&s.surfaces[&at(0)], true), "this use says compressed");
        done(s);
    }

    /// The `.rs` sources of the images module that are not tests, each cut at its inline test module.
    fn sources() -> Vec<(String, String)> {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).expect("read_dir") {
                let p = e.expect("entry").path();
                if p.is_dir() {
                    if p.file_name().is_some_and(|n| n != "tests") {
                        walk(&p, out);
                    }
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
        let mut files = vec![root.join("images.rs")];
        walk(&root.join("images"), &mut files);
        files
            .into_iter()
            .map(|p| {
                let text = std::fs::read_to_string(&p).expect("read source");
                let lines: Vec<&str> = text.lines().collect();
                let cut = (0..lines.len().saturating_sub(1)).find(|&i| lines[i].trim() == "#[cfg(test)]" && lines[i + 1].starts_with("mod ") && lines[i + 1].trim_end().ends_with('{')).unwrap_or(lines.len());
                (p.file_name().expect("name").to_string_lossy().into_owned(), lines[..cut].join("\n"))
            })
            .collect()
    }

    /// The only lines of the images module (outside its tests) that name `metadata`: (file, trimmed line). Every one means the frame-start
    /// hole or its definition (see the module doc). A compression check is `Entry::compressed()`, never one of these.
    const HOLE_SITES: &[(&str, &str)] = &[
        ("images.rs", "metadata: bool,"),
        ("create.rs", "metadata: p.start_hole.is_some(),"),
        ("planes.rs", "start_hole: (old.metadata && !dcc_saved).then_some(match old.made {"),
        ("dccflag.rs", "self.metadata || self.dcc"),
        // `touch`: the argument is this use's registers, the layers' save-hole classification is the frame-start hole's.
        ("ledger.rs", "pub(super) fn touch(&mut self, io: &mut Io<'_>, base: u64, same_spec: bool, metadata: bool) {"),
        ("ledger.rs", "let refilled = self.touch_refilled(e, metadata);"),
        ("ledger.rs", ".map(|l| match (metadata, e.slice) {"),
    ];

    fn names_metadata(line: &str) -> bool {
        let code = line.split("//").next().unwrap_or("");
        code.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| w == "metadata")
    }

    /// Fails when a line naming `metadata` (the entry's frame-start hole) is added outside the allowlist: a compression check calls
    /// `Entry::compressed()` (`metadata || dcc`), so no check can test one flag alone. Every allowlisted line is still present (a stale list fails).
    #[test]
    fn no_entry_metadata_test_outside_the_hole_sites() {
        let mut seen = vec![0usize; HOLE_SITES.len()];
        let mut stray = Vec::new();
        for (file, text) in sources() {
            for line in text.lines().filter(|l| names_metadata(l)) {
                match HOLE_SITES.iter().position(|(f, l)| *f == file && *l == line.trim()) {
                    Some(i) => seen[i] += 1,
                    None => stray.push(format!("{file}: {}", line.trim())),
                }
            }
        }
        assert!(stray.is_empty(), "an entry metadata test outside the frame-start-hole sites (use Entry::compressed() for a compression check): {stray:#?}");
        for (i, n) in seen.iter().enumerate() {
            assert_eq!(*n, 1, "allowlisted site not found exactly once: {:?}", HOLE_SITES[i]);
        }
        // The detector sees what it must: a made-up stray line and the allowed ones.
        assert!(names_metadata("let x = !e.metadata && y;") && names_metadata("if e.metadata || e.dcc {") && !names_metadata("// the metadata hole") && !names_metadata("let z = e.metadata_len;"));
    }

    /// `texture_used` notes the T#'s compression flag before the use's first refill check, so the first use of a surface as a compressed
    /// texture is checked as compressed. Its body needs a device (recorder, images), so the order is checked in the source: the note call
    /// precedes the first check, and the only caller of the check is that body.
    #[test]
    fn texture_used_notes_the_compression_flag_before_its_first_check() {
        let sources = sources();
        let (_, text) = sources.iter().find(|(f, _)| f == "images.rs").expect("images.rs");
        let body = &text[text.find("fn texture_used(").expect("texture_used")..];
        let (note, check) = (body.find("self.note_texture_compression(").expect("note call"), body.find("self.refill_for_texture(").expect("check call"));
        assert!(note < check, "the T# compression flag must be noted before the first refill check");
        let callers = sources.iter().map(|(_, t)| t.matches("self.refill_for_texture(").count()).sum::<usize>();
        assert_eq!(callers, 1, "another caller of the check would need its own note first");
    }
}
