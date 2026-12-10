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
//! (`images.rs`), the hole's definition (`create.rs`: `start_hole.is_some()`), and this rule. (A grown surface's new layers are a compression
//! check, not a hole definition: `planes.rs` asks [`Entry::grow_start_hole`], fdccflag5.) `touch`'s `metadata` argument is the use's own registers, not an entry test. The
//! `no_entry_metadata_test_outside_the_hole_sites` test fails when a metadata test appears anywhere else.
//!
//! The same rule covers three more places that took a compressed surface's bytes for texels (fdccflag4): the stencil plane of a depth surface
//! a whole-plane fill covers ([`NativeImages::fill_stencil_planes`]: a compressed surface's plane is not cleared by the fill, a read of the
//! plane is then refused by the plane's own stop, `image_plane_buffer_write`, because the recorded fill is a buffer write the image does not
//! hold), the layers of a surface's first touch in a frame ([`NativeImages::touch_layers`]: a layer of a compressed surface is never
//! classified from the save's bytes, which are the console's compressed bytes, so the save is not given the win over the image), and the
//! source test (`only_the_compressed_rule_tests_the_dcc_flag`: no `.dcc` test outside [`Entry::compressed`]).
//!
//! The last two sites (fdccflag5): the new layers a surface's growth makes ([`Entry::grow_start_hole`]: a grown surface is compressed when the old
//! one was, by either flag, so its new layers start as a named hole and not as the arena's compressed bytes taken for texels; the flag
//! lasts the surface life, [`Entry::keep_compression_of`]), and the stencil plane a target bind clears from a fill
//! ([`NativeImages::bind_stencil_fill`]: a plane of a compressed surface, by the entry or by the bind's own registers, is not cleared; for a
//! new image the plane stays a named hole, for an existing one the plane stays what it was, and a read of it is refused by the plane's own
//! stop as at a fill, `image_plane_buffer_write`).
//!
//! Cost per texture or storage bind: one test of a T# word; when `Compression Enable` is set, one T# base decode and one lookup (the
//! lookup `note_compression` already makes). No CPU or GPU work per draw beyond that, nothing is recorded. Cost of the fdccflag4 rules: the
//! stencil planes are found in the pass over the surfaces a fill already makes (no new pass, no GPU work: a refused plane records one
//! text line, a clear is not recorded); a first touch classifies the layers once per surface per frame, and a compressed surface skips the
//! per-layer save-hole lookups (`save_hole`, `locate`) the plain one makes. Cost of the fdccflag5 rules: a growth (once per surface and growth)
//! tests the two flags it tested one of; a target bind with a plane fill tests two flags and records one text line (deduplicated) when the
//! plane is not cleared, and a clear it no longer records is one `vkCmdClearDepthStencilImage` saved. No work per draw.

use super::*;

impl Entry {
    /// The surface's data bytes are the console's compressed bytes, not texels: its frame-start hole says so, or a use did.
    pub(super) fn compressed(&self) -> bool {
        self.metadata || self.dcc
    }
}

impl Entry {
    /// A grown surface (`grow`: the same surface made with more layers) keeps its compression flag: the flag lasts the surface life, and the
    /// surface's new image is made from a plan whose start hole may be none (`dcc_saved`: the target's whole save was taken as texels).
    pub(super) fn keep_compression_of(&mut self, old: &Entry) {
        self.dcc |= old.dcc;
    }

    /// The start hole the new layers of this surface get when it is grown (`grow`): named when the surface is compressed ([`Entry::compressed`],
    /// either flag) and its whole save was not taken as texels (`dcc_saved`: no compressed byte is decoded, the target is made from the saved
    /// values), else none. The hole is the kind of the surface (HTILE for depth, DCC for colour and for a texture).
    pub(super) fn grow_start_hole(&self, dcc_saved: bool) -> Option<&'static str> {
        (self.compressed() && !dcc_saved).then_some(match self.made {
            Made::Depth => name::TARGET_HTILE,
            Made::Color => name::TARGET_DCC,
            Made::Texture => name::TEXTURE_DCC,
        })
    }
}

impl NativeImages {
    /// The stencil byte a target bind clears the plane of the depth surface at `base` to, from the whole-plane fill the bind found (`fill`, from
    /// `stencil_plane_fill`): none when there is none, and none when the surface is compressed: the entry says so ([`Entry::compressed`], for
    /// an image already held) or the bind's own registers do (`use_compressed`, the HTILE bit of the bind, also for an image about to be made).
    /// The fill is a write of the console's bytes over memory a compressed surface holds as metadata, not texels, so the plane is left as it
    /// was (a new image: a named hole) and a read of it is refused by the plane's own stop. Cost: two flag tests; a line of text when the plane
    /// is left (deduplicated by `fill_line`).
    pub(super) fn bind_stencil_fill(&mut self, base: u64, use_compressed: bool, fill: Option<u8>) -> Option<u8> {
        let byte = fill?;
        if use_compressed || self.surfaces.get(&base).is_some_and(|e| e.compressed()) {
            let line = format!("target bind of depth surface {base:#x}: stencil plane fill byte {byte:#04x} not applied ({}); a read of the plane is refused {}", name::IMAGE_GUEST_BYTES_COMPRESSED, name::IMAGE_PLANE_BUFFER_WRITE);
            self.fill_line(line);
            return None;
        }
        Some(byte)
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
    /// The depth surfaces this frame has used whose stencil plane a fill of the guest memory `lo..hi` covers whole, split by what the
    /// fill is to the plane: `(clear, refused)`. A plane of memory of its own (`stencil_tiled` false: HTILE does not carry it) of a plain
    /// surface is `clear`: the fill byte is the plane's texels, cleared by a stencil-aspect clear. The plane of a compressed surface
    /// ([`Entry::compressed`]) is `refused`: its bytes are not taken for texels, the plane stays what it was and a read of it is refused
    /// `image_plane_buffer_write` (the fill is a recorded buffer write the image does not hold, `stencil_plane_refusal`). A plane HTILE
    /// carries (`stencil_tiled`) is in neither list, as before. One pass over the surfaces per fill, the one the fill already made.
    pub(super) fn fill_stencil_planes(&self, lo: u64, hi: u64) -> (Vec<u64>, Vec<u64>) {
        let (mut clear, mut refused) = (Vec::new(), Vec::new());
        for (b, e) in &self.surfaces {
            if e.touched == self.frame_no && e.stencil.is_some_and(|(sb, l)| lo <= sb && sb.saturating_add(l) <= hi) && !e.stencil_tiled {
                if e.compressed() {
                    refused.push(*b);
                } else {
                    clear.push(*b);
                }
            }
        }
        (clear, refused)
    }

    /// What this frame's save says of each layer of the surface `e` at `base`, for its first touch in a frame (`first_touch`). A layer of
    /// a surface whose bytes are compressed (the use's own registers say so, `use_compressed`, or [`Entry::compressed`]) is `Layer::Gpu`:
    /// the save's bytes there are the console's compressed bytes, not texels, so they never prove the layer and never win over the image.
    /// Any other surface's layer is classified from the save as before (`classify_layer`). Cost: one pass over the layers, no save lookup
    /// for a compressed surface.
    pub(super) fn touch_layers(&self, arena: &dyn Arena, base: u64, e: &Entry, use_compressed: bool) -> Vec<Layer> {
        let slice = if use_compressed || e.compressed() { None } else { e.slice };
        (0..e.layers as u64)
            .map(|l| match slice {
                Some(size) => {
                    let r = GuestRange { base: base + l * size, len: size };
                    // A layer the image holds as the device's value (`Entry::device_value`) is still that only while it is non-resident.
                    let marked = in_device_runs(&e.device_value, l as u32);
                    classify_marked_layer(marked, marked && arena.non_resident(r), arena.save_hole(r), arena.locate(r).is_ok())
                }
                None => Layer::Gpu,
            })
            .collect()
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
            device_value: Vec::new(),
            dense: None,
            srgb_pair: None,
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
            samples: 1,
            msaa_storage: false,
            locations: false,
            sparse: None,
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
        ("dccflag.rs", "self.metadata || self.dcc"),
        // The sRGB twin of a held image (`srgbpair.rs`) carries the entry's start-hole flag over with the rest of what the entry knows.
        ("srgbpair.rs", "metadata: e.metadata,"),
        // The sparse opaque bind's own `metadata` field (`images/sparse/bind.rs`: a bind of the image's metadata part), not the entry's flag.
        ("bind.rs", "Shape::Opaque { offset, size } => op.opaque.push(OpaqueBind { resource_offset: offset, size, memory: at.map(|a| ChunkRef { chunk: a.chunk, offset: a.offset }), metadata: matches!(part, Part::Meta(_)) }),"),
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

    /// The stencil planes of four depth surfaces (one per value of (metadata, dcc)) at `PLANE + i * STEP`, each `PLANE_LEN` long, the
    /// surface at `BASE + i * STEP`; `tiled` says HTILE carries the stencil.
    const PLANE: u64 = 0x80_0000;
    const PLANE_LEN: u64 = 0x1000;

    fn store_with_planes(tiled: bool) -> NativeImages {
        let mut s = store();
        for i in 0..4u64 {
            let e = s.surfaces.get_mut(&(BASE + i * STEP)).expect("surface");
            e.stencil = Some((PLANE + i * STEP, PLANE_LEN));
            e.stencil_tiled = tiled;
        }
        s
    }

    /// A fill that covers a depth surface's stencil plane whole clears the plane of a plain surface and no compressed one, whichever flag says
    /// compressed (the frame-start hole, or a use's T# or target registers, with a proven start); the compressed plane is listed as refused and
    /// a read of it is stopped by the plane's own refusal. Must change nothing: the plain surface is cleared, a plane HTILE carries is in
    /// neither list, a fill short of the plane clears none, a surface not used this frame is not touched.
    #[test]
    fn a_whole_plane_fill_clears_the_stencil_of_a_plain_surface_and_no_compressed_one() {
        let s = store_with_planes(false);
        let all = (PLANE, PLANE + 4 * STEP);
        let (clear, refused) = s.fill_stencil_planes(all.0, all.1);
        assert_eq!(sorted(clear), vec![BASE], "only (metadata false, dcc false) is plain");
        assert_eq!(sorted(refused), vec![BASE + STEP, BASE + 2 * STEP, BASE + 3 * STEP], "dcc with a proven start, the frame-start hole, both");
        // One surface at a time: the plane of each.
        for (i, plain) in [true, false, false, false].into_iter().enumerate() {
            let at = PLANE + i as u64 * STEP;
            let (clear, refused) = s.fill_stencil_planes(at, at + PLANE_LEN);
            assert_eq!((clear.len(), refused.len()), if plain { (1, 0) } else { (0, 1) }, "plane {i}");
        }
        let (clear, refused) = s.fill_stencil_planes(PLANE, PLANE + PLANE_LEN - 1);
        assert!(clear.is_empty() && refused.is_empty(), "a fill short of the plane covers none");
        // The refusal a read of the skipped plane gets: a recorded buffer write the image does not hold (`stencil_absorbed` false).
        assert_eq!(stencil_plane_refusal(true, !s.surfaces[&(BASE + STEP)].stencil_tiled && s.surfaces[&(BASE + STEP)].stencil_absorbed), Some(name::IMAGE_PLANE_BUFFER_WRITE));
        assert_eq!(stencil_plane_refusal(true, true), None, "the plain plane a clear made is read");
        done(s);
        let s = store_with_planes(true);
        let (clear, refused) = s.fill_stencil_planes(all.0, all.1);
        assert!(clear.is_empty() && refused.is_empty(), "a plane HTILE carries is not a plane of memory of its own");
        done(s);
        let mut s = store_with_planes(false);
        s.frame_no = 1;
        let (clear, refused) = s.fill_stencil_planes(all.0, all.1);
        assert!(clear.is_empty() && refused.is_empty(), "a surface not used this frame is not touched");
        done(s);
    }

    /// The fill's stencil loop in `memory_filled` asks `fill_stencil_planes` and tests no flag itself (its body needs a device).
    #[test]
    fn memory_filled_clears_stencil_planes_only_through_the_rule() {
        let sources = sources();
        let (_, text) = sources.iter().find(|(f, _)| f == "images.rs").expect("images.rs");
        let from = text.find("fn memory_filled(").expect("memory_filled");
        let body = &text[from..from + text[from..].find("\n    fn note_fill(").expect("end of memory_filled")];
        assert!(body.contains("self.fill_stencil_planes(lo, hi)"), "the stencil planes come from the one rule");
        assert!(!body.contains("stencil_tiled") && !body.contains(".compressed()"), "no flag is tested in the body: {body}");
        assert_eq!(body.matches("self.clear_stencil_plane(").count(), 1, "one clear, of the plain planes");
    }

    /// A surface first touched in a later frame: its layers are the save's only when its bytes are texels. A dcc surface with a proven start
    /// first touched by a plain use is not read as texels (`Layer::Gpu`, like the one with the frame-start hole), so a native-made one is kept
    /// and not replaced by the save's compressed bytes. Must change nothing: the plain surface with a plain use is classified from the save
    /// (`Proven`, and a hole kind or a missing byte as `classify_layer` says), and a use that says compressed is still `Gpu`.
    #[test]
    fn a_compressed_surface_first_touched_by_a_plain_use_is_not_read_as_texels() {
        let s = store();
        let at = |i: u64| BASE + i * STEP;
        // Each surface gets an arena that holds its whole memory and names no save hole (a plain surface's layers are `Proven`).
        let layers = |i: u64, use_compressed: bool| {
            let e = &s.surfaces[&at(i)];
            let arena = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: at(i), bytes: vec![0; (e.slice.expect("slice") * 2) as usize], save_holes: Vec::new() };
            s.touch_layers(&arena, at(i), e, use_compressed)
        };
        assert_eq!(layers(0, false), vec![Layer::Proven; 2], "a plain surface, a plain use: the save proves it");
        assert_eq!(layers(1, false), vec![Layer::Gpu; 2], "dcc with a proven start, a plain use");
        assert_eq!(layers(2, false), vec![Layer::Gpu; 2], "the frame-start hole");
        assert_eq!(layers(3, false), vec![Layer::Gpu; 2], "both");
        for i in 0..4 {
            assert_eq!(layers(i, true), vec![Layer::Gpu; 2], "a use that says compressed, surface {i}");
        }
        // What the classification changes: a surface native drew is kept when its layers are `Gpu` and replaced by the save when `Proven`.
        let facts = |layers: &[Layer]| first_touch(&TouchFacts { same_spec: true, native_made: true, saved_gpu: false, layers, created_holes: false, stale: false, incomplete: false });
        assert_eq!(facts(&layers(0, false)), Touch::Replace, "plain: the save wins");
        assert_eq!(facts(&layers(1, false)), Touch::Keep, "dcc with a proven start: native's own drawing stays");
        // A plain surface keeps the save's own classification: a gpu hole kind, and bytes the arena does not hold.
        let e = &s.surfaces[&at(0)];
        let ss = e.slice.expect("slice");
        let holed = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: at(0), bytes: vec![0; (ss * 2) as usize], save_holes: vec![(GuestRange { base: at(0) + ss, len: ss }, "gpu_image_contents".to_string())] };
        assert_eq!(s.touch_layers(&holed, at(0), e, false), vec![Layer::Proven, Layer::Gpu], "a hole on layer 1 only");
        let short = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: at(0), bytes: vec![0; ss as usize], save_holes: Vec::new() };
        assert_eq!(s.touch_layers(&short, at(0), e, false), vec![Layer::Proven, Layer::Gpu], "layer 1 not held");
        done(s);
    }

    /// `touch` classifies the layers through `touch_layers` and looks up no save hole itself (its body needs a device and an arena).
    #[test]
    fn touch_classifies_layers_only_through_the_rule() {
        let sources = sources();
        let (_, text) = sources.iter().find(|(f, _)| f == "ledger.rs").expect("ledger.rs");
        let from = text.find("pub(super) fn touch(").expect("touch");
        let body = &text[from..from + text[from..].find("let facts = TouchFacts").expect("end of the layer step")];
        assert!(body.contains("self.touch_layers(io.arena, base, e, use_compressed)"), "the layers come from the one rule");
        assert!(!body.contains("save_hole") && !body.contains("classify_layer"), "touch classifies no layer itself: {body}");
    }

    /// The lines of the images module (outside its tests) that test the `dcc` field with a `.dcc` access: `Entry::dcc` is read in
    /// [`Entry::compressed`] and nowhere else; the other reads are `TextureSpec::dcc`, the T# bit of the use at hand, which is the use's own
    /// registers and not an entry test (a texture use passes it as the use's flag: `touch`, the DCC metadata rules of the T#).
    /// `(file, trimmed line, kind)`: `Rule` the one entry test, `Set` the one write of the flag (`note_compression`), `Use` a T# bit.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Dcc {
        Rule,
        Set,
        Use,
    }

    const DCC_SITES: &[(&str, &str, Dcc)] = &[
        ("dccflag.rs", "self.metadata || self.dcc", Dcc::Rule),
        ("refill_overwrite.rs", "e.dcc = true;", Dcc::Set),
        ("dccflag.rs", "self.dcc |= old.dcc;", Dcc::Set),
        ("planes.rs", "|| s.dcc", Dcc::Use),
        ("planes.rs", "if !s.dcc || self.meta.is_empty() {", Dcc::Use),
        ("planes.rs", "let first = if s.dcc { ((u64::from(t.raw[6] >> 24)) | (u64::from(t.raw[7]) << 8)) << 8 } else { 0 };", Dcc::Use),
        ("tsharp.rs", "if !s.dcc || s.dim == Dim::D3 || t.base_level != 0 || is_compressed(s.format) || old::is_depth(s.format) {", Dcc::Use),
        ("tsharp.rs", "let twin = (uses.compared && !write && !s.dcc && matches!(s.dim, Dim::D2 | Dim::D2Array | Dim::Cube | Dim::CubeArray))", Dcc::Use),
        ("tsharp.rs", "self.touch(io, t.base, same, s.dcc);", Dcc::Use),
        ("tsharp.rs", "if s.dcc && !self.meta.is_empty() {", Dcc::Use),
        ("tsharp.rs", "let no_data_fill = s.dcc && s.layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * s.layers as u64).is_none());", Dcc::Use),
        ("tsharp.rs", "start_hole: (s.dcc && !dcc_saved && dcc_clear.is_none() && !gpu_produced(io.arena.save_hole_at(t.base))).then_some(name::TEXTURE_DCC),", Dcc::Use),
        ("tsharp.rs", "if self.stand.on && write && s.dcc && self.target_lines.len() < 96 {", Dcc::Use),
    ];

    /// Whether the code part of `line` has a `.dcc` field access (not `.dcc_saved`, `.dcc_clear` or any longer name).
    fn names_dcc_field(line: &str) -> bool {
        let code = line.split("//").next().unwrap_or("");
        code.match_indices(".dcc").any(|(i, w)| !code[i + w.len()..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_'))
    }

    /// Fails when a `.dcc` access appears outside the allowlist: an entry's compression is tested by `Entry::compressed()` alone
    /// (`metadata || dcc`), so no check can test the `dcc` flag alone, as `no_entry_metadata_test_outside_the_hole_sites` does for the
    /// `metadata` flag. A stale allowlist fails too, and the `Entry` test and write are each found once.
    #[test]
    fn only_the_compressed_rule_tests_the_dcc_flag() {
        let mut seen = vec![0usize; DCC_SITES.len()];
        let mut stray = Vec::new();
        for (file, text) in sources() {
            for line in text.lines().filter(|l| names_dcc_field(l)) {
                match DCC_SITES.iter().position(|(f, l, _)| *f == file && *l == line.trim()) {
                    Some(i) => seen[i] += 1,
                    None => stray.push(format!("{file}: {}", line.trim())),
                }
            }
        }
        assert!(stray.is_empty(), "a `.dcc` test outside Entry::compressed() (use it for a compression check): {stray:#?}");
        for (i, n) in seen.iter().enumerate() {
            assert_eq!(*n, 1, "allowlisted site not found exactly once: {:?}", DCC_SITES[i]);
        }
        let count = |k: Dcc| DCC_SITES.iter().filter(|s| s.2 == k).count();
        assert_eq!((count(Dcc::Rule), count(Dcc::Set)), (1, 2), "one entry test, two writes of the flag: a use notes it, a grown surface keeps it");
        // A T# bit is read through the spec `s`, never an entry.
        assert!(DCC_SITES.iter().filter(|s| s.2 == Dcc::Use).all(|s| s.1.contains("s.dcc")));
        // The detector sees what it must: made-up stray lines, and none of the names that only start with `dcc`.
        assert!(names_dcc_field("if e.dcc {") && names_dcc_field("let x = !self.surfaces[&b].dcc && y;") && names_dcc_field("e.dcc") && names_dcc_field("(e.metadata, e.dcc) = (a, b)"));
        assert!(!names_dcc_field("// e.dcc is the flag") && !names_dcc_field("let a = p.dcc_saved;") && !names_dcc_field("dcc: false,") && !names_dcc_field("let b = e.dccx;"));
    }

    /// The new layers of a grown surface start as a named hole whenever the old surface was compressed, by either flag (a proven start with a
    /// use that said compressed leaves `metadata` false), unless its whole save was taken as texels (`dcc_saved`). The hole is the kind of the
    /// surface. Must change nothing: a plain surface gets none, and `dcc_saved` gives none, as before.
    #[test]
    fn a_grown_compressed_surface_starts_its_new_layers_as_a_hole() {
        let kinds = [(Made::Depth, name::TARGET_HTILE), (Made::Color, name::TARGET_DCC), (Made::Texture, name::TEXTURE_DCC)];
        for (made, kind) in kinds {
            for (metadata, dcc) in [(false, false), (false, true), (true, false), (true, true)] {
                let e = entry(BASE, |e| (e.metadata, e.dcc, e.made) = (metadata, dcc, made));
                let compressed = metadata || dcc;
                assert_eq!(e.grow_start_hole(false), compressed.then_some(kind), "{made:?} metadata {metadata} dcc {dcc}");
                assert_eq!(e.grow_start_hole(true), None, "{made:?} metadata {metadata} dcc {dcc}: the whole save was taken as texels");
            }
        }
    }

    /// A grown surface keeps the compression flag of the old one: a use said it, and it lasts the surface life, so a later check of the grown
    /// surface (a fill, a first touch) still sees it compressed even when `dcc_saved` gave it no start hole. Must change nothing: a plain old
    /// surface gives a plain grown one, a frame-start hole is not turned into the use's flag, and a flag the grown surface has stays.
    #[test]
    fn a_grown_surface_keeps_the_compression_flag_of_the_old_one() {
        for (metadata, dcc) in [(false, false), (false, true), (true, false), (true, true)] {
            let old = entry(BASE, |e| (e.metadata, e.dcc) = (metadata, dcc));
            let mut new = entry(BASE, |_| {});
            new.keep_compression_of(&old);
            assert_eq!((new.metadata, new.compressed()), (false, dcc), "old metadata {metadata} dcc {dcc}");
        }
        let mut new = entry(BASE, |e| e.dcc = true);
        new.keep_compression_of(&entry(BASE, |_| {}));
        assert!(new.compressed(), "a flag the grown surface has stays");
    }

    /// `grow` asks the one rule for its start hole and names no entry flag itself (its body needs a device).
    #[test]
    fn grow_makes_its_start_hole_only_through_the_rule() {
        let sources = sources();
        let (_, text) = sources.iter().find(|(f, _)| f == "planes.rs").expect("planes.rs");
        let from = text.find("fn grow(").expect("grow");
        let body = &text[from..from + text[from..].find("self.grown += 1;").expect("end of grow")];
        assert!(body.contains("start_hole: old.grow_start_hole(dcc_saved),"), "the start hole comes from the one rule");
        assert!(body.contains("new.keep_compression_of(&old);"), "the flag is kept through the one method");
        assert!(!body.contains(".metadata") && !body.contains(".dcc"), "grow tests no flag itself: {body}");
    }

    /// A target bind clears the stencil plane from a whole-plane fill only for a plain surface: not when the entry says compressed (either
    /// flag, an image already held), and not when the bind's own registers do (also an image about to be made). The plane left is
    /// told in one line per surface. Must change nothing: with no fill nothing is cleared; a plain surface with a plain bind is cleared to the byte, and
    /// a base no image is held at follows the bind's registers alone.
    #[test]
    fn a_target_bind_clears_the_stencil_plane_of_a_plain_surface_and_no_compressed_one() {
        let mut s = store();
        let at = |i: u64| BASE + i * STEP;
        for i in 0..4 {
            for use_compressed in [false, true] {
                let plain = i == 0 && !use_compressed;
                assert_eq!(s.bind_stencil_fill(at(i), use_compressed, Some(0x5a)), plain.then_some(0x5a), "surface {i}, bind compressed {use_compressed}");
                assert_eq!(s.bind_stencil_fill(at(i), use_compressed, None), None, "no fill: surface {i}, bind compressed {use_compressed}");
            }
        }
        assert_eq!(s.fill_lines.len(), 4, "one line per surface whose plane was left (the same text again is no new line), none for a cleared one");
        assert!(s.fill_lines.iter().all(|l| l.contains(name::IMAGE_PLANE_BUFFER_WRITE)));
        let lines = s.fill_lines.len();
        let nowhere = BASE + 9 * STEP;
        assert_eq!(s.bind_stencil_fill(nowhere, false, Some(1)), Some(1), "an image to be made by a plain bind");
        assert_eq!(s.bind_stencil_fill(nowhere, true, Some(1)), None, "an image to be made by a compressed bind");
        assert_eq!(s.fill_lines.len(), lines + 1);
        done(s);
    }

    /// Both stencil-plane clears of `target` (the held image and the new one) take the byte through `bind_stencil_fill` (its body needs a
    /// device): every `stencil_plane_fill(` call has its `bind_stencil_fill(` after it, and `clear_stencil_plane` is called with its result alone.
    #[test]
    fn target_clears_the_stencil_plane_only_through_the_rule() {
        // The whole file: `target_spec.rs` has a test module before `target`, where `sources()` cuts.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame/images/target_spec.rs");
        let text = std::fs::read_to_string(path).expect("read target_spec.rs");
        assert_eq!(text.matches("stencil_plane_fill(&self.fills").count(), 2);
        assert_eq!(text.matches("self.bind_stencil_fill(t.base, t.compressed,").count(), 2);
        assert_eq!(text.matches("self.clear_stencil_plane(").count(), 2);
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains("if let Some(b) = self.bind_stencil_fill(t.base, t.compressed, fill) { self.clear_stencil_plane(io, t.base, b);"));
        assert!(flat.contains("let plane_fill = self.bind_stencil_fill(t.base, t.compressed, plane_fill);"));
        assert!(flat.contains("if let Some(b) = plane_fill { self.clear_stencil_plane(io, t.base, b);"));
    }
}
