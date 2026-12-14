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
//! First touch classifies layers by the same rule ([`NativeImages::touch_layers`]), and growth keeps the flag and names the new layers'
//! start hole ([`Entry::keep_compression_of`], [`Entry::grow_start_hole`]).
//!
//! Stencil has its own compression state (`TargetSpec::stencil_tiled`). A whole-plane fill clears a plain stencil plane using the stencil
//! aspect alone, even when the depth plane uses HTILE. A T# asking for compressed access to a plain stencil plane is refused.
//! Cost: the stencil fill uses the existing pass over surfaces and one clear per covered plane. A target bind with a fill drops
//! the depth compression checks. A texture bind with Compression Enable set checks the existing stencil alias once before refill.

use crate::gpu::native_frame::images::*;

impl Entry {
    /// The surface's data bytes are the console's compressed bytes, not texels: its frame-start hole says so, or a use did.
    pub(in crate::gpu::native_frame::images) fn compressed(&self) -> bool {
        self.metadata || self.dcc
    }
}

impl Entry {
    /// A grown surface (`grow`: the same surface made with more layers) keeps its compression flag: the flag lasts the surface life, and the
    /// surface's new image is made from a plan whose start hole may be none (`dcc_saved`: the target's whole save was taken as texels).
    pub(in crate::gpu::native_frame::images) fn keep_compression_of(&mut self, old: &Entry) {
        self.dcc |= old.dcc;
    }

    /// The start hole the new layers of this surface get when it is grown (`grow`): named when the surface is compressed ([`Entry::compressed`],
    /// either flag) and its whole save was not taken as texels (`dcc_saved`: no compressed byte is decoded, the target is made from the saved
    /// values), else none. The hole is the kind of the surface (HTILE for depth, DCC for colour and for a texture).
    pub(in crate::gpu::native_frame::images) fn grow_start_hole(&self, dcc_saved: bool) -> Option<&'static str> {
        (self.compressed() && !dcc_saved).then_some(match self.made {
            Made::Depth => name::TARGET_HTILE,
            Made::Color => name::TARGET_DCC,
            Made::Texture => name::TEXTURE_DCC,
        })
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The surfaces a fill of the guest memory `lo..hi` clears as texels: used this frame, held whole inside the fill, and not compressed
    /// (a compressed surface's memory holds the console's compressed bytes, which a fill byte is not the texels of). One pass over the
    /// surfaces per fill, as before.
    pub(in crate::gpu::native_frame::images) fn fill_clear_bases(&self, lo: u64, hi: u64) -> Vec<u64> {
        self.active.surfaces.iter().filter(|(_, e)| e.touched == self.contents.frame_no && !e.compressed() && e.range.is_some_and(|(b, l)| lo <= b && b + l <= hi)).map(|(b, _)| *b).collect()
    }

    /// A surface of an earlier frame whose whole memory a recorded dispatch filled since, with a byte its format can be cleared to, and
    /// whose bytes are texels (neither this use nor the surface says compression is on): made again, cleared.
    pub(in crate::gpu::native_frame::images) fn touch_refilled(&self, e: &Entry, use_compressed: bool) -> bool {
        !use_compressed && !e.compressed() && e.range.is_some_and(|(b, l)| self.fill_over(b, b + l).is_some_and(|byte| fill_clear_value(e.format, byte).is_ok()))
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Depth images touched this frame with a plain stencil plane wholly inside `lo..hi`.
    pub(in crate::gpu::native_frame::images) fn fill_stencil_planes(&self, lo: u64, hi: u64) -> Vec<u64> {
        self.active.surfaces
            .iter()
            .filter(|(_, e)| e.touched == self.contents.frame_no && !e.stencil_tiled && e.stencil.is_some_and(|(base, len)| len != 0 && lo <= base && base.saturating_add(len) <= hi))
            .map(|(base, _)| *base)
            .collect()
    }

    /// What this frame's save says of each layer of the surface `e` at `base`, for its first touch in a frame (`first_touch`). A layer of
    /// a surface whose bytes are compressed (the use's own registers say so, `use_compressed`, or [`Entry::compressed`]) is `Layer::Gpu`:
    /// the save's bytes there are the console's compressed bytes, not texels, so they never prove the layer and never win over the image.
    /// Any other surface's layer is classified from the save as before (`classify_layer`). Cost: one pass over the layers, no save lookup
    /// for a compressed surface.
    pub(in crate::gpu::native_frame::images) fn touch_layers(&self, arena: &dyn Arena, base: u64, e: &Entry, use_compressed: bool) -> Vec<Layer> {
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
            view2d_ok: false,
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
            msaa_attach: false,
            feedback: Feedback::No,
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
            carried: Vec::new(),
            stencil_served: None,
            stencil_tiled: false,
            stencil_sw_mode: 0,
            depth_layout: None,
            depth_contents: None,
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
        s.active.surfaces.clear();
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
        let mut s = store();
        s.active.surfaces.get_mut(&(BASE + STEP)).unwrap().made = Made::Color;
        let all = (BASE, BASE + 4 * STEP);
        assert_eq!(sorted(s.fill_clear_bases(all.0, all.1)), vec![BASE], "only (metadata false, dcc false) is plain");
        assert!(s.fill_clear_bases(BASE + STEP, BASE + 2 * STEP).is_empty(), "the dcc surface with a proven start is not cleared as plain");
        assert!(s.fill_clear_bases(BASE + 2 * STEP, BASE + 3 * STEP).is_empty(), "the frame-start hole surface is not cleared");
        assert!(s.fill_clear_bases(BASE + 3 * STEP, BASE + 4 * STEP).is_empty(), "both set is not cleared");
        assert_eq!(s.fill_clear_bases(BASE, BASE + STEP), vec![BASE]);
        assert!(s.fill_clear_bases(BASE, BASE + 0x1000).is_empty(), "a fill short of the surface's whole memory clears none");
        done(s);
        let mut s = store();
        s.contents.frame_no = 1;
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
            assert!(!s.touch_refilled(&s.active.surfaces[&at(i)], false), "no fill recorded");
        }
        s.fills_add(BASE, BASE + 4 * STEP, 0);
        let got: Vec<bool> = (0..4).map(|i| s.touch_refilled(&s.active.surfaces[&at(i)], false)).collect();
        assert_eq!(got, vec![true, false, false, false], "plain, dcc with a proven start, metadata, both");
        assert!(!s.touch_refilled(&s.active.surfaces[&at(0)], true), "this use says compressed");
        done(s);
    }

    /// `text` without its test-only items: every item under a bare `#[cfg(test)]` line (an inline test module of any form, a test-only impl,
    /// fn, type or use), through its closing brace or its `;`. What follows a test module stays: a file with a test module near its top
    /// (`ledger.rs`) still has its code scanned. Strings, `//` comments and char literals do not count braces.
    fn without_test_items(text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let mut kept = Vec::new();
        let (mut i, mut in_string) = (0, false);
        while i < lines.len() {
            if lines[i].trim() != "#[cfg(test)]" {
                kept.push(lines[i]);
                i += 1;
                continue;
            }
            i += 1;
            let (mut depth, mut opened, mut done) = (0i32, false, false);
            while i < lines.len() && !done {
                let c: Vec<char> = lines[i].chars().collect();
                let mut j = 0;
                while j < c.len() {
                    if in_string {
                        match c[j] {
                            '\\' => j += 1,
                            '"' => in_string = false,
                            _ => {}
                        }
                        j += 1;
                        continue;
                    }
                    match c[j] {
                        '/' if c.get(j + 1) == Some(&'/') => break,
                        '"' => in_string = true,
                        '\'' if c.get(j + 2) == Some(&'\'') => j += 2,
                        '\'' if c.get(j + 1) == Some(&'\\') => {
                            if let Some(k) = (j + 2..c.len().min(j + 9)).find(|&k| c[k] == '\'') {
                                j = k;
                            }
                        }
                        '{' => {
                            depth += 1;
                            opened = true;
                        }
                        '}' => {
                            depth -= 1;
                            if opened && depth == 0 {
                                done = true;
                                break;
                            }
                        }
                        ';' if !opened && depth == 0 => {
                            done = true;
                            break;
                        }
                        _ => {}
                    }
                    j += 1;
                }
                i += 1;
            }
        }
        kept.join("\n")
    }

    /// The `.rs` sources of the images module that are not tests, without their test-only items (`without_test_items`).
    fn sources() -> Vec<(String, String)> {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).expect("read_dir") {
                let p = e.expect("entry").path();
                if p.is_dir() {
                    if p.file_name().is_some_and(|n| n != "tests") {
                        walk(&p, out);
                    }
                } else if p.file_stem().and_then(|name| name.to_str()).is_some_and(|name| {
                    p.extension().is_some_and(|ext| ext == "rs")
                        && !name.ends_with("_witnesses")
                        && !name.ends_with("_tests")
                        && name != "wifimg_fiximgb"
                }) {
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
                (p.file_name().expect("name").to_string_lossy().into_owned(), without_test_items(&text))
            })
            .collect()
    }

    /// The stripper keeps what is not test-only, wherever the test items sit.
    #[test]
    fn the_source_scan_drops_test_items_and_keeps_the_code_around_them() {
        let text = "fn a() { 1 }\n#[cfg(test)]\nmod early {\n    fn t() { let s = \"}\"; let c = '}'; let d = '\\'; }\n}\nfn b() { 2 }\n\
            #[cfg(test)]\nuse x::{y, z};\nfn c() { 3 }\n    #[cfg(test)]\n    impl T {\n        fn u() {}\n    }\nfn d() { 4 }\n\
            #[cfg(test)]\npub(super) type W = Ledger;\nfn e() { 5 }\n#[cfg(test)]\nmod last {\n    fn v() {}\n}\n";
        assert_eq!(without_test_items(text), "fn a() { 1 }\nfn b() { 2 }\nfn c() { 3 }\nfn d() { 4 }\nfn e() { 5 }");
        // Must change nothing: a file with no test item is returned as it is, and `#[cfg(not(test))]` is not a test item.
        assert_eq!(without_test_items("fn a() {}\n#[cfg(not(test))]\nfn b() {}"), "fn a() {}\n#[cfg(not(test))]\nfn b() {}");
    }

    /// The only lines of the images module (outside its tests) that read or write the entry's `metadata` flag (`names_entry_metadata`):
    /// (file, trimmed line). Every one means the frame-start hole or its definition (see the module doc), or copies the flag from one entry
    /// to another, or is another type's own field of that name (named below). A compression check is `Entry::compressed()`, never one of these.
    const HOLE_SITES: &[(&str, &str)] = &[
        ("images.rs", "metadata: bool,"),
        // The made entry starts with no hole and no use flag.
        ("images.rs", "deferred: Vec::new(), filled: (1, 0), metadata: false, dcc: false,"),
        // A proved packed depth upload can resolve the plan's start hole.
        ("create.rs", "metadata: start_hole.is_some() && start_hole != Some(hole::IMAGE_CONTENTS_UNPROVEN),"),
        // A just-made entry (`guest_whole`, right after `build`): its two flags were both made from the plan's start hole (`dcc: start_hole...`
        // beside `metadata: start_hole...` in `build`), so the hole test is the compression test there.
        ("create.rs", "&& e.sparse.is_none() && e.dense.is_none() && !e.created_holes && !e.incomplete && !e.saved_gpu && !e.metadata"),
        ("depth_remap.rs", "e.metadata = false;"),
        ("dccflag.rs", "self.metadata || self.dcc"),
        // The flag is saved and put back with the rest of what a depth restore replaces, and carried from one entry to another with
        // the rest of what the entry knows (an owner's copy, the sRGB twin of a held image `srgbpair.rs`, the held-level record).
        ("depth_restore.rs", "(e.depth_contents.clone(), e.pending.clone(), e.metadata, e.stencil_hole)"),
        ("depth_restore.rs", "e.metadata = metadata;"),
        // G487 carry (`carry_as_plain`, standin.rs): the entry's two flags are lowered for one carry call that takes the texels as they are,
        // then put back. A save and a restore, not a hole test.
        ("standin.rs", "let flags = self.active.surfaces.get_mut(&base).map(|e| (std::mem::take(&mut e.metadata), std::mem::take(&mut e.dcc)));"),
        ("standin.rs", "e.metadata = metadata;"),
        ("heldlevels.rs", "entry.dcc, entry.metadata, entry.incomplete, entry.sparse.is_some());"),
        ("ledger.rs", "metadata: bool,"),
        ("ledger.rs", "native_made: owner.native_made, prior_shape_wrote: owner.prior_shape_wrote, metadata: owner.metadata,"),
        ("srgbpair.rs", "metadata: e.metadata,"),
        // Not the entry's flag: the metadata byte ranges of an image layout (`ImageLayout::metadata`), compared whole.
        ("depth_layout.rs", "&& self.plane == other.plane && self.metadata == other.metadata"),
        ("creation.rs", "&& a.metadata == b.metadata && x.linear == y.linear && x.sw == y.sw"),
        // Not the entry's flag: a clear capture's own `metadata` (the metadata backings of a game clear, `images/tsharp.rs`).
        ("tsharp.rs", "metadata: &self.metadata, plane_writers: &self.writers,"),
        ("tsharp.rs", "if staged.request != request || staged.proof.metadata != clear.inputs().sources {"),
        // The sparse opaque bind's own `metadata` field read by the bind check (`images/sparse/bindcheck.rs`: the VkSparseMemoryBind METADATA flag
        // picks the metadata entry's tail), not the entry's flag.
        ("bindcheck.rs", "let tail = if o.metadata {"),
    ];

    /// Whether the code part of `line` reads or writes an entry's `metadata` flag: a bare `.metadata` field access (not `.metadata.iter()`, a
    /// method of another type's field, nor `.metadata(`), a `.metadata.then(..)`-style bool method, or a struct field `metadata: <bool>` or
    /// `metadata: <another entry's flag>`. A local named `metadata`, an `ImageLayout`'s byte ranges (`layout.metadata.iter()`) and the
    /// parameters that carry them are not it: the old test named every use of the word, and its list rotted with each new local.
    fn names_entry_metadata(line: &str) -> bool {
        let code: String = line.split("//").next().unwrap_or("").split('"').step_by(2).collect();
        let bool_methods = ["then", "then_some", "not", "clone", "eq", "ne"];
        let mut from = 0;
        while let Some(at) = code[from..].find(".metadata") {
            let end = from + at + ".metadata".len();
            let rest = &code[end..];
            match rest.chars().next() {
                Some(c) if c.is_alphanumeric() || c == '_' || c == '(' => {}
                Some('.') => {
                    let method: String = rest[1..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                    if bool_methods.contains(&method.as_str()) {
                        return true;
                    }
                }
                _ => return true,
            }
            from = end;
        }
        let mut from = 0;
        while let Some(at) = code[from..].find("metadata:") {
            let start = from + at;
            let rest = code[start + "metadata:".len()..].trim_start();
            let whole_word = !code[..start].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_');
            if whole_word
                && ["bool", "true", "false", "start_hole", "e.metadata", "owner.metadata", "entry.metadata"]
                    .iter()
                    .any(|w| rest.starts_with(w) && !rest[w.len()..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_'))
            {
                return true;
            }
            from = start + "metadata:".len();
        }
        false
    }

    /// Fails when a line reading or writing the entry's `metadata` flag (the frame-start hole) is added outside the allowlist: a compression
    /// check calls `Entry::compressed()` (`metadata || dcc`), so no check can test one flag alone. Every allowlisted line is still present
    /// (a stale list fails).
    #[test]
    fn no_entry_metadata_test_outside_the_hole_sites() {
        let mut seen = vec![0usize; HOLE_SITES.len()];
        let mut stray = Vec::new();
        for (file, text) in sources() {
            for line in text.lines().filter(|l| names_entry_metadata(l)) {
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
        // The detector sees what it must: made-up stray lines (a test, a write, a bool method, a field initialiser)...
        for line in ["let x = !e.metadata && y;", "if e.metadata || e.dcc {", "e.metadata = true;", "let f = e.metadata.then(|| 1);", "metadata: false,", "metadata: e.metadata,",
            "metadata: bool,", "(a, e.metadata, b)"] {
            assert!(names_entry_metadata(line), "{line}");
        }
        // ...and none of the other things the word names: a comment, a string, a longer field or method, a layout's ranges, a local.
        for line in ["// the metadata hole", "let z = e.metadata_len;", "let s = \"e.metadata\";", "for m in layout.metadata.iter() {", "x.metadata.is_empty()",
            "self.contents.metadata(bytes, access)?", "let metadata = self.meta_span(base, e);", "metadata: Arc<[GuestRange]>,", "fn f(metadata: Option<&dyn X>) {", "my_metadata: bool,"] {
            assert!(!names_entry_metadata(line), "{line}");
        }
    }

    /// `texture_used` notes the T#'s compression flag before the use's first refill check, so the first use of a surface as a compressed
    /// texture is checked as compressed. Its body needs a device (recorder, images), so the order is checked in the source: the note call
    /// precedes the first check, and the only caller of the check is that body.
    #[test]
    fn texture_used_notes_the_compression_flag_before_its_first_check() {
        let sources = sources();
        let (_, text) = sources.iter().find(|(f, _)| f == "images.rs").expect("images.rs");
        let body = &text[text.find("fn bind_texture(").expect("bind_texture")..];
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
            let e = s.active.surfaces.get_mut(&(BASE + i * STEP)).expect("surface");
            e.made = Made::Depth;
            e.format = vk::Format::D32_SFLOAT_S8_UINT;
            e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            e.stencil = Some((PLANE + i * STEP, PLANE_LEN));
            e.stencil_tiled = tiled;
        }
        s
    }

    /// Whole-plane fills select plain stencil planes with every combination of the depth entry's two flags.
    #[test]
    fn a_whole_plane_fill_clears_only_plain_stencil_independent_of_depth_compression() {
        let all = (PLANE, PLANE + 4 * STEP);
        let mut s = store_with_planes(false);
        let all_bases: Vec<_> = (0..4).map(|i| BASE + i * STEP).collect();
        assert_eq!(sorted(s.fill_stencil_planes(all.0, all.1)), all_bases);
        for i in 0..4 {
            let at = PLANE + i * STEP;
            assert_eq!(s.fill_stencil_planes(at, at + PLANE_LEN), vec![BASE + i * STEP]);
            assert!(s.fill_stencil_planes(at, at + PLANE_LEN - 1).is_empty());
        }
        s.contents.frame_no = 1;
        assert!(s.fill_stencil_planes(all.0, all.1).is_empty(), "a surface unused this frame is skipped");
        done(s);
        let s = store_with_planes(true);
        assert!(s.fill_stencil_planes(all.0, all.1).is_empty(), "HTILE stencil stays out of the clear list");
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
            let e = &s.active.surfaces[&at(i)];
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
        let e = &s.active.surfaces[&at(0)];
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
    /// [`Entry::compressed`] and nowhere else, with the exceptions named below; the other reads are `TextureSpec::dcc`, the T# bit of the use
    /// at hand, which is the use's own registers and not an entry test (a texture use passes it as the use's flag: `touch`, the DCC metadata
    /// rules of the T#).
    /// `(file, trimmed line, kind)`: `Rule` the one entry test, `Set` the one write of the flag (`note_compression`), `Use` a T# bit,
    /// `Flag` an entry's own use bit asked on purpose (the DCC key retirement of `dcckeys.rs` asks whether a use of the surface said DCC
    /// was on, and takes the safe side, no retirement, when none did; `heldlevels.rs` passes both flags on whole), `Carry` the save and the
    /// restore of an entry's flags around one carry call that takes the surface's texels as they are (`carry_as_plain` of `standin.rs`, G487).
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Dcc {
        Rule,
        Set,
        Use,
        Flag,
        Carry,
    }

    const DCC_SITES: &[(&str, &str, Dcc)] = &[
        ("images.rs", "} else if entry.stale || spec.dcc && self.dcc_meta_touched(spec)", Dcc::Use),
        ("images.rs", "if spec.dcc && self.dcc_meta_touched(spec)", Dcc::Use),
        ("alias.rs", "let dcc = if spec.dcc {", Dcc::Use),
        ("alias.rs", "let meta = if spec.dcc {", Dcc::Use),
        ("alias_probe.rs", "let meta = spec.as_ref().map_err(|e| *e).and_then(|sp| sp.dcc.then(|| texture_dcc_meta(sp).and_then(end)).transpose());", Dcc::Use),
        ("dccflag.rs", "self.metadata || self.dcc", Dcc::Rule),
        ("dccflag.rs", "self.dcc |= old.dcc;", Dcc::Set),
        ("dcckeys.rs", "if !self.retirement.live_retire || !s.dcc || self.dcc_unfilled_start(s) != DccStart::NoFill {", Dcc::Use),
        ("dcckeys.rs", "if e.volume || !e.aspect.contains(vk::ImageAspectFlags::COLOR) || !e.dcc || e.stale || e.incomplete || e.prior_shape_wrote", Dcc::Flag),
        ("dcckeys.rs", "|| e.volume || !e.aspect.contains(vk::ImageAspectFlags::COLOR) || !e.dcc || e.stale || e.incomplete || e.prior_shape_wrote", Dcc::Flag),
        ("declared_alias.rs", "|| s.dcc", Dcc::Use),
        ("heldlevels.rs", "entry.dcc, entry.metadata, entry.incomplete, entry.sparse.is_some());", Dcc::Flag),
        ("parked_compare.rs", "|| s.dcc", Dcc::Use),
        ("planes.rs", "|| s.dcc", Dcc::Use),
        ("planes.rs", "if !s.dcc || self.refills.meta.is_empty() {", Dcc::Use),
        ("planes.rs", "let first = if s.dcc { ((u64::from(t.raw[6] >> 24)) | (u64::from(t.raw[7]) << 8)) << 8 } else { 0 };", Dcc::Use),
        ("refill.rs", "TextureUse::Cells(_, _, _) if self.retirement.live_retire && s.dcc", Dcc::Use),
        ("refill_overwrite.rs", "e.dcc = true;", Dcc::Set),
        ("standin.rs", "let flags = self.active.surfaces.get_mut(&base).map(|e| (std::mem::take(&mut e.metadata), std::mem::take(&mut e.dcc)));", Dcc::Carry),
        ("standin.rs", "e.dcc = dcc;", Dcc::Carry),
        ("standin.rs", "if self.stand.carry && !self.stand.on && spec.dcc {", Dcc::Use),
        ("standin.rs", "if spec.t.base != base || spec.format != source.format || spec.dcc || spec.dim != Dim::D2", Dcc::Use),
        ("standin.rs", "spec.t.base, spec.format, spec.dcc, spec.dim, spec.samples, spec.layers, spec.levels,", Dcc::Use),
        ("tsharp.rs", "if !s.dcc || s.dim == Dim::D3 || is_compressed(s.format) || vkformat::is_depth_stencil(s.format) {", Dcc::Use),
        ("tsharp.rs", "if uses.compared && !write && !s.dcc && matches!(s.dim, Dim::D2 | Dim::D2Array | Dim::Cube | Dim::CubeArray) {", Dcc::Use),
        ("tsharp.rs", "(no_data_fill || (s.dcc && !self.refills.meta.is_empty() && self.texture_single_fill_value(s).is_ok())) && !unbound", Dcc::Use),
        ("tsharp.rs", "if !s.dcc || self.refills.meta.is_empty() {", Dcc::Use),
        ("tsharp.rs", "self.touch(io, t.base, same, s.dcc);", Dcc::Use),
        ("tsharp.rs", "if !initialized && s.dcc && !self.refills.meta.is_empty() {", Dcc::Use),
        ("tsharp.rs", "let no_data_fill = s.dcc && s.layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * s.layers as u64).is_none());", Dcc::Use),
        ("tsharp.rs", "let cpu_meta = if s.dcc && no_data_fill && !unbound && !overwrite_volume && !deferred_clear && pending_clear.is_none() && !dcc_plain && !dcc_saved", Dcc::Use),
        ("tsharp.rs", "(s.dcc && !dcc_saved && !dcc_plain && dcc_clear.is_none() && !gpu_produced(io.arena.save_hole_at(t.base))).then_some(name::TEXTURE_DCC)", Dcc::Use),
        ("tsharp.rs", "if s.dcc {", Dcc::Use),
        ("tsharp.rs", "if self.stand.on && write && s.dcc && self.frame_census.target_lines.len() < 96 {", Dcc::Use),
        ("tsharp.rs", "} else if view_format == s.format && declared.is_none() && !s.dcc {", Dcc::Use),
        ("alias_binding.rs", "compressed: spec.dcc,", Dcc::Use),
        ("alias_binding.rs", "s.dcc,", Dcc::Use),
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
        // The one save and restore of an entry's flags is `carry_as_plain` (a carry takes the texels as they are, then puts the flags back).
        assert!(DCC_SITES.iter().filter(|s| s.2 == Dcc::Carry).all(|s| s.0 == "standin.rs") && count(Dcc::Carry) == 2, "only carry_as_plain lowers and restores the flags");
        // The deliberate reads of an entry's own use bit are the DCC key retirement and the held-level record.
        assert!(DCC_SITES.iter().filter(|site| site.2 == Dcc::Flag).all(|site| site.0 == "dcckeys.rs" || site.0 == "heldlevels.rs"));
        // A T# bit is read from the current texture spec.
        assert!(DCC_SITES.iter().filter(|site| site.2 == Dcc::Use)
            .all(|site| site.1.contains("s.dcc") || site.1.contains("spec.dcc") || site.1.contains("sp.dcc")));
        // The detector sees what it must: made-up stray lines, and none of the names that only start with `dcc`.
        assert!(names_dcc_field("if e.dcc {") && names_dcc_field("let x = !self.active.surfaces[&b].dcc && y;") && names_dcc_field("e.dcc") && names_dcc_field("(e.metadata, e.dcc) = (a, b)"));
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
        let body = &text[from..from + text[from..].find("self.contents.grown += 1;").expect("end of grow")];
        assert!(body.contains("start_hole: old.grow_start_hole(dcc_saved),"), "the start hole comes from the one rule");
        assert!(body.contains("new.keep_compression_of(&old);"), "the flag is kept through the one method");
        assert!(!body.contains(".metadata") && !body.contains(".dcc"), "grow tests no flag itself: {body}");
    }

    #[test]
    fn a_target_bind_clears_only_plain_stencil_independent_of_depth_compression() {
        let s = store_with_planes(false);
        for (base, entry) in &s.active.surfaces {
            let (plane_base, len) = entry.stencil.unwrap();
            let plane = GuestRange { base: plane_base, len };
            let mut regs = Regs::new();
            regs.ctx[(0x28048 - 0x28000) / 4] = (*base >> 8) as u32;
            regs.ctx[(0x2804C - 0x28000) / 4] = (plane_base >> 8) as u32;
            regs.ctx[(0x28008 - 0x28000) / 4] = (entry.layers - 1) << 13;
            for htile in [false, true] {
                for stencil_disable in [false, true] {
                    regs.ctx[(0x28040 - 0x28000) / 4] = 3 | (u32::from(htile) << 29);
                    regs.ctx[(0x28044 - 0x28000) / 4] = 1 | (u32::from(stencil_disable) << 29);
                    let t = depth_target_spec(&regs).unwrap();
                    assert_eq!(t.compressed, htile);
                    assert_eq!(t.stencil_tiled, htile && !stencil_disable);
                    for byte in u8::MIN..=u8::MAX {
                        let fills = [(plane_base, plane_base + len, byte)];
                        assert_eq!(t.stencil_fill(&fills, Some(plane), entry.layers), (!htile || stencil_disable).then_some(byte));
                        assert_eq!(t.stencil_fill(&fills, Some(plane), entry.layers + 1), None);
                    }
                    assert_eq!(t.stencil_fill(&[], Some(plane), entry.layers), None);
                    assert_eq!(t.stencil_fill(&[(plane_base, plane_base + len - 1, 0)], Some(plane), entry.layers), None);
                }
            }
        }
        done(s);
    }

    /// The existing-image and new-image target paths both record a clear from the tested stencil-only rule.
    #[test]
    fn target_clears_the_stencil_plane_only_through_the_rule() {
        // The whole file: `target_spec.rs` has a test module before `target`, where `sources()` cuts.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame/images/target_spec.rs");
        let text = std::fs::read_to_string(path).expect("read target_spec.rs");
        assert_eq!(text.matches("t.stencil_fill(&self.refills.fills").count(), 2);
        assert_eq!(text.matches("self.clear_stencil_plane(").count(), 2);
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains("if let Some(b) = t.stencil_fill(&self.refills.fills, stencil, self.active.surfaces[&t.base].layers) { self.clear_stencil_plane(io, t.base, b);"));
        assert!(flat.contains("let plane_fill = t.stencil_fill(&self.refills.fills, stencil, layers);"));
        assert!(flat.contains("if let Some(b) = plane_fill { self.clear_stencil_plane(io, t.base, b);"));
    }
}
