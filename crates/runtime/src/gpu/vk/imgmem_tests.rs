//! Which image memory is placed on the shared placer and which is not (`imgmem.rs`): a source test that lists every
//! `vkAllocateMemory` caller and every image-requirements caller under `gpu` with the gate that keeps it out of a native
//! boot or the placer it uses. A new caller fails the test until it is listed here.

use super::*;
use std::path::{Path, PathBuf};

#[test]
fn a_native_boot_takes_the_placer_and_any_other_boot_its_own_allocation() {
    assert_eq!(source_for(true), Source::Placer);
    assert_eq!(source_for(false), Source::OwnAllocation);
}

/// How one file takes image memory: where it ends up in a native boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disposition {
    /// The shared placer, directly (`SharedPlacer`).
    Placer,
    /// Sparse images use the sparse page pool (Vulkan Sparse Resources). Their memory requirements
    /// supply the memory type bits and alignment, and the bind timeline gates page reuse.
    SparsePagePool,
    /// Through `ImgMem` (the placer in a native boot, an allocation of its own outside one).
    ImgMem,
    /// Runs only in the old core's boot: the line named in `gate` keeps it out of a native boot.
    OldCoreOnly(&'static str),
    /// Not an image: a buffer, a mirror block, host-visible or system memory, the probes' or the tests' own.
    NotAnImage,
    /// The one place memory is allocated for every caller: `vkAllocateMemory` behind `Ctx::alloc` and its kin.
    Helper,
}

/// (file under `gpu`, `allocate_memory(` calls, image-requirements calls, disposition) of the non-test source. A file that
/// is not here has none of either.
const SITES: &[(&str, usize, usize, Disposition)] = &[
    ("native_frame/images/memplace.rs", 1, 1, Disposition::Placer),
    ("native_frame/images/sparse/attempt.rs", 0, 1, Disposition::SparsePagePool),
    // WhatIf uses a dedicated replay readback buffer on a coherent host heap
    // whose reported headroom can accommodate the bounded allocation.
    ("native_frame/issue/allwhy/what_if/transfer.rs", 1, 0, Disposition::NotAnImage),
    ("native_frame/prtpics/gpu.rs", 1, 0, Disposition::NotAnImage),
    ("native_frame/submit/device.rs", 1, 0, Disposition::SparsePagePool),
    ("vk/imgmem.rs", 0, 1, Disposition::ImgMem),
    ("vk/mod.rs", 6, 0, Disposition::Helper),
    ("resident.rs", 2, 0, Disposition::NotAnImage),
    ("slab.rs", 1, 0, Disposition::OldCoreOnly("images.rs is its only caller (slab::alloc); images.rs runs from the old executor")),
    ("images.rs", 0, 1, Disposition::OldCoreOnly("the old image cache: created by the old executor (exec.rs), which only a Cp of the old worker owns")),
    ("uiscale.rs", 0, 1, Disposition::OldCoreOnly("called only from exec.rs and exec/draw.rs (the old executor)")),
    ("upcomp.rs", 0, 1, Disposition::OldCoreOnly("called only from exec.rs and exec/draw.rs (the old executor)")),
    ("upmerge.rs", 0, 3, Disposition::OldCoreOnly("called only from exec.rs and exec/draw.rs (the old executor)")),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// The non-test text of a file: comment lines out, and every `#[cfg(test)]` item (a module, a function, a use) out: one line
/// ending in `;`, or the lines up to the closing brace at the item's own indent.
fn code_of(text: &str) -> String {
    let text = text.replace("\r\n", "\n");
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if line.trim() == "#[cfg(test)]" {
            let indent = &line[..line.len() - line.trim_start().len()];
            // The item's first line (past further attributes).
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim_start().starts_with("#[") {
                j += 1;
            }
            if j < lines.len() {
                if lines[j].trim_end().ends_with(';') {
                    i = j + 1;
                    continue;
                }
                let close = format!("{indent}}}");
                if let Some(k) = (j + 1..lines.len()).find(|&k| lines[k].trim_end() == close) {
                    i = k + 1;
                    continue;
                }
            }
        }
        if !line.trim_start().starts_with("//") {
            out.push(line);
        }
        i += 1;
    }
    out.join("\n")
}

/// Files that are test code as a whole: the research probes (declared `#[cfg(test)]` in `gpu/mod.rs`) and the test folders.
fn test_only(rel: &str) -> bool {
    // `native_frame/source_wall.rs` is declared `#[cfg(test)] mod source_wall;` (native_frame/mod.rs): the wall's own test, whose fixture
    // text names old-core items on purpose, is not shipping source.
    // `native_frame/resource/fixtures/` is a whole folder under `#[cfg(test)] pub(super) mod fixtures;` (native_frame/resource.rs): its plain `mod q;`
    // declarations carry no `#[path]` of their own, so the folder is named here. Its fixtures make real images on a device to test the engine.
    rel == "native_frame/source_wall.rs" || rel.starts_with("native_frame/resource/fixtures/") || rel.contains("_probe") || rel.contains("/tests/") || rel.ends_with("tests.rs") || rel.starts_with("tests/") || rel.ends_with("_tests.rs")
}

fn gpu_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu")
}

fn read(rel: &str) -> String {
    code_of(&std::fs::read_to_string(gpu_root().join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}")))
}

/// Resolve the test-only paths once for the entire source inventory.
/// Scanning every source file once per allocation site would repeat the
/// full pass for hundreds of files. Keep ordinary declarations in scope.
fn test_module_paths(texts: &[(String, String)]) -> std::collections::BTreeSet<String> {
    let mut excluded = std::collections::BTreeSet::new();
    let mut ordinary = std::collections::BTreeSet::new();
    for (declarer, text) in texts {
        if !text.contains("#[path = ") { continue; }
        let folder = declarer.rsplit_once('/').map_or("", |(folder, _)| folder);
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        for (at, line) in lines.iter().enumerate() {
            let Some(path) = line.strip_prefix("#[path = \"").and_then(|l| l.strip_suffix("\"]")) else { continue };
            let target = if folder.is_empty() { path.to_string() } else { format!("{folder}/{path}") };
            let first = (0..at).rev().take_while(|&k| lines[k].starts_with("#[")).last().unwrap_or(at);
            let last = (at + 1..lines.len()).take_while(|&k| lines[k].starts_with("#[")).last().unwrap_or(at);
            if lines[first..=last].contains(&"#[cfg(test)]") {
                excluded.insert(target);
            } else {
                ordinary.insert(target);
            }
        }
    }
    excluded.retain(|path| !ordinary.contains(path));
    excluded
}

fn declared_under_cfg_test(rel: &str, texts: &[(String, String)]) -> bool {
    test_module_paths(texts).contains(rel)
}

#[test]
fn a_file_is_test_code_by_declaration_only_where_its_own_folder_declares_it_under_cfg_test() {
    let make = |declarer: &str, text: &str| vec![(declarer.to_string(), text.to_string())];
    let under = make("native_frame/images/create.rs", "mod a;\n#[cfg(test)]\n#[path = \"witness.rs\"]\nmod witness;\n");
    // Positive: the declaring file's folder plus the path is the file, with the cfg(test) before or after the path.
    assert!(declared_under_cfg_test("native_frame/images/witness.rs", &under));
    let after = make("native_frame/images/create.rs", "#[path = \"witness.rs\"]\n#[cfg(test)]\nmod witness;\n");
    assert!(declared_under_cfg_test("native_frame/images/witness.rs", &after));
    // Negative: no cfg(test) in the block (a shipping module), another folder's file of the same name, a block cut off by a code line.
    let shipping = make("native_frame/images/create.rs", "#[path = \"witness.rs\"]\nmod witness;\n");
    assert!(!declared_under_cfg_test("native_frame/images/witness.rs", &shipping));
    let both: Vec<_> = under.iter().chain(shipping.iter()).cloned().collect();
    assert!(!declared_under_cfg_test("native_frame/images/witness.rs", &both));
    assert!(!declared_under_cfg_test("native_frame/witness.rs", &under));
    let cut = make("native_frame/images/create.rs", "#[cfg(test)]\nmod other;\n#[path = \"witness.rs\"]\nmod witness;\n");
    assert!(!declared_under_cfg_test("native_frame/images/witness.rs", &cut));
    // The file this exists for: its own source has the calls, and the gate is create.rs.
    let create = std::fs::read_to_string(gpu_root().join("native_frame/images/create.rs")).unwrap();
    let texts = vec![("native_frame/images/create.rs".to_string(), create)];
    assert!(declared_under_cfg_test("native_frame/images/fiximga_witnesses.rs", &texts));
    assert!(!declared_under_cfg_test("native_frame/images/memplace.rs", &texts), "the placer is shipping source");
}

#[test]
fn every_allocate_memory_and_image_requirements_caller_is_listed_with_its_gate_or_its_placer() {
    let root = gpu_root();
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    let mut found: Vec<(String, usize, usize)> = Vec::new();
    let texts: Vec<(String, String)> = files
        .iter()
        .map(|f| (f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"), std::fs::read_to_string(f).unwrap()))
        .collect();
    let only_in_tests = test_module_paths(&texts);
    for (rel, text) in &texts {
        if test_only(rel) || only_in_tests.contains(rel) {
            continue;
        }
        let code = code_of(text);
        let (a, i) = (code.matches("allocate_memory(").count(), code.matches("get_image_memory_requirements").count());
        if a + i > 0 {
            found.push((rel.clone(), a, i));
        }
    }
    let listed: Vec<(String, usize, usize)> = SITES.iter().map(|&(f, a, i, _)| (f.to_string(), a, i)).collect();
    let mut found_sorted = found.clone();
    found_sorted.sort();
    let mut listed_sorted = listed.clone();
    listed_sorted.sort();
    assert_eq!(found_sorted, listed_sorted, "a caller of vkAllocateMemory or of the image requirements is new, gone or changed: list it with its gate or its placer use");
}

#[test]
fn the_moved_sites_take_their_memory_through_imgmem_and_keep_no_allocation_of_their_own() {
    for f in ["vk/present.rs", "vk/framewatch.rs", "vk/sharpen.rs"] {
        let code = read(f);
        assert!(code.contains("ImgMem::bind("), "{f} binds its images' memory through ImgMem");
        for banned in ["c.alloc(", "ctx().alloc(", "allocate_memory(", "free_memory(self.memory", "bind_image_memory(", "get_image_memory_requirements"] {
            assert!(!code.contains(banned), "{f}: `{banned}` is a memory of its own that the placer does not count");
        }
    }
    // The presenter's own images: every one of its five kinds is made through the helper (text boxes, halving images, upload).
    let present = read("vk/present.rs");
    assert_eq!(present.matches("ImgMem::bind(").count(), 3, "ensure_box, half_image, upload_pixels");
    assert_eq!(read("vk/sharpen.rs").matches("ImgMem::bind(").count(), 1);
    assert_eq!(read("vk/framewatch.rs").matches("ImgMem::bind(").count(), 2, "the watch's image and its ring");
    // The images of the native frame already on the placer (before this piece): the picture's, the worker's, the store's.
    for f in ["native_frame/offscreen.rs", "native_frame/worker.rs", "native_frame/images/create.rs"] {
        assert!(read(f).contains("place_on(") || read(f).contains("placer"), "{f} is on the shared placer");
    }
}

#[test]
fn the_old_core_only_callers_are_named_with_the_line_that_keeps_them_out_of_a_native_boot() {
    // The gate: the queue thread runs the native worker, and every submission goes to the native intake and returns before any
    // of the old core's work.
    let gpu_mod = read("mod.rs");
    // The queue thread is the native reader's when the native frame is selected (`let native = native_frame::selected();`, then `if native {`),
    // else the old worker.
    let native = gpu_mod.find("let native = native_frame::selected();").expect("the queue's selector");
    let (reader, old) = (
        gpu_mod[native..].find(".spawn(move || native_frame::worker(q, &name))").expect("the native reader thread"),
        gpu_mod[native..].find("Box::new(move || worker(q, &name))").expect("the old worker thread"),
    );
    assert!(gpu_mod[native..native + reader].contains("if native {") && reader < old, "the native reader is the `if native` branch of the queue thread");
    // Every submission goes to the native intake, admitted by the runtime host, and returns before any of the old core's work.
    let submit = gpu_mod.find("native_frame::runtime_host::services::admit(|| native_frame::intake(queue_id, buffers));").expect("the native intake");
    let before = &gpu_mod[..submit];
    assert!(
        before.trim_end().ends_with("if native_frame::selected() {\n        if !buffers.is_empty() {"),
        "the intake sits directly under the selector in `submit`"
    );
    let after = gpu_mod[submit..].split_once('\n').expect("a line after the intake").1;
    assert!(after.trim_start().starts_with("}\n        return;"), "and `submit` returns right after it");
    // The old executor and what only it reaches: no native source and no other file names them.
    let mut files = Vec::new();
    rust_files(&gpu_root(), &mut files);
    for f in files {
        let rel = f.strip_prefix(gpu_root()).unwrap().to_string_lossy().replace('\\', "/");
        if test_only(&rel) {
            continue;
        }
        let code = code_of(&std::fs::read_to_string(&f).unwrap());
        for (name, allowed) in [
            ("uiscale::", &["exec.rs", "exec/draw.rs", "upcomp.rs", "uiscale.rs"][..]),
            ("upcomp::", &["exec.rs", "exec/draw.rs", "upcomp.rs", "upmerge.rs", "uiscale.rs"][..]),
            ("upmerge::", &["exec.rs", "exec/draw.rs", "upcomp.rs", "upmerge.rs"][..]),
            ("slab::", &["images.rs", "exec.rs", "slab.rs"][..]),
        ] {
            let mut hit = false;
            for (at, _) in code.match_indices(name) {
                let before = code[..at].chars().next_back();
                hit |= !before.is_some_and(|c| c.is_alphanumeric() || c == '_');
            }
            if hit {
                assert!(allowed.contains(&rel.as_str()), "{rel} names `{name}`: an old-core-only image site would be reachable from it");
                assert!(!rel.starts_with("native_frame/"), "{rel} is native source");
            }
        }
    }
    // Every listed old-core-only file carries its reason (the table is the list the piece's report gives).
    for &(f, _, _, d) in SITES {
        if let Disposition::OldCoreOnly(why) = d {
            assert!(!why.is_empty(), "{f}");
        }
    }
}
