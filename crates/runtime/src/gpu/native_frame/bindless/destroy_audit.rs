use std::{fs, path::Path};

struct Site {
    file: &'static str,
    reason: &'static str,
    views: &'static [&'static str],
    images: &'static [&'static str],
}

// Each argument list accounts for one raw call. Duplicates count as separate sites.
const RAW_SITES: &[Site] = &[
    Site {
        file: "native_frame/bindless.rs",
        reason: "the registered-resource destruction helpers",
        views: &["view, None"],
        images: &["image, None"],
    },
    Site {
        file: "exec.rs",
        reason: "legacy executor image retirement, using its own descriptor cache",
        views: &["v, None"],
        images: &["img.image, None"],
    },
    Site {
        file: "images.rs",
        reason: "legacy image allocation failed before the image was published",
        views: &[],
        images: &["image, None", "image, None"],
    },
    Site {
        file: "depth_ro_probe.rs",
        reason: "private depth attachment and sampled-view probe",
        views: &["sview, None", "aview, None"],
        images: &["img, None"],
    },
    Site {
        file: "lodcnt_probe.rs",
        reason: "private LOD count targets and sampled views",
        views: &["self.rtv, None", "full, None", "sub, None"],
        images: &["self.rt, None", "img, None"],
    },
    Site {
        file: "rl_probe.rs",
        reason: "private residency and LOD probe images and views",
        views: &["full, None", "sub, None", "view, None", "view, None"],
        images: &["img, None", "img, None", "img, None"],
    },
    Site {
        file: "rl_probe/round4.rs",
        reason: "private residency probe images and views for round four",
        views: &["v, None", "v, None"],
        images: &["img, None", "img, None"],
    },
    Site {
        file: "sampler_probe.rs",
        reason: "private Vulkan sampler probe image and sampled view",
        views: &["view, None"],
        images: &["img, None"],
    },
    Site {
        file: "upcomp.rs",
        reason: "private upscale composition images with their own descriptors",
        views: &["i.view, None"],
        images: &["i.image, None", "image, None", "image, None", "image, None"],
    },
    Site {
        file: "uiscale.rs",
        reason: "private UI scaling image allocation failures before publication",
        views: &[],
        images: &["image, None", "image, None", "image, None"],
    },
    Site {
        file: "upmerge.rs",
        reason: "private upscale merge and mask images with their own descriptors",
        views: &["img.view, None", "img.view, None"],
        images: &["image, None", "img.image, None", "image, None", "img.image, None"],
    },
    Site {
        file: "vk/framewatch.rs",
        reason: "private framewatch copy and watch images",
        views: &[],
        images: &["image, None", "img, None", "self.image, None", "i, None"],
    },
    Site {
        file: "vk/output.rs",
        reason: "private output-pass images with their own descriptors",
        views: &["i.view, None"],
        images: &["image, None", "image, None", "i.image, None"],
    },
    Site {
        file: "vk/present.rs",
        reason: "private presentation copy and sink images outside the image store",
        views: &[],
        images: &["self.image, None", "image, None", "old.image, None", "image, None", "img, None"],
    },
    Site {
        file: "vk/sharpen.rs",
        reason: "private sharpening pass images with their own descriptors",
        views: &["i.view, None", "a.view, None"],
        images: &["image, None", "image, None", "i.image, None", "a.image, None"],
    },
    Site {
        file: "native_frame/images/depth_restore.rs",
        reason: "UintScratch view bound only as a private rendering attachment",
        views: &["self.view, None"],
        images: &[],
    },
    Site {
        file: "native_frame/images/tests/depthslice7.rs",
        reason: "Probe view bound to a private test descriptor set",
        views: &["self.view, None"],
        images: &[],
    },
    Site {
        file: "native_frame/images/tests/devmsaa.rs",
        reason: "Img view made for a private MSAA test attachment",
        views: &["self.view, None"],
        images: &[],
    },
    Site {
        file: "native_frame/prtpics/gpu.rs",
        reason: "picture comparison View and Reference use private sets and barriers",
        views: &["self.0, None"],
        images: &["self.image, None"],
    },
    Site {
        file: "native_frame/images/prtscratch.rs",
        reason: "PRT fault scratch depth views, made here for the round trip's own rendering attachment and never noted in the table; the scratch image goes through the owned-image helper",
        views: &["*v, None"],
        images: &[],
    },
    Site {
        file: "native_frame/images/alias/mixed_start.rs",
        reason: "the mixed-start device test's two copy-only images, never viewed or registered",
        views: &[],
        images: &["image, None"],
    },
    Site {
        file: "native_frame/tess_draw_device_tests.rs",
        reason: "the tessellation draw test's own color target and its attachment view, private to the test",
        views: &["self.view, None"],
        images: &["self.image, None"],
    },
    Site {
        file: "native_frame/resource/fixtures/q.rs",
        reason: "the depth-compare fixture's two private 1x1 depth images and views, read through its own slot cache, never in the table",
        views: &["self.surface.view, None"],
        images: &["self.surface.image, None"],
    },
    Site {
        file: "native_frame/resource/fixtures/r.rs",
        reason: "the fixture's private colour and depth attachments and their views, bound only as its own rendering attachments",
        views: &["self.2, None"],
        images: &["self.0, None"],
    },
    Site {
        file: "native_frame/resource/fixtures/s.rs",
        reason: "the feedback fixture's image and two views; each view is released from the table (release_view) before it is destroyed",
        views: &["view, None"],
        images: &["self.image, None"],
    },
];

#[test]
fn raw_vulkan_image_destruction_is_confined_to_the_helpers_and_named_sites() {
    // Assemble the names so scanning this source also catches any raw Vulkan call added to it.
    let prefix = concat!("destroy", "_image");
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu");
    let mut dirs = vec![root.clone()];
    let mut seen = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let file = path.strip_prefix(&root).unwrap().to_str().unwrap().replace('\\', "/");
            let src = fs::read_to_string(&path).unwrap();
            for (start, _) in src.match_indices(prefix) {
                let before = &src[..start];
                let tail = &src[start + prefix.len()..];
                let (view, tail) = tail.strip_prefix("_view").map_or((false, tail), |tail| (true, tail));
                if before.ends_with(is_ident) || tail.starts_with(is_ident) {
                    continue;
                }
                let args = tail.trim_start().strip_prefix('(').and_then(|s| s.split_once(')')).map(|(args, _)| args.trim());
                let line = before.bytes().filter(|&b| b == b'\n').count() + 1;
                seen.push((file.clone(), view, args.unwrap_or("").to_owned(), line));
            }
        }
    }
    for site in RAW_SITES {
        for (view, calls) in [(true, site.views), (false, site.images)] {
            for args in calls {
                let i = seen.iter().position(|(file, kind, found, _)| file == site.file && *kind == view && found == *args)
                    .unwrap_or_else(|| panic!("missing audited call in {} ({}) with arguments {args}", site.file, site.reason));
                seen.swap_remove(i);
            }
        }
    }
    assert!(seen.is_empty(), "raw Vulkan image destruction outside the audited sites (file, is view, arguments, line): {seen:?}");
}

/// The text of one file under `src/gpu`, without its comment lines (a mention of a call is not a call).
fn code_of(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu").join(rel);
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel}: {e}"));
    text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
}

#[test]
fn every_audited_site_names_its_file_once_with_a_reason_and_an_existing_source() {
    let mut files: Vec<&str> = RAW_SITES.iter().map(|s| s.file).collect();
    for site in RAW_SITES {
        assert!(!site.reason.trim().is_empty(), "{} has no reason", site.file);
        assert!(!site.views.is_empty() || !site.images.is_empty(), "{} audits no call", site.file);
        assert!(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu").join(site.file).is_file(), "{} is not a source file", site.file);
    }
    files.sort_unstable();
    let before = files.len();
    files.dedup();
    assert_eq!(before, files.len(), "a file is listed twice: its calls belong in one entry");
}

#[test]
fn a_file_that_destroys_a_view_raw_never_notes_a_view_in_the_table() {
    // A raw view destruction leaves the table's slot and the registered-view map as they are, so it is only sound for a view that was
    // never registered. The registering call is `note_view`; the scan must find it where it is known to be made (the controls) and
    // in none of the files that destroy a view without the helper.
    let call = concat!("note", "_view(");
    for control in ["native_frame/images/tsharp.rs", "native_frame/bindless.rs"] {
        assert!(code_of(control).contains(call), "{control} registers views: the scan would be blind without it");
    }
    for site in RAW_SITES.iter().filter(|s| !s.views.is_empty() && s.file != "native_frame/bindless.rs") {
        assert!(!code_of(site.file).contains(call), "{} destroys a view raw and also registers views ({})", site.file, site.reason);
    }
}
