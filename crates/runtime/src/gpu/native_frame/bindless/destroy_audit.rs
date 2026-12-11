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
