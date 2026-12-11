// The program icon (`link_icon`), shared with the launcher's build script.
include!("../icon_res.rs");

#[path = "../rdna/src/seal/registry.rs"]
mod registry;
#[path = "../rdna/build_support/seal_check.rs"]
mod seal_check;

fn git(workspace: &std::path::Path, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git")
        .current_dir(workspace)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let output = String::from_utf8(out.stdout).expect("Git returned non-UTF-8 build metadata");
    Some(output.trim_end_matches(['\r', '\n']).to_owned())
}

fn full_revision(value: &str) -> bool {
    matches!(value.len(), 40 | 64) && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn native_revision(workspace: &std::path::Path) {
    const KEY: &str = "DS_NATIVE_OBSERVE_REVISION";
    println!("cargo:rerun-if-env-changed={KEY}");
    let explicit = std::env::var_os(KEY).map(|value| value.into_string().expect("the explicit revision must be UTF-8"));
    if let Some(revision) = &explicit {
        assert!(full_revision(revision), "the explicit native observe revision must be a full Git object ID");
    }

    let dot_git = workspace.join(".git");
    let checked_out = if dot_git.exists() {
        if dot_git.is_file() {
            println!("cargo:rerun-if-changed={}", dot_git.display());
        }
        let revision = git(workspace, &["rev-parse", "--verify", "HEAD"])
            .expect("could not resolve HEAD in the runtime build worktree");
        assert!(full_revision(&revision), "the worktree HEAD must be a full Git object ID");

        let symbolic = git(workspace, &["symbolic-ref", "--quiet", "HEAD"]);
        for item in ["HEAD", "packed-refs"].into_iter().chain(symbolic.as_deref()) {
            let path = git(workspace, &["rev-parse", "--path-format=absolute", "--git-path", item])
                .filter(|value| !value.is_empty()).expect("could not resolve a ref path in the runtime build worktree");
            println!("cargo:rerun-if-changed={path}");
        }
        Some(revision)
    } else {
        None
    };

    if let (Some(checked_out), Some(explicit)) = (&checked_out, &explicit) {
        assert!(checked_out.eq_ignore_ascii_case(explicit), "the explicit native observe revision differs from the build worktree HEAD");
    }
    if let Some(revision) = checked_out.or(explicit) {
        println!("cargo:rustc-env={KEY}={}", revision.to_ascii_lowercase());
    }
}

fn main() {
    // A profile-instrumented build for PGO passes `--cfg dsport_pgo_gen` with
    // `-Cprofile-generate` (docs/WORKFLOW.md).
    println!("cargo::rustc-check-cfg=cfg(dsport_pgo_gen)");
    // The release version (the workspace's, Cargo.toml at the root): `REGALIANT_VERSION`. The
    // crate's own version stays fixed (its Cargo.toml says why).
    let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2)
        .expect("the runtime crate is inside the workspace");
    seal_check::run(workspace, "dsport");
    native_revision(workspace);
    let root = workspace.join("Cargo.toml");
    println!("cargo:rerun-if-changed={}", root.display());
    let text = std::fs::read_to_string(&root).expect("the workspace's Cargo.toml");
    let version = text
        .split("[workspace.package]")
        .nth(1)
        .and_then(|t| t.lines().find_map(|l| l.trim().strip_prefix("version = \"").and_then(|v| v.strip_suffix('"'))))
        .expect("[workspace.package] version");
    println!("cargo:rustc-env=REGALIANT_VERSION={version}");
    // Keep bottom-up allocations (heaps, stacks) in the low 4 GiB so the guest
    // address range (16 GiB .. 8 TiB) can be reserved at startup. Image ASLR stays on.
    println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    // The program icon, also the game window's (`gpu::vk::window`).
    link_icon(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/regaliant.ico"));

    // Audio decoders (third_party/, see THIRD_PARTY.md).
    let tp = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party");
    let at9 = tp.join("libatrac9/src");
    let mut b = cc::Build::new();
    b.define("COMPILING_DLL", None).warnings(false).opt_level(2);
    for f in std::fs::read_dir(&at9).expect("libatrac9 sources") {
        let p = f.unwrap().path();
        if p.extension().is_some_and(|e| e == "c") {
            println!("cargo:rerun-if-changed={}", p.display());
            b.file(p);
        }
    }
    b.compile("atrac9");
    let mp3 = tp.join("minimp3");
    println!("cargo:rerun-if-changed={}", mp3.join("ds_mp3.c").display());
    cc::Build::new().file(mp3.join("ds_mp3.c")).include(&mp3).warnings(false).opt_level(2).compile("dsmp3");
}
