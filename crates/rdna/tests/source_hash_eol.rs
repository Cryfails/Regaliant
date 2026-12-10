//! The translator's source hash must not depend on line endings.
#[allow(dead_code)]
#[path = "../build.rs"]
mod build;

use std::path::Path;

fn copy_tree(from: &Path, to: &Path, crlf: bool) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let p = e.path();
        let d = to.join(e.file_name());
        if p.is_dir() {
            copy_tree(&p, &d, crlf);
        } else {
            let lf = build::eol_normalized(&std::fs::read(&p).unwrap());
            let out = if crlf { String::from_utf8_lossy(&lf).replace('\n', "\r\n").into_bytes() } else { lf };
            std::fs::write(d, out).unwrap();
        }
    }
}

#[test]
fn crlf_and_lf_checkouts_hash_alike() {
    assert_eq!(build::eol_normalized(b"a\r\nb\rc\n\r\r\n"), b"a\nb\rc\n\r\n".to_vec());
    // (The process id is in the name: two runs on one target dir at once never delete each other's folder.)
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("rdna_hash_eol-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    copy_tree(Path::new("src"), &base.join("lf/src"), false);
    copy_tree(Path::new("src"), &base.join("crlf/src"), true);
    let a = build::hash_tree(&base.join("lf"), false);
    let b = build::hash_tree(&base.join("crlf"), false);
    assert_eq!(a, b);
    assert_eq!(a, build::hash_tree(Path::new("."), false));
    let _ = std::fs::remove_dir_all(&base);
}
