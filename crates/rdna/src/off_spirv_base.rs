//! WhatIf Off keeps the resolver kernels byte-for-byte what the base build
//! emitted. The golden values below were measured by building these two
//! kernels at rperf-fixrangem (4d6d99df, the base of the readback tests)
//! with this very file; this tip must produce the same bytes. They are not
//! two builds of one tip compared with each other.

/// FNV-1a over the little-endian bytes of every word, with the word count.
pub(crate) fn digest(words: &[u32]) -> (usize, u64) {
    let hash = words.iter().flat_map(|word| word.to_le_bytes()).fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    (words.len(), hash)
}

/// (words, FNV-1a) of `desc_resolve()` and `desc_resolve_pictures()` at 4d6d99df.
const BASE_PLAIN: (usize, u64) = (0x1e5d, 0x593d35beebf2aabe);
const BASE_PICTURES: (usize, u64) = (0x1f7a, 0x6e6bbdcbca99b047);

#[test]
fn whatif_off_resolver_kernels_equal_the_base_build() {
    let plain = digest(&crate::kernels::desc_resolve());
    let pictures = digest(&crate::kernels::desc_resolve_pictures());
    eprintln!("OFF_RESOLVER plain={plain:#x?} pictures={pictures:#x?}");
    assert_eq!(plain, BASE_PLAIN, "plain resolver kernel differs from the base build");
    assert_eq!(pictures, BASE_PICTURES, "picture resolver kernel differs from the base build");
    // The probe forms exist only for WhatIf run-all and are different code.
    for (probe, off) in [(crate::kernels::desc_resolve_table_probe::<false>().0, plain), (crate::kernels::desc_resolve_table_probe::<true>().0, pictures)] {
        assert_ne!(digest(&probe), off);
    }
    // Building the probe forms first must not change what Off builds.
    assert_eq!(digest(&crate::kernels::desc_resolve()), plain);
    assert_eq!(digest(&crate::kernels::desc_resolve_pictures()), pictures);
}
