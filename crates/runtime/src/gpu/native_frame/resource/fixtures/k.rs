use crate::gpu::native_frame::stagedecode::{Book, StageObject, StageObjects};
use crate::gpu::native_pass::direct::store::{tool, wholetool};
use rdna::translate::{PsInput, semantic};

const END: u32 = 0xbf81_0000;
const READ_ATTR0: u32 = 0xc816_0302;

fn header(kind: u8, words: &[u32]) -> Vec<u8> {
    let mut header = vec![0; 0x1e];
    header[0x1a] = kind;
    if kind == 1 {
        header[0x10..0x14].copy_from_slice(&(words.len() as u32).to_le_bytes());
        header[0x1b] = 1;
        header.extend_from_slice(&0x1b6u32.to_le_bytes());
        header.extend_from_slice(&(words.len() as u32).to_le_bytes());
    } else {
        header[0x16..0x18].copy_from_slice(&(words.len() as u16).to_le_bytes());
    }
    header.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    header
}

#[test]
fn shader_interface() {
    let semantic_word = 0x96;
    let vs_header = header(2, &[semantic_word | 5 << 8]);
    let ps_header = header(1, &[semantic_word | 2 << 28]);
    let vertex = rdna::decode_native_program(&[0xf800_025f, 0x0302_0100, END]).unwrap(); // PARAM5.xyzw
    let pixel = rdna::decode_native_program(&[READ_ATTR0, END]).unwrap();
    let link = |vs, vertex, limit| tool::linked_pixel_controls(vs, &ps_header, vertex, &pixel, limit);
    let parameter = PsInput { param: 0, flat: false, default: None };
    assert_eq!(link(&vs_header, &vertex, 1).unwrap(), (vec![(5, 0)], vec![parameter]));
    let mesh_header = header(6, &[semantic_word | 5 << 8]);
    assert_eq!(link(&mesh_header, &vertex, 1).unwrap(), (vec![(5, 0)], vec![parameter]));
    assert_eq!(link(&vs_header, &vertex, 0).unwrap_err(), semantic::OVER_LOCATIONS);
    assert_eq!(link(&vs_header, &[], 1).unwrap_err(), semantic::ABSENT);
    let no_export = header(2, &[]);
    let default = PsInput { default: Some(2), ..parameter };
    assert_eq!(link(&no_export, &[], 0).unwrap(), (Vec::new(), vec![default]));
    let reads = [0].into_iter().collect();
    assert_eq!(tool::check_draw_interface(&no_export, &ps_header, Some(&reads), 1, |_| 0x220), Ok(()));
    assert_eq!(tool::check_draw_interface(&no_export, &ps_header, Some(&reads), 1, |_| 0), Err(semantic::ABSENT));

    struct Objects;
    impl StageObjects for Objects {
        fn object(&self, _: u64) -> StageObject { StageObject::Absent }
        fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> { Err("shader_header_unread") }
    }
    let mut book = Book::default();
    book.place(0x100, 0xc8, vs_header);
    book.place(0x200, 8, ps_header);
    let presence = |book: &mut Book| book.presence(&Objects, Some((0x100, 2)), Some((0x200, 1)));
    assert_eq!(presence(&mut book), 1);
    book.place(0x100, 0xc8, no_export);
    assert_eq!(presence(&mut book), 0);
}

/// Check the historical controls for both missing pairs and verify every exclusion against game declarations.
#[test]
#[ignore = "requires the installed game bundles via DS_R4_GAME"]
fn gap_real_interfaces() {
    let game = std::path::PathBuf::from(std::env::var_os("DS_R4_GAME").expect("DS_R4_GAME"));
    wholetool::audit_historical_interfaces(&game);
}

/// Check that the alternate linked interface reaches the translator's emitted module.
#[test]
fn wave3_alternate_interface() {
    use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
    use rdna::translate::{self, Stage};
    // This pixel code reads attr0.w and exports it to MRT0.r.
    let pixel = rdna::decode_native_program(&[READ_ATTR0, 0xf800_1801, 5, END]).unwrap();
    let plan = rdna::analysis::analyze_native(&pixel, 0, 0, &Default::default());
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.mrt[0].export_format = 4;
    let ps = header(1, &[0x89 | 1 << 28]);
    let (_, inputs) = tool::linked_pixel_controls(&header(2, &[]), &ps, &[], &pixel, 0).unwrap();
    assert_eq!(inputs[0].constant(), Some(1));
    spec.ps_inputs = inputs;
    let out = translate::translate(&pixel, &plan, &spec).unwrap();
    assert_eq!(out.in_mask, 0);
    assert_eq!(out.mrt_mask, 1);
    assert!(spec.ps_inputs[0].by_presence().is_none());
}
