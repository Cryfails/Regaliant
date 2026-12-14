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
    // The vertex stage declares the parameter the pixel input reads but its code never exports it: the input takes the game's DEFAULT_VAL (2).
    let default = PsInput { default: Some(2), ..parameter };
    assert_eq!(link(&vs_header, &[], 1).unwrap(), (Vec::new(), vec![default]));
    let no_export = header(2, &[]);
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

#[test]
#[ignore = "requires the installed game bundles via DS_R4_GAME"]
fn ordered_skybox_registrations() {
    use crate::gpu::native_frame::{
        compute::{GuestRange, Lookup}, draw::{Instance, refusal}, issue::seam::{Arena, BufRef},
        regs::{Regs, Space}, stagedecode::{GraphicsRegistration, GraphicsRegistrations, pixel_attributes_read},
    };

    struct Executable(u64, Vec<u32>);
    impl Arena for Executable {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("fixture_has_no_device") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            if range.base != self.0 || range.len != (4 * self.1.len()) as u64 || range.len != out.len() as u64 {
                return Err("fixture_range_unread");
            }
            for (dest, word) in out.chunks_exact_mut(4).zip(&self.1) {
                dest.copy_from_slice(&word.to_le_bytes());
            }
            Ok(())
        }
    }

    let game = std::path::PathBuf::from(std::env::var_os("DS_R4_GAME").expect("DS_R4_GAME"));
    let [rejected, genuine, skybox, no_inputs] = wholetool::skybox_fixture_stages(&game);
    let register = |program, number, (words, record): (Vec<u32>, Vec<u8>)| {
        let lookup = Lookup::Registered { number, size: 4 * words.len() };
        let code = GraphicsRegistration::read_code(&Executable(program, words), program, lookup).unwrap();
        let object = StageObject::Found {
            header: program + 0x800, kind: record[0x1a], instance: Instance::NoSlot, slot_check: Ok(None),
        };
        GraphicsRegistration { program, lookup, code, object, record: Some(Ok(record.into())) }
    };
    // Two successive registrations reuse the vertex program and object addresses.
    let wrong = register(0x1000, 1, rejected);
    let correct = register(0x1000, 3, genuine);
    let skybox = register(0x2000, 2, skybox);
    let control = register(0x2000, 4, no_inputs);
    assert!(pixel_attributes_read(&skybox.code.insts).unwrap().contains(&0));
    assert!(pixel_attributes_read(&control.code.insts).unwrap().is_empty());
    let mut regs = Regs::new();
    regs.set(Space::Sh, 0xc8, 0x10); // SPI_SHADER_PGM_LO_ES
    regs.set(Space::Sh, 0x8, 0x20); // SPI_SHADER_PGM_LO_PS
    regs.set(Space::Ctx, 0x1b6, 2); // pm12ci L12403-12404
    regs.set(Space::Ctx, 0x191, 0);
    regs.set(Space::Ctx, 0x192, 1);
    let pair = |vertex: &GraphicsRegistration, pixel: &GraphicsRegistration| GraphicsRegistrations {
        vertex: vertex.clone(), pixel: Some(pixel.clone()),
    };
    let mut book = Book::default();
    let rejected = pair(&wrong, &skybox);
    // The vertex program exports no parameter and the registers read parameters 0 and 1: the input has no value the game's vertex stage
    // wrote, so it is the constant of the game's own DEFAULT_VAL (0 for this pixel stage), whichever way the registers read it.
    let constant = [PsInput { param: 0, flat: false, default: Some(0) }];
    let (chosen, inputs) = book.ordered_interface_fixture(&regs, &rejected).unwrap();
    assert_eq!((chosen, inputs.as_slice()), (0xba65_51e3_2f0d_7b49, &constant[..]));
    let genuine = pair(&correct, &skybox);
    let mut packaged_regs = regs.clone();
    packaged_regs.set(Space::Ctx, 0x1b6, 1); // The packaged pixel header declares one interpolant.
    let (chosen, inputs) = book.ordered_interface_fixture(&packaged_regs, &genuine).unwrap();
    assert_eq!(chosen, 0xfead_de51_6e0d_3696);
    assert!(inputs[0].constant().is_none());
    let mut control_regs = regs.clone();
    control_regs.set(Space::Ctx, 0x1b6, 0);
    let (chosen, _) = book.ordered_interface_fixture(&control_regs, &pair(&wrong, &control)).unwrap();
    assert_eq!(chosen, 0xba65_51e3_2f0d_7b49);
    // The retained draw keeps its interface after both addresses and the cached header revisions have been reused.
    let (chosen, inputs) = book.ordered_interface_fixture(&regs, &rejected).unwrap();
    assert_eq!((chosen, inputs.as_slice()), (0xba65_51e3_2f0d_7b49, &constant[..]));
    let mut missing_header = genuine.clone();
    missing_header.vertex.record = None;
    assert_eq!(book.ordered_interface_fixture(&regs, &missing_header).unwrap_err(), refusal::SHADER_HEADER_UNREAD);
    regs.set(Space::Sh, 0xc8, 0x30);
    assert_eq!(book.ordered_interface_fixture(&regs, &genuine).unwrap_err(), refusal::SHADER_HEADER_PROGRAM_DIFFERS);
}

#[test]
fn ordered_form_retry() {
    use crate::gpu::native_frame::forms::{
        self, CopyRequest, Form, FormKey, FormRequest, FormRetry, FormRetryResult, FormService, PendingForm, RectRequest,
    };
    use parking_lot::{Condvar, Mutex};
    use rdna::kernels::plane_copy::{CopyKernel, Plane};
    use std::{collections::VecDeque, sync::Arc};

    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let on_head = Arc::clone(&gate);
    let store = FormService::with_every_builder(
        Arc::new(move |key, _, base| {
            if key.pixel == 1 {
                let mut open = on_head.0.lock();
                while !*open { on_head.1.wait(&mut open); }
            }
            if key.pixel == 5 { Err("fixture_form_refused") } else { Ok(base.clone()) }
        }),
        Arc::new(|_, _, base| Ok(base.clone())),
        Arc::new(|_, _, base| Ok(base.clone())),
        Arc::new(|_, _, base, _| Ok(base.clone())),
        false,
    );
    let src = forms::tests::exporting(Default::default());
    let base = forms::tests::base();
    let graphics = |pixel| FormRequest {
        key: FormKey {
            vertex: src.code.hash, pixel, instance_slot: None, shared: None, rt: None,
            classes: FormKey::pack([(0, 1)]), dual: false, out: Default::default(), generated: false,
            pa: Default::default(), swz: [0; 8], kinds: 0, fold: None,
        },
        src: &src, base: &base, vertex: None, stored: None,
    };
    let rect = RectRequest { vertex: &src, ps_in_mask: 1, bary: None, provoking_last: false, base: &base };
    let copy = CopyRequest {
        vertex: &src, rect: false, kernel: CopyKernel { plane: Plane::Depth, ms: false, arrayed: false, float32_exact: false },
        pa: Default::default(), provoking_last: false, shared: None, rt: None, stored: None, base: &base,
    };
    let head_key = PendingForm::Graphics(graphics(1).key);
    let rect_key = PendingForm::Rectangle(rect.key());
    let copy_key = PendingForm::Copy(copy.key());
    let last_key = PendingForm::Graphics(graphics(2).key);
    // Prepare two followers ahead of the head. Their readiness does not grant permission to issue them.
    assert!(matches!(store.preflight_rect(&rect), Form::Ready(_)));
    assert!(matches!(store.preflight_copy(&copy), Form::Ready(_)));
    let queued_head = store.lookup(&graphics(1));
    let queued_last = store.lookup(&graphics(2));
    store.require_prepared();
    // Each entry retains the original command position and words as one value.
    let originals = [(1, [17, 22]), (2, [8, 3]), (3, [7, 9]), (4, [4, 3])];
    let mut stream = VecDeque::from([
        FormRetry::new(originals[0], head_key), FormRetry::new(originals[1], rect_key),
        FormRetry::new(originals[2], copy_key), FormRetry::new(originals[3], last_key),
    ]);
    let head = stream.pop_front().unwrap().resume(&store, false);
    *gate.0.lock() = true;
    gate.1.notify_all();

    assert!(matches!(queued_head, Form::Pending));
    assert!(matches!(queued_last, Form::Pending));
    let FormRetryResult::Waiting(head) = head else { panic!("oldest command must wait for its own form") };
    stream.push_front(head);
    let mut recorded = Vec::new();
    while let Some(command) = stream.pop_front() {
        match command.resume(&store, true) {
            FormRetryResult::Ready(command) => recorded.push(command),
            FormRetryResult::Refused(_, why) => panic!("unexpected refusal {why}"),
            FormRetryResult::Waiting(_) => panic!("the exact worker result should resolve"),
        }
    }
    assert_eq!(recorded, originals);
    let missing = FormRetry::new(originals[3], PendingForm::Graphics(graphics(3).key));
    assert!(matches!(missing.resume(&store, true), FormRetryResult::Refused(_, forms::refusal::UNPREPARED)));
    assert!(matches!(store.preflight(&graphics(5)), Form::Refused("fixture_form_refused")));
    let refused = FormRetry::new(originals[3], PendingForm::Graphics(graphics(5).key));
    assert!(matches!(refused.resume(&store, true), FormRetryResult::Refused(command, "fixture_form_refused") if command == originals[3]));
    assert_eq!(store.counts(), (4, 1, 2));
}
