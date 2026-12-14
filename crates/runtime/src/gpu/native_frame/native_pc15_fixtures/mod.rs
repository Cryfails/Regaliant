//! Small extracts from archived inputs. These exercise native decoding
//! without replaying a frame or treating a saved descriptor as valid pixels.

use super::super::reader::decide_dispatch_packet;
use crate::gpu::desc::{Tsharp, Vsharp};
use rdna::seal::Evaluation;

#[rustfmt::skip]
mod saved_frames;

struct Pass {
    setter_dword: u32,
    program_word: u32,
    root: u64,
}

struct Frame {
    flip: u64,
    queue: u32,
    submit: u64,
    capture_submit_ordinal: u32,
    command_buffer: u64,
    taa: Pass,
    scene: Pass,
    display: Pass,
    dispatch: [u32; 5],
    threads: [u32; 3],
    color: [u32; 8],
    depth: [u32; 8],
    stencil: [u32; 8],
    motion: [u32; 8],
    particle_mask: [u32; 8],
    history_read: [u32; 8],
    history_write: [u32; 8],
    exposure_buffer: [u32; 4],
    exposure_bits: u32,
    projection: [u32; 16],
    scene_history: [u32; 8],
    display_ui: [u32; 8],
    display_scene: [u32; 8],
}

struct Scene {
    name: &'static str,
    frames: [Frame; 4],
}

#[test]
fn native_v_pc15_saved_temporal_launch_and_bindings() {
    // Expected descriptor view formats. The depth plane is sampled as R32F,
    // and the stencil plane has a separate R8 UINT view.
    const HDR: u16 = 71;
    const DEPTH_VIEW: u16 = 22;
    const STENCIL_VIEW: u16 = 5;
    const MOTION: u16 = 29;
    const PARTICLE_MASK: u16 = 56;

    let archives = [
        ("title-0e11cdec", 8, 23, 0x11_3a20_0000, [0x4450_5554; 4]),
        ("1-1-v1-0e11cdec", 21, 38, 0x11_3a00_0000, [0x3ed0_5554; 4]),
        (
            "4-2-v6-0e11cdec",
            28,
            45,
            0x11_3a10_0000,
            [0x40ed_f7f7, 0x40f0_6028, 0x40f2_d26c, 0x40f5_4346],
        ),
    ];
    assert_eq!(saved_frames::SAVES.len(), archives.len());
    for (save, (name, submit, ordinal, exposure_address, exposure)) in
        saved_frames::SAVES.iter().zip(archives)
    {
        assert_eq!(save.name, name);
        for (index, frame) in save.frames.iter().enumerate() {
            let context = (name, index);
            assert_eq!(
                (frame.queue, frame.submit, frame.capture_submit_ordinal),
                (u32::MAX, submit, ordinal),
                "{context:?}"
            );
            assert_ne!(frame.command_buffer, 0, "{context:?}");
            assert!(frame.taa.setter_dword < frame.scene.setter_dword);
            assert!(frame.scene.setter_dword < frame.display.setter_dword);
            assert_ne!(frame.taa.root, frame.scene.root);
            assert_ne!(frame.scene.root, frame.display.root);
            assert_eq!(
                [
                    frame.taa.program_word,
                    frame.scene.program_word,
                    frame.display.program_word
                ],
                [0x1008_93aa, 0x1008_890d, 0x1008_88bc],
                "{context:?}"
            );

            let [header, ref args @ ..] = frame.dispatch;
            assert_eq!(header, 0xc003_1502, "{context:?}");
            let packet = decide_dispatch_packet(
                &mut Evaluation::off(),
                false,
                false,
                args.len() as u64,
                &|i| args[i as usize],
                0,
                0,
            )
            .unwrap();
            assert_eq!(packet.groups, Some([480, 270, 1]), "{context:?}");
            assert_eq!(frame.threads, [8, 8, 1], "{context:?}");
            assert!(packet.indirect.is_none());
            let groups = packet.groups.unwrap();
            let extent = [groups[0] * frame.threads[0], groups[1] * frame.threads[1]];

            for (binding, words, format) in [
                ("color", &frame.color, HDR),
                ("depth", &frame.depth, DEPTH_VIEW),
                ("stencil", &frame.stencil, STENCIL_VIEW),
                ("motion", &frame.motion, MOTION),
                ("particle mask", &frame.particle_mask, PARTICLE_MASK),
                ("history read", &frame.history_read, HDR),
                ("history write", &frame.history_write, HDR),
                ("scene history", &frame.scene_history, HDR),
                ("display UI", &frame.display_ui, HDR),
                ("display scene", &frame.display_scene, HDR),
            ] {
                let image = Tsharp::decode(words);
                assert_eq!(
                    (image.format, [image.width, image.height]),
                    (format, extent),
                    "{context:?} {binding}"
                );
            }
            assert_ne!(
                Tsharp::decode(&frame.depth).base,
                Tsharp::decode(&frame.stencil).base
            );
            assert_ne!(
                Tsharp::decode(&frame.display_ui).base,
                Tsharp::decode(&frame.display_scene).base
            );
            assert_eq!(
                Vsharp::decode(&frame.exposure_buffer).base,
                exposure_address,
                "{context:?}"
            );
            assert_eq!(frame.exposure_bits, exposure[index], "{context:?}");

            // The captured projection has positive clip W for positive view Z.
            // Derive the two endpoints from its coefficients before checking
            // reversed depth. There is no paired jitter or view identity here.
            let projection = frame.projection.map(f32::from_bits);
            let [a, b] = [projection[10], projection[11]];
            assert_eq!(projection[14], 1.0);
            assert!((b / (1.0 - a) - 0.1).abs() < 0.00001);
            assert!((-b / a - 3000.0).abs() < 0.01);
            let vertical_fov = (2.0 * (1.0 / projection[5]).atan()).to_degrees();
            assert!((vertical_fov - 43.0).abs() < 0.01);
        }
    }
}

#[test]
fn native_v_pc15_saved_history_and_composite_chain() {
    for save in saved_frames::SAVES {
        let mut previous = None;
        for frame in &save.frames {
            let read = Tsharp::decode(&frame.history_read).base;
            let write = Tsharp::decode(&frame.history_write).base;
            assert_ne!(read, write, "{} flip {}", save.name, frame.flip);
            assert_eq!(
                Tsharp::decode(&frame.scene_history).base,
                write,
                "{} flip {}",
                save.name,
                frame.flip
            );
            if let Some((last_flip, last_read, last_write)) = previous {
                assert!(last_flip < frame.flip, "{}", save.name);
                assert_eq!(
                    (read, write),
                    (last_write, last_read),
                    "{} flip {}",
                    save.name,
                    frame.flip
                );
            }
            previous = Some((frame.flip, read, write));
        }
    }
}
