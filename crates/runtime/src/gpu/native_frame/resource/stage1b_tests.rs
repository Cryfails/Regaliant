//! Contract tests only. No device creation, store access or game data.
use super::super::{
    bindless::{Key, Purpose, Value},
    compute::{At, GuestRange},
    images::format_table::Block,
    issue::seam::{RangeMark, Span, Surface},
};
use super::*;
use crate::gpu::native_pass::rres_sampler::{SampleUses, SamplerCaps, decode_for};
use ash::vk::{self, Handle};
use std::sync::Arc;

fn run() -> Backing {
    Backing {
        allocation: 9,
        storage: Storage::Owned {
            bytes: GuestRange { base: 16, len: 64 },
            offset: 0,
            lifetime: 3,
        },
        mark: RangeMark {
            touched: 1,
            image: 2,
            cp: 3,
            map: 4,
            copies: 5,
        },
        watch: 7,
    }
}

fn op(queue: u32) -> Operation {
    Operation {
        at: At {
            queue,
            submit: 1,
            packet: 12,
            seq: 1,
        },
        batch: Batch {
            timeline: Timeline::Queue(queue as usize),
            value: 3,
        },
        recording: 2,
        ordinal: 1,
    }
}

#[test]
fn independent_cursors_reject_expiration_and_reuse() {
    let mut a = WriteCursor { run: run() };
    let mut b = a;
    let next = Backing { watch: 8, ..run() };
    a.advance(next, 7, run().mapping()).unwrap();
    assert_eq!(b.run, run());
    assert!(b.advance(next, 8, run().mapping()).is_err());
    assert!(
        b.advance(Backing { allocation: 10, ..next }, 7, run().mapping())
            .is_err()
    );
    assert_eq!(b.run, run());
    b.advance(next, 7, run().mapping()).unwrap();
    assert_eq!(a, b);
}

#[test]
fn last_use_includes_other_timelines() {
    let sealed = Retirement {
        run: run(),
        last_uses: Box::new([op(0).batch, op(1).batch]),
    };
    assert_eq!(
        sealed.check(|batch| Ok(if batch == op(0).batch {
            Phase::Completed
        } else {
            Phase::Submitted
        })),
        Err("allocation_gpu_use_pending")
    );
    assert_eq!(sealed.check(|_| Ok(Phase::Completed)), Ok(()));
}

#[test]
fn only_the_bound_lookup_can_release_outputs() {
    let table = TableVersion {
        table: 1,
        generation: 2,
        owner: op(1),
    };
    let ticket = LookupTicket {
        consumer: op(0),
        resolver: op(2),
        generation: 3,
        required: 2,
        tables: Arc::from([table]),
    };
    let proof = BindingProof::Dynamic(ticket.clone());
    assert_eq!(proof.permit(None), Err("lookup_pending"));
    let mut result = LookupResult {
        ticket,
        validity: LookupValidity::Pending,
    };
    assert_eq!(proof.permit(Some(&result)), Err("lookup_pending"));
    result.validity = LookupValidity::Failed {
        binding: 1,
        why: "missing_view",
        dependency: Input {
            producer: op(1).at,
            bytes: GuestRange { base: 16, len: 16 },
            op: Some(op(1)),
            version: Some(VersionId(4)),
        },
    };
    assert_eq!(proof.permit(Some(&result)), Err("missing_view"));
    result.validity = LookupValidity::Valid { resolved: 1 };
    assert_eq!(proof.permit(Some(&result)), Err("lookup_incomplete"));
    result.validity = LookupValidity::Valid { resolved: 2 };
    let permit = proof.permit(Some(&result)).unwrap();
    assert_eq!(permit.check(op(0)), Ok(()));
    assert!(permit.check(Operation { recording: 3, ..op(0) }).is_err());
    result.ticket.tables = Arc::from([TableVersion { owner: op(0), ..table }]);
    assert_eq!(proof.permit(Some(&result)), Err("lookup_stale_or_invalid"));
    assert!(BindingProof::Prepared(op(0)).permit(None).unwrap().check(op(0)).is_ok());
}

fn surface() -> Surface {
    Surface {
        base: 128,
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(2),
        format: vk::Format::R32_SFLOAT,
        extent: vk::Extent3D {
            width: 2,
            height: 2,
            depth: 1,
        },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    }
}

#[test]
fn conversion_needs_plain_host_provenance_and_real_format_sizes() {
    let src = Region {
        resource: Resource::Host,
        bytes: GuestRange { base: 16, len: 16 },
        rect: None,
        z: None,
        samples: None,
    };
    let mut v = ResourceVersion {
        id: VersionId(2),
        region: src,
        backing: run(),
        producer: Producer::Host { event: 7 },
        content: Content::Plain,
        origin: None,
    };
    let dst = Region {
        resource: Resource::Image {
            id: ImageId {
                logical: 1,
                incarnation: 2,
            },
            surface: surface(),
            span: Span {
                base: 128,
                lo: 0,
                hi: 0,
                first: 0,
                count: 1,
            },
        },
        bytes: GuestRange { base: 128, len: 16 },
        ..src
    };
    let form = ByteForm::Tiled(Block {
        width: 1,
        height: 1,
        bytes: 4,
    });
    let to = ConversionView {
        format: surface().format,
        aspect: surface().aspect,
        form,
    };
    let from = ConversionView {
        format: vk::Format::R8G8B8A8_UNORM,
        ..to
    };
    assert_eq!(ConversionJob::plan(&v, from, to, dst).unwrap().source().0, v.id);
    let wrong = ConversionView {
        format: vk::Format::R16_UNORM,
        ..from
    };
    assert_eq!(
        ConversionJob::plan(&v, wrong, to, dst).unwrap_err(),
        "conversion_block_mismatch"
    );
    assert!(
        ConversionJob::plan(
            &v,
            ConversionView {
                form: ByteForm::CompressedGuest,
                ..from
            },
            to,
            dst
        )
        .is_err()
    );
    assert!(
        ConversionJob::plan(
            &v,
            ConversionView {
                form: ByteForm::PlainLinear,
                ..wrong
            },
            ConversionView {
                form: ByteForm::PlainLinear,
                ..to
            },
            dst
        )
        .is_ok()
    );
    v.content = Content::Native;
    assert!(ConversionJob::plan(&v, from, to, dst).is_err());
}

#[test]
fn sampler_forms_share_words_and_reject_a_stale_function() {
    let caps = SamplerCaps {
        mirror_once: true,
        max_lod_bias: 16.,
        max_anisotropy: 16.,
        anisotropy: true,
        non_seamless: true,
    };
    let words = [3 << 12, 0, 0, 0];
    let state = decode_for(words, false, caps, SampleUses::default()).unwrap();
    let ordinary = Value {
        index: 1,
        dim: 0,
        class: 0,
        binding: 0,
        layout_ok: 1,
    };
    let mut pair = SamplerPair {
        key: Key::ssharp(&words, false, None),
        state,
        ordinary,
        comparison: Comparison::Native(Value { index: 2, ..ordinary }),
        image: ImageId {
            logical: 3,
            incarnation: 1,
        },
        view: Surface {
            format: vk::Format::D32_SFLOAT,
            aspect: vk::ImageAspectFlags::DEPTH,
            image_aspect: vk::ImageAspectFlags::DEPTH,
            ..surface()
        },
        mapping: [vk::ComponentSwizzle::IDENTITY; 4],
    };
    let [plain, compare] = pair.keys().unwrap();
    assert_eq!(plain.words, compare.words);
    assert_eq!(compare.purpose, Purpose::CompareSampler);
    pair.key.words[0] = 2 << 12;
    assert!(pair.keys().is_err());
}
